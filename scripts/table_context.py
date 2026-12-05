"""Attach real table headers to rows, with conservative adjacent-page provenance."""
import re

NUMBER = re.compile(r'^[-－(]?\d[\d,.]*%?\)?$')
HEADER = re.compile(r'20\d{2}年|本年度|上年度|本期金额|上期金额|项目|科目|分行业|分产品|分地区|销售模式|业务线|营业收入|营业成本|毛利率|金额|比例|增减|余额|期初|期末|账面|数量|调整前|调整后|重述前|重述后')
UNKNOWN_UNIT = '本页表格上方未识别到单位，请核对原页'


def data_row(row):
    return any(NUMBER.fullmatch(x.replace(' ', '')) for x in row[1:] if x) or (
        bool(row and row[0]) and any(x.strip() in ('-', '－', '—') for x in row[1:]))


def header_row(row):
    return not data_row(row) and len([x for x in row if x]) >= 2 and bool(HEADER.search('|'.join(row)))


def table_contexts(pages):
    """Return per-row contexts; never merge data or transfer context between reports."""
    output = {}
    for pi, page in enumerate(pages):
        for ti, table in enumerate(page['tables']):
            rows = table['rows']
            unit = table['unit']
            unit_page = page['pdf_page'] if unit != UNKNOWN_UNIT else None
            title = ''
            headers = []
            inherited = False
            # Only a page-top first table, aligned with the preceding page-bottom table,
            # with equal column count and section, is eligible for continuation context.
            if ti == 0 and pi > 0 and rows and data_row(rows[0]) and table['bbox'][1] < 120:
                previous = pages[pi-1]
                if previous['tables'] and previous['section'] == page['section']:
                    pt = previous['tables'][-1]
                    previous_context = output[(previous['pdf_page'], len(previous['tables'])-1)]
                    aligned = abs(table['bbox'][0]-pt['bbox'][0]) < 8 and abs(table['bbox'][2]-pt['bbox'][2]) < 8
                    compatible = len(rows[0]) == len(pt['rows'][0]) and pt['bbox'][3] > 720
                    last = previous_context.get('last')
                    repeated_columns = last and last['headers'] and any(
                        header_row(row) and row[1:] == last['headers'][-1]['cells'][1:] for row in rows)
                    if aligned and compatible and repeated_columns:
                        headers = last['headers']
                        title = last['title']
                        inherited = True
                        if unit == UNKNOWN_UNIT and last['unit_page']:
                            unit, unit_page = last['unit'], last['unit_page']
            by_row = {}
            local_header_count = 0
            in_headers = False
            for ri, row in enumerate(rows):
                populated = [x for x in row if x]
                if len(populated) == 1 and not data_row(row) and len(populated[0]) < 100:
                    # Blank optional statement items are not new table titles.
                    # E.g. a cash-flow line with no amount must not erase the years
                    # for the following populated operating-cash-flow row.
                    if headers and row[0] and not re.search(r'主营业务分|^分(?:行业|产品|地区)|销售模式',row[0]):
                        in_headers = False
                        continue
                    title = populated[0]
                    headers = []
                    in_headers = False
                    continue
                if header_row(row):
                    if not in_headers:
                        headers = []
                        local_header_count += 1
                    headers.append({'pdf_page': page['pdf_page'], 'row_index': ri, 'cells': row})
                    in_headers = True
                    continue
                in_headers = False
                if not populated:
                    continue
                by_row[ri] = {'title': title, 'headers': list(headers), 'unit': unit, 'unit_page': unit_page}
            output[(page['pdf_page'], ti)] = {'rows': by_row,
                'last': next(reversed(by_row.values()), None) if by_row else None,
                'needs_rechunk': local_header_count > 1 or (not table['header_present'] and local_header_count > 0) or inherited}
    return output


def contextual_chunks(source, pages, chunks):
    """Replace only ambiguous multi-section/continued table chunks, retaining intact rows."""
    contexts = table_contexts(pages)
    targets = {key for key, value in contexts.items() if value['needs_rechunk']}
    result = [c for c in chunks if c['report_id'] != source['id'] or
              (c['pdf_page'], c.get('table_id')) not in targets or c['kind'] != 'table_row']
    for (number, ti) in sorted(targets):
        page = pages[number-1]
        table = page['tables'][ti]
        for ri, context in contexts[(number, ti)]['rows'].items():
            if not context['headers']:
                # Unknown parts remain available as text and page preview, without guessed labels.
                header = '续表表头未确认'
            else:
                header = ' / '.join(' | '.join(h['cells']) for h in context['headers'])
            row = table['rows'][ri]
            body = '\n'.join(x for x in [context['title'], header, context['unit'], ' | '.join(row)] if x)
            # Long merged text rows are not forced into a small embedding window.
            if len(body) > 380:
                original = [c for c in chunks if c['report_id']==source['id'] and c['pdf_page']==number
                            and c.get('table_id')==ti and ri in c.get('row_indices', [])]
                result.extend(c for c in original if c not in result)
                continue
            result.append({'id': f"{source['id']}-p{number}-table{ti}-row{ri}-v3",
                'report_id':source['id'], 'company':source['company'], 'report_period':source['report_period'],
                'pdf_page':number, 'section':page['section'], 'scope':page['scope'], 'kind':'table_row',
                'text':body, 'search_text':f"{source['company']} {source['report_period']}年年度报告 {page['section']}\n{body}",
                'source_url':source['url']+f'#page={number}', 'verification':'自动关联原文表头，待核对原PDF',
                'table_id':ti, 'row_index':ri, 'row_indices':[ri], 'row_label':row[0],
                'table_header':header, 'header_present':bool(context['headers']),
                'unit':context['unit'], 'context_pages':sorted({number} | {h['pdf_page'] for h in context['headers']}
                    | ({context['unit_page']} if context['unit_page'] else set()))})
    return result
