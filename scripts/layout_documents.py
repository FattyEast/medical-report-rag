"""Read PDF geometry before chunking; keep table cells and original page coordinates."""
import json
import re
from pathlib import Path
import pdfplumber

ROOT = Path(__file__).resolve().parents[1]
LAYOUT = ROOT / 'data/layout'


def cell(value):
    return (value or '').replace('\n', '').strip()


def section_heading(line):
    return bool(re.match(r'^第[一二三四五六七八九十]+节\s*\S+', line) and not re.search(r'\.{3}|…', line))


def read_layout(source):
    path = LAYOUT / (source['id'] + '.json')
    saved = {}
    table_settings = source.get('table_settings', {})
    if path.exists():
        saved = json.loads(path.read_text(encoding='utf-8'))
        if saved.get('sha256') == source['sha256'] and saved.get('version') == 1:
            if saved.get('table_settings', {}) == table_settings:
                return saved['pages']
        else:
            saved = {}
    pages = []
    chapter = '封面与前言'
    with pdfplumber.open(ROOT / source['path']) as doc:
        for n, page in enumerate(doc.pages, 1):
            # A visually reviewed geometry override reparses only the affected page.
            if saved and saved.get('table_settings', {}).get(str(n), {}) == table_settings.get(str(n), {}):
                cached_page = saved['pages'][n-1]
                pages.append(cached_page)
                if cached_page['section'] != '目录':
                    chapter = cached_page['section']
                page.close()
                continue
            text = page.extract_text(x_tolerance=2) or ''
            lines = text.splitlines()
            headings = [s for s in lines if section_heading(s)]
            if headings:
                chapter = headings[-1]
            section = '目录' if '目录' in lines[:4] else (' / '.join(headings) or chapter)
            tables = []
            for table in page.find_tables(table_settings.get(str(n), {})):
                rows = [[cell(c) for c in row] for row in table.extract()]
                if len(rows) >= 2 and max(map(len, rows), default=0) >= 2:
                    before = page.crop((0, 0, page.width, max(1, table.bbox[1]))).extract_text() or ''
                    units = re.findall(r'(?:单位[：:][^\n]{1,35}|人民币(?:元|万元|百万元|亿元))', before)
                    first = rows[0]
                    has_header = bool(re.search(r'20\d{2}年|项目|科目|分行业|分产品|主营业务|业务线', '|'.join(first)))
                    # Multiple header rows are displayed unchanged, never guessed or filled forward.
                    tables.append({'rows': rows, 'bbox': list(table.bbox), 'header_present': has_header,
                                   'unit': units[-1] if units else '本页表格上方未识别到单位，请核对原页'})
            boxes = [t['bbox'] for t in tables]
            def outside(obj):
                if obj.get('object_type') != 'char':
                    return True
                cx = (obj['x0'] + obj['x1'])/2
                cy = (obj['top'] + obj['bottom'])/2
                return not any(x0 <= cx <= x1 and y0 <= cy <= y1 for x0, y0, x1, y1 in boxes)
            prose = page.filter(outside).extract_text(x_tolerance=2) or ''
            plines = prose.splitlines()
            if plines and '年度报告' in plines[0] and '股份有限公司' in plines[0]:
                plines.pop(0)
            if plines and re.fullmatch(r'\d+(?:\s*/\s*\d+)?', plines[-1].strip()):
                plines.pop()
            # Financial statement scope comes only from explicit headings near the page top.
            top = '\n'.join(lines[:10])
            scope = '未指定口径'
            if re.search(r'合并(?:资产负债表|利润表|现金流量表|所有者权益变动表)', top):
                scope = '合并报表'
            elif re.search(r'(?m)^(?:母公司)?(?:资产负债表|利润表|现金流量表)(?:（续）)?\s*$', top):
                scope = '单体报表（标题未含合并）'
            pages.append({'pdf_page': n, 'section': section, 'text': '\n'.join(plines),
                          'tables': tables, 'scope': scope})
            page.close()
            if n % 100 == 0:
                print(source['company'], 'layout', n, '/', len(doc.pages), flush=True)
    LAYOUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'version': 1, 'sha256': source['sha256'], 'table_settings': table_settings, 'pages': pages}, ensure_ascii=False), encoding='utf-8')
    return pages


def passages(text, maximum=300):
    """Join visual line wraps, retain paragraph/list boundaries, split at punctuation."""
    paragraphs = []
    current = ''
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        heading = bool(re.match(r'^(?:第[一二三四五六七八九十]+节|[一二三四五六七八九十]+[、.]|[（(][一二三四五六七八九十\d]+[）)]|\d+[、.])', line))
        numerical = len(re.findall(r'\d[\d,.%()－-]*', line)) >= 2
        if heading or numerical:
            if current:
                paragraphs.append(current)
                current = ''
            paragraphs.append(line)
        else:
            current += (' ' if current and current[-1:].isascii() and line[:1].isascii() else '') + line
            if re.search(r'[。！？；：]$', line):
                paragraphs.append(current)
                current = ''
    if current:
        paragraphs.append(current)
    buffer = ''
    for paragraph in paragraphs:
        while len(paragraph) > maximum:
            if buffer:
                yield buffer
                buffer = ''
            cut = max(paragraph.rfind('，', 120, maximum), paragraph.rfind('。', 120, maximum), paragraph.rfind('；', 120, maximum))
            cut = cut+1 if cut >= 120 else maximum
            yield paragraph[:cut] + '…'
            paragraph = '…' + paragraph[cut:]
        if buffer and len(buffer) + len(paragraph) + 1 > maximum:
            yield buffer
            buffer = ''
        buffer += ('\n' if buffer else '') + paragraph
    if buffer:
        yield buffer


def make_layout_chunks(sources):
    chunks = []
    def add(s, p, body, kind, **extra):
        prefix = f"{s['company']} {s['report_period']}年年度报告 {p['section']}"
        chunk = {'id': f"{s['id']}-p{p['pdf_page']}-v2-{len(chunks):05}",
                 'report_id': s['id'], 'company': s['company'], 'report_period': s['report_period'],
                 'pdf_page': p['pdf_page'], 'section': p['section'], 'scope': p['scope'],
                 'kind': kind, 'text': body, 'search_text': prefix+'\n'+body,
                 'source_url': s['url']+f"#page={p['pdf_page']}", 'verification': '自动解析，待核对原PDF'}
        chunk.update(extra)
        chunks.append(chunk)
    for source in sources:
        for page in read_layout(source):
            for body in passages(page['text']):
                # Numerical lines without borders are shown as source images rather than malformed prose.
                numbers = sum(len(re.findall(r'\d[\d,.]*', line)) >= 2 for line in body.splitlines())
                kind = 'source_table_image' if numbers >= 3 else 'paragraph'
                add(source, page, body, kind)
            for ti, table in enumerate(page['tables']):
                rows = table['rows']
                header = ' | '.join(rows[0]) if table['header_present'] else '续表或无明确表头（列含义需查看原页）'
                context = (header+'；'+table['unit'])[:150]
                # Each snippet retains whole cells. Display uses original table rows, not these search strings.
                group = []
                group_indices = []
                def emit_group(parts, indices):
                    if parts:
                        add(source, page, context+'\n'+'\n'.join(parts), 'table_row',
                            table_id=ti, row_index=indices[0], row_indices=list(indices),
                            row_label=' | '.join(rows[i][0] for i in indices), table_header=header,
                            unit=table['unit'], header_present=table['header_present'])
                for ri in range(1 if table['header_present'] else 0, len(rows)):
                    row = rows[ri]
                    text = ' | '.join(row)
                    if not text.strip(' |'):
                        continue
                    for body in passages(text, maximum=max(100, 300-len(context))):
                        if group and len(context)+len('\n'.join(group))+len(body)>310:
                            emit_group(group, group_indices)
                            group, group_indices = [], []
                        group.append(body)
                        group_indices.append(ri)
                emit_group(group, group_indices)
    return chunks
