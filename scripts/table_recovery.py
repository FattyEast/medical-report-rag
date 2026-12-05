"""Re-read retrieved PDF pages using geometry, without evaluation answers.

Repairs shaded-cell false borders and conservative borderless financial statements.
Every returned row carries its original header, unit and page provenance.
"""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import pdfplumber
from layout_documents import ROOT, cell
from table_context import table_contexts, header_row, data_row, UNKNOWN_UNIT

VERSION = hashlib.sha256(Path(__file__).read_bytes() +
                        (ROOT/'scripts/table_context.py').read_bytes() +
                        (ROOT/'data/extraction-corrections.json').read_bytes()).hexdigest()
STATEMENT = re.compile(r'^\s*(?:[一二三四五六七八九十\d]+[、.]\s*)?(合并|母公司)?(现金流量表|利润表|资产负债表)(?:[（(]续[）)])?\s*$', re.M)
NUM = re.compile(r'(?<!\S)(?:[-－—]|[(-]?\d[\d,]*(?:\.\d+)?\)?)(?=\s|$)')


def statement_scope(text):
    matches = list(STATEMENT.finditer(text))
    if not matches:
        return '未指定口径'
    return '合并报表' if matches[-1].group(1) == '合并' else '母公司报表（单体）'


def corrected_label(label, source):
    rules = json.loads((ROOT/'data/extraction-corrections.json').read_text(encoding='utf-8'))['rules']
    for rule in rules:
        if source['sha256'] == rule['source_sha256']:
            label = re.sub(rule['pattern'], rule['replacement'], label)
    return label


def borderless(page, text):
    """Accept only a titled statement with a local unit and aligned year columns.

No fill-forward between companies/pages; do not infer missing values or years.
"""
    if not STATEMENT.search(text):
        return []
    words = page.extract_words(x_tolerance=2, y_tolerance=3)
    lines=[]
    for w in sorted(words,key=lambda w:(round(w['top']/3),w['x0'])):
        line=next((line for line in lines[-3:] if abs(line[0]['top']-w['top'])<3),None)
        if line is None: lines.append([w])
        else: line.append(w)
    for line in lines: line.sort(key=lambda w:w['x0'])
    years=[]; header_y=None; header_x=[]
    for line in lines:
        hits=[w for w in line if re.fullmatch(r'20\d{2}年(?:度)?',w['text'])]
        if len(hits)==2 and int(hits[0]['text'][:4])==int(hits[1]['text'][:4])+1:
            years=[w['text'] for w in hits];header_x=[w['x1'] for w in hits];header_y=line[0]['top'];break
    if not years:return []
    before=page.crop((0,0,page.width,header_y+1)).extract_text() or ''
    units=re.findall(r'人民币(?:亿元|万元|元)|单位[：:]\s*(?:亿元|万元|元)',before)
    if not units:return []
    rows=[['项目','附注',*years]]
    last_y=header_y
    for line in lines:
        if line[0]['top']<=header_y+3:continue
        vals=[w for w in line if re.fullmatch(r'(?:[-－—]|[(-]?\d[\d,]*(?:\.\d+)?\)?)',w['text'])]
        if len(vals)<2:continue
        vals=vals[-2:]
        # Financial amount columns are right-aligned below their year labels.
        if any(abs(w['x1']-x)>25 for w,x in zip(vals,header_x)):continue
        label_words=[w['text'] for w in line if w['x1']<vals[0]['x0']-1]
        label=''.join(label_words)
        if not re.search(r'[\u4e00-\u9fff]',label):continue
        note=''
        m=re.search(r'(?<=[\u4e00-\u9fff])(\d{1,3})$',label)
        if m:note=m.group(1);label=label[:m.start()]
        rows.append([label,note,*[w['text'] for w in vals]]);last_y=line[0]['bottom']
    if len(rows)<4:return []
    return [{'rows':rows,'bbox':[0,header_y,page.width,last_y], 'header_present':True,
             'unit':units[-1], 'scope':statement_scope(before),
             'statement_title':list(STATEMENT.finditer(before))[-1].group(0).strip(),
             'method':'无边框报表：本页标题、币种单位、连续年份及右对齐金额列'}]


def extract_page(page, source, number):
    text=page.extract_text(x_tolerance=2) or ''
    # Filled background rectangles are not cell borders. Thin filled rules are.
    clean=page.filter(lambda o:o.get('object_type')!='rect' or not o.get('fill')
                      or min(o['width'],o['height'])<=1)
    tables=[]
    for t in clean.find_tables():
        rows=[[cell(c) for c in row] for row in t.extract()]
        if len(rows)<2:continue
        for row in rows:
            if row:row[0]=corrected_label(row[0],source)
        before=page.crop((0,0,page.width,max(1,t.bbox[1]))).extract_text() or ''
        units=re.findall(r'(?:单位[：:][^\n]{1,35}|人民币(?:亿元|万元|元))',before[-700:])
        tables.append({'rows':rows,'bbox':list(t.bbox),'header_present':header_row(rows[0]),
                       'unit':units[-1] if units else UNKNOWN_UNIT,
                       'scope':statement_scope(before),
                       'statement_title':list(STATEMENT.finditer(before))[-1].group(0).strip() if STATEMENT.search(before) else '',
                       'method':'PDF单元格边界：排除大面积填充背景，保留细线及真实边框'})
    if not tables:tables=borderless(page,text)
    return {'pdf_page':number,'section':'原PDF页面复查','text':text,'tables':tables,'height':page.height}


@lru_cache(maxsize=192)
def recovered_pages(rid, filename, sha, number):
    cache=ROOT/'data/recovered-tables'/f'{rid}-{number}.json'
    if cache.exists():
        saved=json.loads(cache.read_text(encoding='utf-8'))
        if saved.get('source_sha256')==sha and saved.get('parser_version')==VERSION:return saved['pages']
    source={'sha256':sha}
    with pdfplumber.open(ROOT/filename) as pdf:
        pages=[extract_page(pdf.pages[n-1],source,n) for n in range(max(1,number-1),number+1)]
    cache.parent.mkdir(parents=True,exist_ok=True)
    cache.write_text(json.dumps({'source_sha256':sha,'parser_version':VERSION,'pages':pages},ensure_ascii=False),encoding='utf-8')
    return pages


def recover(source, number):
    pages=recovered_pages(source['id'],source['path'],source['sha256'],number)
    ctx=table_contexts(pages);page=pages[-1];result=[]
    for ti,t in enumerate(page['tables']):
        contexts=ctx[(number,ti)]['rows']
        for ri,context in contexts.items():
            row=t['rows'][ri]
            if not data_row(row):continue
            headers=context['headers'];unit=context['unit'];scope=t['scope'];context_pages={number};statement_title=t.get('statement_title','')
            # Permit a true adjacent financial-statement continuation only when its
            # page-bottom/top geometry and columns agree. No unrelated unit transfer.
            if scope=='未指定口径' and ti==0 and len(pages)==2 and t['bbox'][1]<125:
                prev=pages[0]
                if prev['tables']:
                    pt=prev['tables'][-1];last=ctx[(prev['pdf_page'],len(prev['tables'])-1)]['last']
                    aligned=abs(t['bbox'][0]-pt['bbox'][0])<8 and abs(t['bbox'][2]-pt['bbox'][2])<8
                    matching_headers = not headers or (last and
                        [h['cells'] for h in headers] == [h['cells'] for h in last['headers']])
                    if (last and last['headers'] and matching_headers and aligned and pt['bbox'][3]>prev['height']-125
                        and len(row)==len(pt['rows'][-1]) and pt['scope']!='未指定口径'):
                        headers=last['headers'];unit=last['unit'];scope=pt['scope'];context_pages.add(prev['pdf_page'])
                        statement_title=pt.get('statement_title','')
            if not headers:continue
            context_pages.update(h['pdf_page'] for h in headers)
            label_unit=re.search(r'[（(](亿元|万元|元)(?:/股)?[）)]',row[0])
            if unit==UNKNOWN_UNIT and label_unit:unit='行标签单位：'+label_unit.group(0)
            display={'rows':[{'cells':h['cells'],'matched':False,'gap_before':False} for h in headers]+[{'cells':row,'matched':True,'gap_before':False}],
                     'header_present':True,'unit':unit,'title':context['title'] or statement_title,
                     'context_sources':[{'pdf_page':n,'local_pdf':f"/pdf/{source['id']}#page={n}"} for n in sorted(context_pages)]}
            body='\n'.join([display['title'],unit]+[' | '.join(r['cells']) for r in display['rows']]).strip()
            result.append({'id':f"{source['id']}-p{number}-recovered-t{ti}-r{ri}",
               'report_id':source['id'],'company':source['company'],'report_period':source['report_period'],
               'pdf_page':number,'section':page['section'],'scope':scope,'kind':'recovered_table_row',
               'text':body,'row_label':row[0],'table_header':' / '.join(' | '.join(h['cells']) for h in headers),
               'table_id':ti,'row_index':ri,'row_indices':[ri],'header_present':True,'unit':unit,
               'display_table':display,'display_tables':[display],
               'local_pdf':f"/pdf/{source['id']}#page={number}", 'preview':f"/preview/{source['id']}/{number}.png",
               'source_url':source['url']+f'#page={number}',
               'verification':'按原PDF几何结构自动复查，仍需核对原页', 'recovery_method':t['method']})
    return result
