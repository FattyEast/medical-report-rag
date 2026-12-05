"""Display extracted cells with their headers; retain a direct original-page fallback."""
from functools import lru_cache
import re
import threading
import pypdfium2 as pdfium
from layout_documents import ROOT, read_layout
from search_reports import SOURCES, CONCEPTS
from table_context import table_contexts

render_lock = threading.Lock()


@lru_cache(maxsize=16)
def layout(rid):
    source = next(s for s in SOURCES if s['id'] == rid)
    return read_layout(source)


@lru_cache(maxsize=16)
def contexts(rid):
    return table_contexts(layout(rid))


def enrich(chunk):
    chunk['related_fragments'] = [enrich(c) for c in chunk.get('related_fragments', [])]
    page = layout(chunk['report_id'])[chunk['pdf_page']-1]
    chunk['preview'] = f"/preview/{chunk['report_id']}/{chunk['pdf_page']}.png"
    if chunk['kind'] == 'source_table_image':
        numeric_columns = sum(bool(re.search(r'\d[\d,.]*%?\s+[-(]?\d[\d,.]*', line))
                              for line in chunk['text'].splitlines())
        if numeric_columns < 2:
            chunk['kind'] = 'paragraph'
    if 'table_id' not in chunk:
        return chunk
    table = page['tables'][chunk['table_id']]
    columns = max(map(len, table['rows']), default=0)
    populated = sum(bool(cell.strip()) for row in table['rows'] for cell in row)
    slots = sum(map(len, table['rows']))
    if columns >= 10 and slots and populated / slots < 0.45:
        # Background rectangles can create many false, empty columns. Do not
        # present apparently precise but misaligned cells as a reliable table.
        chunk['kind'] = 'source_table_image'
        chunk['structure_warning'] = '表格列边界识别不稳定，请对照原页，未展示可能错位的数字列'
        chunk['display_tables'] = []
        chunk['display_table'] = None
        return chunk
    matched = set(chunk.get('row_indices', [chunk['row_index']]))
    focus=chunk.get('focus_terms', [])
    if focus:
        selected={i for i in matched if any(re.search(CONCEPTS[t],table['rows'][i][0],re.I) for t in focus if t in CONCEPTS)}
        if selected:
            matched=selected
    row_contexts = contexts(chunk['report_id'])[(chunk['pdf_page'], chunk['table_id'])]['rows']
    groups = {}
    for i in sorted(matched):
        if i not in row_contexts:
            continue  # Header/title rows are context, not additional matched data rows.
        context = row_contexts[i]
        key = tuple((h['pdf_page'], h['row_index']) for h in context['headers']), context['title']
        groups.setdefault(key, {'context': context, 'indices': []})['indices'].append(i)
    displays=[]
    for group in groups.values():
        context=group['context']
        rows=[{'cells':h['cells'], 'matched':False, 'gap_before':False} for h in context['headers']]
        rows += [{'cells':table['rows'][i], 'matched':True, 'gap_before':False} for i in group['indices']]
        sources=sorted({h['pdf_page'] for h in context['headers']} |
                       ({context['unit_page']} if context['unit_page'] else set()))
        displays.append({'rows':rows, 'header_present':bool(context['headers']), 'unit':context['unit'],
                         'title':context['title'], 'context_sources':[
                            {'pdf_page':n,'local_pdf':f"/pdf/{chunk['report_id']}#page={n}"} for n in sources]})
    chunk['display_tables']=displays
    chunk['display_table']=displays[0] if displays else None
    return chunk


def preview(rid, number):
    source = next((s for s in SOURCES if s['id'] == rid), None)
    if source is None or not 1 <= number <= source['pdf_page_count']:
        raise ValueError('Unknown page')
    path = ROOT / 'data/previews' / f'{rid}-{number}.png'
    with render_lock:
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            doc = pdfium.PdfDocument(str(ROOT / source['path']))
            try:
                page = doc[number-1]
                bitmap = page.render(scale=1.6)
                bitmap.to_pil().save(path)
                bitmap.close()
                page.close()
            finally:
                doc.close()
        return path.read_bytes()
