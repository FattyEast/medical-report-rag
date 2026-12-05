"""Hybrid retrieval with per-company/per-metric coverage and PDF page recovery.

Uses only the query, corpus index and original reports. Evaluation files are never read.
"""
import re
from collections import OrderedDict
from search_reports import SOURCES, CONCEPTS, query_plan
from source_display import enrich
from table_recovery import recover
from retrieval_intent import is_parent


def positive_question(query):
    # Constraints remain in the model's original question, but do not become search targets.
    return re.split(r'不能|不得|不要|缺少哪家|若资料|请保留表中',query, maxsplit=1)[0]


def label_matches(chunk, term):
    label=re.sub(r'\s','',chunk.get('row_label',''))
    if not label:return False
    if term=='营业收入':
        label=re.sub(r'^[一二三四五六七八九十\d]+[、.]|^其中[：:]','',label)
        return bool(re.fullmatch(r'(?:营业收入|营业收入合计|营业总收入)(?:[（(](?:人民币)?(?:元|万元|亿元)[）)])?',label))
    return bool(re.search(CONCEPTS[term],label,re.I))


def scope_matches(chunk, scope):
    value=chunk.get('scope','')
    if scope=='parent':return is_parent(value)
    if scope=='consolidated':return '合并' in value and not is_parent(value)
    return not is_parent(value)


def row_quality(chunk, scope):
    tables=chunk.get('display_tables') or ([chunk['display_table']] if chunk.get('display_table') else [])
    reliable=bool(tables and all(t.get('header_present') for t in tables)) or chunk['kind']=='verified_table_row'
    unit=bool(re.search(r'单位[：:]|人民币元|行标签单位',chunk.get('text',''))) and '未识别到单位' not in chunk.get('text','')
    return (scope_matches(chunk,scope) and reliable,reliable,scope_matches(chunk,scope),unit,chunk['kind']=='recovered_table_row')


def retrieve(engine, query, mode='hybrid', company=''):
    base=engine.search(query,mode,company)
    base['results']=[enrich(c) for c in base['results']]
    if mode!='hybrid':return base
    clean=positive_question(query)
    plan=query_plan(clean)
    metrics=plan['primary_terms']
    # A policy question needs prose, not amounts from the same subject.
    if plan['intent']=='policy' or not metrics:return base
    if company:
        selected=[s for s in SOURCES if s['company']==company]
    else:
        selected=[s for s in SOURCES if s['company_keyword'] in query or s['stock_code'] in query]
        if not selected and re.search(r'(?:全部|所有|这?10家|这?十家).*公司|(?:全部|所有).*已入库',query):selected=list(SOURCES)
    if not selected:return base
    years='、'.join(dict.fromkeys(re.findall(r'20\d{2}',clean)))
    scopes=['consolidated','parent'] if plan['requested_scope']=='both' else [plan['requested_scope']]
    chosen=[];audit=[];missing=[];recovered_cache={}
    for source in selected:
        for metric in metrics:
            for scope in scopes:
                prefix={'consolidated':'合并报表','parent':'母公司报表'}.get(scope,'')
                subquery=f"{source['company']} {years} {prefix} {metric} 金额是多少"
                found=engine.search(subquery,mode,source['company'],limit=6)
                pool=[];visited=[]
                for c in found['results']:
                    ec=enrich(c);pool.append(ec);pool.extend(ec.get('related_fragments',[]))
                    page=c['pdf_page'];key=(source['id'],page)
                    if key not in recovered_cache:recovered_cache[key]=recover(source,page)
                    pool.extend(recovered_cache[key]);visited.append(page)
                targets=[c for c in pool if label_matches(c,metric) and c['kind']!='source_table_image']
                targets.sort(key=lambda c:row_quality(c,scope),reverse=True)
                if targets:
                    best=targets[0]
                    # Keep sibling metric rows on the same table, including capitalized dash cells.
                    siblings=[c for c in targets if c['pdf_page']==best['pdf_page'] and
                              c.get('table_id')==best.get('table_id') and c['kind']==best['kind']]
                    # Prefer the total for a revenue question; retain all explicitly requested R&D components.
                    keep=siblings[:8] if metric=='研发投入' else [best]
                    chosen.extend(keep)
                    if not scope_matches(best,scope):missing.append({'company':source['company'],'metric':metric,'scope':scope,'reason':'未找到明确要求口径的可用金额行'})
                else:
                    missing.append({'company':source['company'],'metric':metric,'scope':scope,'reason':'目标数据行未可靠恢复'})
                audit.append({'company':source['company'],'metric':metric,'scope':scope,'query':subquery,'candidate_pages':visited,
                              'selected_chunk_ids':[c['id'] for c in (keep if targets else [])]})
    # The original full-question search retains explanations/policy or contextual paragraphs.
    # For panoramic numeric queries, only a few such extras per company are useful.
    for c in base['results']:
        if len(selected)==1 or not any(x['company']==c['company'] for x in chosen):
            for extra in [c]+c.get('related_fragments',[]):
                repaired=any(x['report_id']==extra['report_id'] and x['pdf_page']==extra['pdf_page']
                             and x['kind']=='recovered_table_row' for x in chosen)
                if repaired and ('table_id' in extra or extra['kind']=='source_table_image'):
                    continue
                chosen.append(extra)
    groups=OrderedDict();seen=set()
    for c in chosen:
        if c['id'] in seen:continue
        seen.add(c['id']);c=dict(c);c.pop('related_fragments',None)
        key=(c['report_id'],c['pdf_page'])
        if key not in groups:
            c.setdefault('bm25_rank',None);c.setdefault('vector_rank',None);c.setdefault('score',0)
            c['related_fragments']=[];groups[key]=c
        elif len(groups[key]['related_fragments'])<10:
            groups[key]['related_fragments'].append(c)
    # A page round per company prevents a larger report from exhausting a shared result budget.
    per_company={s['company']:[c for c in groups.values() if c['company']==s['company']] for s in selected}
    results=[items[n] for n in range(max(map(len,per_company.values()),default=0)) for items in per_company.values() if n<len(items)]
    base.update(results=results,company_coverage={'requested':[s['company'] for s in selected],
               'returned':list(dict.fromkeys(c['company'] for c in results)),'balanced':len(selected)>1},
               retrieval_audit={'strategy':'按公司、指标与报表口径分别召回，再复查原PDF表格','searches':audit,'missing_evidence':missing,
                                'original_primary_pages':[{'report_id':c['report_id'],'pdf_page':c['pdf_page']} for c in base['results']]})
    base['notice']='混合检索按公司和指标逐项找依据，并复查原PDF表格。公司出现或页码命中不等于问题已有完整答案。'
    return base
