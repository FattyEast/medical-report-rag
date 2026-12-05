"""Local BM25 + dense retrieval. No answer generation or paid API calls."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import time
from zoneinfo import ZoneInfo

import jieba
import numpy as np
from fastembed import TextEmbedding
from rank_bm25 import BM25Okapi
from retrieval_intent import classify, page_scope, is_parent, eligible_scope, evidence_tier

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / 'data/index'
MODEL = 'BAAI/bge-small-zh-v1.5'
STOP = set('的 了 是 在 和 与 及 为 于 请 问 多少 什么 怎么 是否 相比'.split())
STOP.update('年 年度 报告 公司 医疗 业务 有 多大 比 提高 百分之 几 账面 金额'.split())
CONCEPTS = {
    '营业收入': r'营业收入|营收|销售规模|收入规模',
    '主营业务收入': r'主营业务收入',
    '归母净利润': r'归母净利润|归属于(?:上市公司股东|母公司(?:所有者|(?:普通股)?股东))的净利润',
    '扣非净利润': r'扣非(?:归母)?净利润|扣除非经常性损益(?:后的|的)?净利润|归属于[^；\n]{0,20}扣除非经常性损益的净利润',
    '净利润': r'净利润', '存货': r'存货|库存(?!现金|股)', '库存现金': r'库存现金', '应收账款': r'应收账款|应收帐款',
    '经营活动产生的现金流量净额': r'经营活动产生的现金流量净额|经营现金流(?:量)?(?:净额)?|经营活动净现金流|经营现金净流量',
    '投资活动产生的现金流量净额': r'投资活动产生的现金流量净额|投资现金流',
    '筹资活动产生的现金流量净额': r'筹资活动产生的现金流量净额|筹资现金流',
    '研发投入': r'研发投入', '研发费用': r'研发费用', '毛利率': r'毛利率',
    '营业成本': r'营业成本', '合同负债': r'合同负债', '磁共振': r'磁共振|\bMR\b|\bMRI\b',
}
jieba.setLogLevel(40)
for term in CONCEPTS:
    jieba.add_word(term)
SOURCES = json.loads((ROOT / 'sources.json').read_text(encoding='utf-8'))
for source in SOURCES:
    jieba.add_word(source['company'])
    jieba.add_word(source['company_keyword'])


def tokens(text):
    base = [x.lower() for x in jieba.lcut(text) if x.strip() and x not in STOP and re.search(r'[\w\u4e00-\u9fff]', x)]
    return base + [term for term, pattern in CONCEPTS.items() if re.search(pattern, text, re.I)]


def query_plan(query):
    content = query
    for source in SOURCES:
        for name in [source['company'], source['company_keyword'], source['stock_code']]:
            content = content.replace(name, ' ')
    content = re.sub(r'20\d{2}年?', ' ', content)
    terms = [term for term, pattern in CONCEPTS.items() if re.search(pattern, query, re.I)]
    explanations = []
    if '做生意' in query and '现金' in query and ('减去' in query or '净' in query):
        terms.append('经营活动产生的现金流量净额')
        explanations.append('将“做生意的现金流入减流出”作为经营现金流净额的候选解释，请核对是否符合你的原意')
    return {'content': content, 'terms': list(dict.fromkeys(terms)), 'explanations': explanations,
            **classify(query, terms)}


def encoder(offline=False):
    if offline:
        os.environ['HF_HUB_OFFLINE'] = '1'
    return TextEmbedding(model_name=MODEL, cache_dir=str(ROOT / 'models'), threads=4,
                         local_files_only=offline)


def legacy_chunks():
    chunks = []
    def add(source, page, section, text, kind, verification):
        title = f"{source['company']} {source['report_period']}年年度报告 {section}"
        chunks.append({'id': f"{source['id']}-p{page}-{len(chunks):05}",
                       'report_id': source['id'], 'company': source['company'],
                       'report_period': source['report_period'], 'pdf_page': page,
                       'section': section, 'kind': kind, 'text': text,
                       'search_text': title + '\n' + text,
                       'source_url': source['url'] + f'#page={page}',
                       'verification': verification})
    for source in SOURCES:
        pages = json.loads((ROOT / 'data/extracted' / (source['id'] + '.pages.json')).read_text(encoding='utf-8'))
        section = '封面与前言'
        for page in pages:
            lines = [s.strip() for s in page['text'].splitlines() if s.strip()]
            lines = [s for s in lines if not re.fullmatch(r'\d+(?:\s*/\s*\d+)?', s)
                     and not ('年度报告' in s and ('股份有限公司' in s) and len(s) < 70)]
            is_contents = any(s == '目录' for s in lines[:3])
            if is_contents:
                this_section = '目录'
            else:
                page_sections = []
                for line in lines:
                    if re.match(r'^第[一二三四五六七八九十]+节\s*\S+', line) and not re.search(r'\.{3}|…', line):
                        section = line
                        page_sections.append(line)
                this_section = ' / '.join(page_sections) if page_sections else section
            # Stay within each PDF page; modest overlap preserves neighboring context.
            text = '\n'.join(lines)
            start = 0
            while start < len(text):
                end = min(start + 330, len(text))
                if end < len(text):
                    boundary = max(text.rfind('\n', start + 180, end), text.rfind('。', start + 180, end))
                    if boundary > start:
                        end = boundary + 1
                body = text[start:end].strip()
                if body:
                    add(source, page['pdf_page'], this_section, body, 'page_text',
                        '原文自动提取；未逐块核验；图片与跨页表格仍需检查')
                if end == len(text):
                    break
                start = max(start + 1, end - 50)
        # Index source table cells, not evaluation answers. These four rows were visually checked.
        for path in sorted((ROOT / 'data/sample-tables').glob(source['id'] + '-p*.json')):
            data = json.loads(path.read_text(encoding='utf-8'))
            for table in data['tables']:
                if not table or not any('2025年' in str(c) for c in table[0]):
                    continue
                headers = [(c or '').replace('\n', '') for c in table[0]]
                for row in table[1:]:
                    label = (row[0] or '').replace('\n', '')
                    if label not in ['营业收入', '营业收入（元）', '归属于上市公司股东的净利润',
                                     '归属于上市公司股东的净利润（元）',
                                     '归属于上市公司股东的扣除非经常性损益的净利润',
                                     '归属于上市公司股东的扣除非经常性损益的净利润（元）',
                                     '经营活动产生的现金流量净额', '经营活动产生的现金流量净额（元）']:
                        continue
                    body = label + '；金额单位：人民币元；' + '；'.join(
                        f'{h}：{(v or "").replace(chr(10), "")}' for h, v in zip(headers[1:], row[1:]))
                    add(source, data['pdf_page'], '第二节 公司简介和主要财务指标 / 主要会计数据',
                        body, 'verified_table_row', '该表格行、年份、单位已对照原PDF核验')
    return chunks


def make_chunks():
    from layout_documents import make_layout_chunks, read_layout
    from table_context import contextual_chunks
    chunks = make_layout_chunks(SOURCES)
    layouts = {s['id']: read_layout(s) for s in SOURCES}
    for source in SOURCES:
        chunks = contextual_chunks(source, layouts[source['id']], chunks)
    for chunk in legacy_chunks():
        if chunk['kind'] != 'verified_table_row':
            continue
        label = chunk['text'].split('；')[0]
        page = layouts[chunk['report_id']][chunk['pdf_page']-1]
        for ti, table in enumerate(page['tables']):
            for ri, row in enumerate(table['rows']):
                if row[0] == label:
                    chunk.update(table_id=ti, row_index=ri, row_indices=[ri], row_label=label,
                                 header_present=table['header_present'], unit='人民币元', scope='主要财务指标')
        chunks.append(chunk)
    return chunks


def build():
    INDEX.mkdir(parents=True, exist_ok=True)
    chunks = make_chunks()
    model = encoder(offline=any((ROOT / 'models').rglob('model_optimized.onnx')))
    # Detect truncation before embedding: all metadata is part of the model input.
    tokenizer = model.model.tokenizer
    tokenizer.no_truncation()
    lengths = [len(x.ids) for x in tokenizer.encode_batch([c['search_text'] for c in chunks])]
    if max(lengths) > 512:
        raise ValueError(f'Chunk exceeds model context: {max(lengths)} tokens')
    tokenizer.enable_truncation(max_length=512)
    cached = {}
    progress = INDEX / 'embedding-progress.npz'
    if progress.exists():
        with np.load(progress, allow_pickle=False) as saved:
            if str(saved['model']) == MODEL:
                cached.update(zip(saved['texts'].tolist(), saved['vectors']))
    if all((INDEX / f).exists() for f in ['metadata.json', 'chunks.json', 'vectors.npy']):
        old_meta = json.loads((INDEX / 'metadata.json').read_text(encoding='utf-8'))
        if old_meta['model'] == MODEL:
            old_chunks = json.loads((INDEX / 'chunks.json').read_text(encoding='utf-8'))
            old_vectors = np.load(INDEX / 'vectors.npy', allow_pickle=False)
            cached.update({c['search_text']: v for c, v in zip(old_chunks, old_vectors)})
    vectors = [cached.get(c['search_text']) for c in chunks]
    pending = [i for i, v in enumerate(vectors) if v is None]
    print(f'Reusing {len(chunks)-len(pending)} vectors; computing {len(pending)}', flush=True)
    start = time.time()
    for n, vector in enumerate(model.embed([chunks[i]['search_text'] for i in pending], batch_size=16), 1):
        vectors[pending[n-1]] = vector
        if n % 200 == 0:
            complete = [i for i, v in enumerate(vectors) if v is not None]
            temporary = INDEX / 'embedding-progress.pending.npz'
            np.savez(temporary, model=MODEL,
                     texts=np.asarray([chunks[i]['search_text'] for i in complete]),
                     vectors=np.asarray([vectors[i] for i in complete], dtype=np.float32))
            temporary.replace(progress)
            print(f'Embedded {n}/{len(pending)} chunks ({time.time()-start:.0f}s)', flush=True)
    matrix = np.asarray(vectors, dtype=np.float32)
    matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
    assert matrix.shape[0] == len(chunks) and np.isfinite(matrix).all()
    np.save(INDEX / 'vectors.npy', matrix)
    (INDEX / 'chunks.json').write_text(json.dumps(chunks, ensure_ascii=False), encoding='utf-8')
    token_lists = [tokens(c['text']) for c in chunks]
    (INDEX / 'tokens.json').write_text(json.dumps(token_lists, ensure_ascii=False), encoding='utf-8')
    meta = {'built_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), 'model': MODEL,
            'chunks': len(chunks), 'dimensions': matrix.shape[1], 'max_input_tokens': max(lengths),
            'documents': len(SOURCES), 'pages': sum(s['pdf_page_count'] for s in SOURCES),
            'by_kind': dict(Counter(c['kind'] for c in chunks)), 'rrf_k': 60,
            'source_hashes': {s['id']: s['sha256'] for s in SOURCES},
            'companies': [{k: s.get(k, '') for k in ['id', 'company', 'stock_code', 'business_focus', 'report_period']} for s in SOURCES],
            'scope': f"{len(SOURCES)}份年报按段落和表格结构解析；原试点8条财务表格行已核验；其余片段并非逐条核验，复杂表头仍需复核",
            'pipeline_version': 4, 'keyword_strategy': '正文BM25+财务术语规范化+金额/政策意图排序+口径过滤+同页片段补充',
            'table_context_strategy': '表内分段表头；相邻页几何与列数校验；保留表头和单位来源页'}
    meta['model_files_sha256'] = {str(p.relative_to(ROOT / 'models')).replace('\\', '/'):
                                hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in sorted((ROOT / 'models').rglob('*'))
                                if p.is_file() and p.name in ['model_optimized.onnx', 'tokenizer.json', 'config.json']}
    (INDEX / 'metadata.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(meta, ensure_ascii=False), flush=True)


class Search:
    def __init__(self):
        self.chunks = json.loads((INDEX / 'chunks.json').read_text(encoding='utf-8'))
        self.vectors = np.load(INDEX / 'vectors.npy', allow_pickle=False)
        self.bm25 = BM25Okapi(json.loads((INDEX / 'tokens.json').read_text(encoding='utf-8')))
        self.model = encoder(offline=True)
        from layout_documents import read_layout
        pages={s['id']:read_layout(s) for s in SOURCES}
        for c in self.chunks:
            c['scope']=page_scope(pages[c['report_id']][c['pdf_page']-1]['text'],c.get('scope','未指定口径'))
        assert len(self.chunks) == len(self.vectors)

    def search(self, query, mode='hybrid', company='', limit=6):
        query = query.strip()
        if not query or len(query) > 500:
            raise ValueError('请输入1至500字的问题')
        if mode not in ['bm25', 'vector', 'hybrid']:
            raise ValueError('Unknown search mode')
        if company and company not in [s['company'] for s in SOURCES]:
            raise ValueError('Unknown company')
        detected = [s['company'] for s in SOURCES if s['company_keyword'] in query or s['stock_code'] in query]
        effective = company or (detected[0] if len(detected) == 1 else '')
        selected = {company} if company else set(detected)
        plan = query_plan(query)
        eligible = np.array([i for i, c in enumerate(self.chunks) if not selected or c['company'] in selected])
        eligible = np.array([i for i in eligible if eligible_scope(self.chunks[i].get('scope','未指定口径'),plan['requested_scope'])], dtype=int)
        bm = self.bm25.get_scores(tokens(plan['content']) + plan['terms'])
        for i in eligible:
            c = self.chunks[i]
            for term in plan['terms']:
                pattern = CONCEPTS[term]
                if re.search(pattern, c.get('row_label', ''), re.I):
                    bm[i] += 5
                elif re.search(pattern, c['text'], re.I):
                    bm[i] += 2
        order_b = sorted(eligible, key=lambda i: (-bm[i], i))
        dense = np.zeros(len(self.chunks))
        if mode != 'bm25':
            q = np.asarray(next(iter(self.model.query_embed(query))), dtype=np.float32)
            q /= max(np.linalg.norm(q), 1e-12)
            dense = self.vectors @ q
        order_v = sorted(eligible, key=lambda i: (-dense[i], i))
        rank_b = {int(i): n for n, i in enumerate(order_b, 1)}
        rank_v = {int(i): n for n, i in enumerate(order_v, 1)}
        if len(selected) > 1:
            # Rank within each requested company before fusion, so a large report
            # cannot exhaust the entire candidate pool of a smaller company.
            def company_ranks(order):
                counts = Counter()
                ranks = {}
                for i in order:
                    name = self.chunks[int(i)]['company']
                    counts[name] += 1
                    ranks[int(i)] = counts[name]
                return ranks
            rank_b, rank_v = company_ranks(order_b), company_ranks(order_v)
        if mode == 'hybrid':
            candidates = {i for ranks in [rank_b, rank_v] for i, rank in ranks.items() if rank <= 60}
            scores = {i: (1/(60+rank_b[i]) if rank_b[i] <= 60 and bm[i] > 0 else 0)
                         + (1/(60+rank_v[i]) if rank_v[i] <= 60 else 0) for i in candidates}
            order = sorted(candidates, key=lambda i: (-scores[i], i))
        else:
            order = order_b if mode == 'bm25' else order_v
            scores = bm if mode == 'bm25' else dense
        tiers={int(i):evidence_tier(self.chunks[int(i)],plan,CONCEPTS) for i in order} if mode!='vector' else {}
        if mode!='vector' and plan['intent'] in ['amount','policy']:
            # Preserve original ranking inside each evidence tier; no answer-dependent rules.
            order=sorted(order,key=lambda i:(-tiers[int(i)],
                is_parent(self.chunks[int(i)].get('scope','')) if plan['requested_scope']=='unspecified' and plan['intent']=='amount' else False))
        if len(selected) > 1:
            groups = {s['company']: [] for s in SOURCES if s['company'] in selected}
            found_pages = set()
            for i in order:
                c = self.chunks[int(i)]
                key = (c['report_id'], c['pdf_page'])
                if key not in found_pages:
                    groups[c['company']].append(i)
                    found_pages.add(key)
            # Round-robin distinct pages; keep within-company ordering unchanged.
            heads = [indices[n] for n in range(max(map(len, groups.values()), default=0))
                     for indices in groups.values() if n < len(indices)]
            head_set = set(heads)
            order = heads + [i for i in order if i not in head_set]
        results = []
        seen_pages = set()
        for i in order:
            c = dict(self.chunks[int(i)])
            page_key = (c['report_id'], c['pdf_page'])
            if page_key in seen_pages:
                continue
            seen_pages.add(page_key)
            c.pop('search_text')
            c.update(score=float(scores[i]), bm25_rank=rank_b[int(i)], vector_rank=rank_v[int(i)] if mode != 'bm25' else None,
                     local_pdf=f"/pdf/{c['report_id']}#page={c['pdf_page']}", evidence_tier=tiers.get(int(i)),
                     focus_terms=plan['primary_terms'] if plan['intent']=='amount' else [])
            # Preserve distinct, relevant same-page evidence instead of silently discarding it.
            same_page = [j for j in order if j != i and self.chunks[int(j)]['report_id'] == c['report_id']
                         and self.chunks[int(j)]['pdf_page'] == c['pdf_page']]
            supplements = []
            covered = {c['table_id']:set(c.get('row_indices', []))} if 'table_id' in c else {}
            for j in same_page:
                other = self.chunks[int(j)]
                if mode == 'bm25' and bm[j] <= 0:
                    continue
                if 'table_id' in other:
                    covered_rows = covered.setdefault(other['table_id'], set())
                    if set(other.get('row_indices', [])) <= covered_rows:
                        continue
                    covered_rows.update(other.get('row_indices', []))
                if other['text'] in c['text'] or any(other['text'] == s['text'] for s in supplements):
                    continue
                supplement = dict(other)
                supplement.pop('search_text')
                supplement.update(local_pdf=c['local_pdf'], bm25_rank=rank_b[int(j)],
                                  vector_rank=rank_v[int(j)] if mode != 'bm25' else None,
                                  focus_terms=c['focus_terms'])
                supplements.append(supplement)
                if len(supplements) == 2:
                    break
            c['related_fragments'] = supplements
            results.append(c)
            if len(results) >= limit:
                break
        return {'query': query, 'mode': mode, 'company_filter': effective or ('、'.join(detected) if detected else '全部公司'),
                'company_coverage': {'requested': [s['company'] for s in SOURCES if s['company'] in selected],
                                     'returned': list(dict.fromkeys(c['company'] for c in results)),
                                     'balanced': len(selected) > 1},
                'query_plan': {'keywords': list(dict.fromkeys(tokens(plan['content']) + plan['terms'])),
                               'financial_terms': plan['terms'], 'explanations': plan['explanations'],
                               'intent':plan['intent'], 'requested_scope':plan['requested_scope'],
                               'unknown_scope_retained':plan['requested_scope']=='consolidated'},
                'notice': '这是相关原文，不是生成答案。分数不是正确概率；资料不相关时请勿据此作答。', 'results': results}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--build', action='store_true')
    parser.add_argument('--query')
    parser.add_argument('--mode', default='hybrid', choices=['bm25', 'vector', 'hybrid'])
    args = parser.parse_args()
    if args.build:
        build()
    elif args.query:
        print(json.dumps(Search().search(args.query, args.mode), ensure_ascii=False, indent=2))
