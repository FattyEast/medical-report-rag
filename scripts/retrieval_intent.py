"""Transparent query-intent and statement-scope rules, independent of evaluation answers."""
import re

POLICY = re.compile(r'会计政策|计价|计量方法|计量原则|确认条件|如何核算|怎么核算|核算方法|采用什么|采用何种')
AMOUNT = re.compile(r'多少|金额|余额|账面价值|账面金额|规模|同比|百分之几|净额|列出|排序|排名|统计|比值|差额|亿元|万元')
EXPLANATION = re.compile(r'为什么|原因|如何理解|怎么解释')
POLICY_PASSAGE = re.compile(r'会计政策|计价|计量|确认条件|核算|采用.{0,12}法')
PARENT_ATTRIBUTION = re.compile(r'归属于母公司(?:所有者|(?:普通股)?股东)?(?:的)?')


def classify(query, terms):
    policy, amount = bool(POLICY.search(query)), bool(AMOUNT.search(query))
    intent = 'mixed' if policy and amount else 'policy' if policy else 'explanation' if EXPLANATION.search(query) else 'amount' if amount else 'general'
    scope_text = PARENT_ATTRIBUTION.sub('', query)
    parent = bool(re.search(r'母公司|单体', scope_text))
    consolidated = bool(re.search(r'合并(?:报表|口径)?', scope_text))
    financial = bool(terms or re.search(r'报表|资产|负债|权益|利润|收入|成本|现金流', query))
    scope = ('both' if parent and consolidated else 'parent' if parent else 'consolidated' if consolidated else 'unspecified') if financial else 'unspecified'
    primary = list(terms)
    if '扣非净利润' in primary:
        primary = [t for t in primary if t not in ['归母净利润', '净利润']]
    elif '归母净利润' in primary:
        primary = [t for t in primary if t != '净利润']
    return {'intent':intent, 'requested_scope':scope, 'primary_terms':primary}


def page_scope(text, fallback):
    """Use explicit statement/note headings, not incidental mentions of a parent."""
    top='\n'.join(text.splitlines()[:12])
    if re.search(r'合并(?:财务报表|资产负债表|利润表|现金流量表|(?:股东|所有者)权益变动表)',top):
        return '合并报表／附注'
    if re.search(r'母公司(?:财务报表|报表|资产负债表|利润表|现金流量表)',top):
        return '母公司报表／附注'
    return fallback


def is_parent(scope):
    return '单体' in scope or '母公司' in scope


def eligible_scope(scope, requested):
    if requested == 'parent':
        return is_parent(scope)
    if requested == 'consolidated':
        return not is_parent(scope)  # Unknown scope remains clearly labelled as unknown.
    return True


def evidence_tier(chunk, plan, patterns):
    """A soft ordering rule for BM25/hybrid; never manufactures values or drops results."""
    terms=plan['primary_terms']
    if not terms or plan['intent'] not in ['amount','policy']:
        return 0
    text=chunk['text']
    def column_match(term):
        header=chunk.get('table_header','')
        return bool(re.search(patterns[term],header,re.I)) or (term=='主营业务收入' and '主营业务' in text and '营业收入' in header)
    matches=[bool(re.search(patterns[t], text, re.I)) or column_match(t) for t in terms]
    if not all(matches):
        return 0
    if plan['intent']=='policy':
        return 3 if POLICY_PASSAGE.search(text) and chunk['kind']=='paragraph' else 1
    labels=chunk.get('row_label','').split(' | ')
    label_match=all(any(re.search(patterns[t], label, re.I) for label in labels) for t in terms)
    if (label_match or all(column_match(t) for t in terms)) and re.search(r'\d[\d,]*\.\d+|\d{1,3}(?:,\d{3})+',text):
        return 3
    # Borderless statement rows can also be identified without parsing their values.
    row_matches=[]
    for term in terms:
        found=False
        for line in text.splitlines():
            m=re.search(patterns[term],line,re.I)
            if m and m.start()<8 and re.match(r'[（(](?:元|万元)[）)]\s*[-(]?\d|\s+[-(]?\d',line[m.end():]):
                found=True
        row_matches.append(found)
    if all(row_matches):
        return 3
    if chunk['kind'] in ['table_row','verified_table_row','source_table_image'] and re.search(r'\d[\d,]*\.\d+|\d{1,3}(?:,\d{3})+',text):
        return 2
    return 1
