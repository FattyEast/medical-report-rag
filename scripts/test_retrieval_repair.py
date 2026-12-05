"""Offline checks for the financial context bugs, including unsafe alternatives."""
import json
from pathlib import Path
import unittest
from table_context import table_contexts, UNKNOWN_UNIT
from table_recovery import recover, corrected_label, ROOT
from retrieval_pipeline import label_matches, positive_question, scope_matches


class ContextTests(unittest.TestCase):
    def table(self, rows):
        return {'rows':rows,'unit':'单位：元','header_present':True,'bbox':[10,100,500,700]}

    def contexts(self,rows):
        return table_contexts([{'pdf_page':1,'section':'测试','tables':[self.table(rows)]}])[(1,0)]['rows']

    def test_empty_cashflow_item_does_not_erase_years(self):
        ctx=self.contexts([['项目','2025年','2024年'],['支付保单红利的现金','',''],['经营活动产生的现金流量净额','20.00','10.00']])
        self.assertEqual(ctx[2]['headers'][0]['cells'],['项目','2025年','2024年'])

    def test_year_words_and_dash_are_preserved(self):
        ctx=self.contexts([['','本年度','上年度'],['费用化研发投入','25.00','22.00'],['资本化研发投入','-','-']])
        self.assertEqual(ctx[2]['headers'][0]['cells'],['','本年度','上年度'])
        self.assertIn(2,ctx)

    def test_new_business_section_resets_headers(self):
        ctx=self.contexts([['项目','2025年','2024年'],['营业收入','20.00','10.00'],['主营业务分地区情况','',''],['境外','4.00','3.00']])
        self.assertFalse(ctx[3]['headers'])

    def test_unrelated_pages_do_not_supply_header(self):
        a={'pdf_page':1,'section':'甲','tables':[self.table([['项目','2025年','2024年'],['收入','1.00','2.00']])]}
        b={'pdf_page':2,'section':'乙','tables':[self.table([['现金','3.00','4.00'],['余额','2.00','3.00']])]}
        self.assertFalse(table_contexts([a,b])[(2,0)]['rows'][0]['headers'])

    def test_company_revenue_not_product_revenue(self):
        self.assertTrue(label_matches({'row_label':'营业收入（元）'},'营业收入'))
        self.assertFalse(label_matches({'row_label':'境外营业收入'},'营业收入'))
        self.assertFalse(label_matches({'row_label':'主营业务收入'},'营业收入'))

    def test_constraints_are_not_search_targets(self):
        self.assertNotIn('产品收入',positive_question('请列出公司营业收入，不能用产品收入代替。'))

    def test_unknown_scope_is_not_consolidated(self):
        self.assertFalse(scope_matches({'scope':'未指定口径'},'consolidated'))
        self.assertFalse(scope_matches({'scope':'母公司报表'},'consolidated'))

    def test_glyph_rule_is_file_bound(self):
        self.assertEqual(corrected_label('营业收入三元',{'sha256':'different-file'}),'营业收入三元')


class PdfRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sources={s['id']:s for s in json.loads((ROOT/'sources.json').read_text(encoding='utf-8'))}

    def test_shaded_table_keeps_two_units_and_values(self):
        rows=recover(self.sources['snibe-2025'],8)
        cf=next(r for r in rows if r['row_label']=='经营活动产生的现金流量净额（元）')
        self.assertIn('1,522,397,398.33',cf['text']);self.assertIn('2025年',cf['text'])
        self.assertIn('（元）',cf['unit'])

    def test_borderless_statement_preserves_note_column(self):
        rows=recover(self.sources['mindray-2025'],215)
        cf=next(r for r in rows if r['row_label']=='经营活动产生的现金流量净额')
        self.assertEqual(cf['scope'],'合并报表')
        self.assertEqual(cf['display_table']['rows'][-1]['cells'],['经营活动产生的现金流量净额','62','10,144,968,535','12,432,041,281'])

    def test_parent_statement_is_separate(self):
        cf=next(r for r in recover(self.sources['mindray-2025'],222) if r['row_label']=='经营活动产生的现金流量净额')
        self.assertTrue(scope_matches(cf,'parent'));self.assertIn('7,088,746,491',cf['text'])

    def test_repeated_headers_keep_adjacent_statement_scope(self):
        cf=next(r for r in recover(self.sources['snibe-2025'],88) if r['row_label']=='经营活动产生的现金流量净额')
        self.assertEqual(cf['scope'],'合并报表')
        self.assertEqual([s['pdf_page'] for s in cf['display_table']['context_sources']],[87,88])
        self.assertIn('单位：元',cf['text'])

    def test_adjusted_header_does_not_collapse(self):
        row=next(r for r in recover(self.sources['dirui-2025'],8) if r['row_label']=='营业收入（元）')
        self.assertEqual(len(row['display_table']['rows']),3)
        self.assertIn('调整前',row['text']);self.assertIn('调整后',row['text'])
        self.assertIn('977,237,480.26',row['text'])


if __name__=='__main__':unittest.main()
