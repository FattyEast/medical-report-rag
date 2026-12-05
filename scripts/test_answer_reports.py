"""Offline guard checks. These do not measure real model answer accuracy."""
import copy
import json
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch, Mock
import requests
from answer_reports import prepare, validate, parse_response, generate, AnswerError


def fixture():
    return {'query': '甲公司2025年营业收入是多少？',
            'company_coverage': {'requested': ['甲公司']},
            'results': [{'id': 'alpha-1', 'report_id': 'alpha', 'company': '甲公司',
                         'report_period': '2025', 'pdf_page': 8, 'kind': 'paragraph',
                         'text': '2025年营业收入为100万元。', 'related_fragments': []}]}


def valid():
    return {'status': 'answered', 'claims': [{'text': '甲公司2025年营业收入为100万元。',
            'kind': 'reported', 'support': [{'source_id': 'S1', 'quote': '2025年营业收入为100万元。'}]}], 'gaps': []}


class AnswerTests(unittest.TestCase):
    def response(self, claims, gaps):
        return {'status':'completed','output':[{'type':'message','content':[{
            'type':'output_text','text':json.dumps({'claims':claims,'gaps':gaps},ensure_ascii=False)}]}]}

    def test_status_derived_without_discarding_real_gaps(self):
        p=prepare(fixture());claims=valid()['claims']
        self.assertEqual(parse_response(self.response(claims,[]),p)['status'],'answered')
        a=parse_response(self.response(claims,['缺少上一年收入，无法计算同比。']),p)
        self.assertEqual(a['status'],'partial');self.assertEqual(a['claims'],claims)
        self.assertEqual(a['gaps'],['缺少上一年收入，无法计算同比。'])
        self.assertEqual(parse_response(self.response([],['缺少目标年份资料。']),p)['status'],'insufficient')
        with self.assertRaises(AnswerError):parse_response(self.response([],[]),p)

    def test_derived_status_respects_missing_company(self):
        r=fixture();r['company_coverage']['requested'].append('乙公司')
        a=parse_response(self.response(valid()['claims'],[]),prepare(r))
        self.assertEqual(a['status'],'partial');self.assertIn('乙公司',a['gaps'][0])

    def test_rejected_output_saved_without_credentials(self):
        claims=valid()['claims'];claims[0]['support'][0]['quote']='不存在的原文金额999万元'
        body=self.response(claims,[])
        response=Mock(status_code=200);response.json.return_value=body
        with tempfile.TemporaryDirectory() as temp, patch('answer_reports.ROOT',Path(temp)), \
             patch('answer_reports.config',return_value={'OPENAI_API_KEY':'fake-secret','OPENAI_MODEL':'test'}), \
             patch('answer_reports.requests.post',return_value=response) as post:
            with self.assertRaises(AnswerError):generate(prepare(fixture()))
            files=list((Path(temp)/'data/answers').glob('*.json'));self.assertEqual(len(files),1)
            saved=files[0].read_text('utf8');record=json.loads(saved)
            self.assertEqual(record['validation'],'rejected')
            self.assertEqual(json.loads(record['raw_output_text'])['claims'],claims)
            self.assertNotIn('fake-secret',saved);post.assert_called_once()

    def test_traceable_answer(self):
        self.assertEqual(validate(valid(), prepare(fixture())), valid())

    def test_unknown_citation(self):
        a = valid(); a['claims'][0]['support'][0]['source_id'] = 'S99'
        with self.assertRaises(AnswerError): validate(a, prepare(fixture()))

    def test_invented_quote(self):
        a = valid(); a['claims'][0]['support'][0]['quote'] = '2025年营业收入为999万元。'
        with self.assertRaises(AnswerError): validate(a, prepare(fixture()))

    def test_unreferenced_claim(self):
        a = valid(); a['claims'][0]['support'] = []
        with self.assertRaises(AnswerError): validate(a, prepare(fixture()))

    def test_missing_company_blocks_complete(self):
        r = fixture(); r['company_coverage']['requested'].append('乙公司')
        with self.assertRaises(AnswerError): validate(valid(), prepare(r))

    def test_image_table_excluded(self):
        r = fixture(); r['results'][0]['kind'] = 'source_table_image'
        p = prepare(r)
        self.assertFalse(p['sources']); self.assertEqual(len(p['excluded']), 1)

    def test_missing_header_excluded(self):
        r = fixture(); r['results'][0]['table_id'] = 0
        self.assertFalse(prepare(r)['sources'])

    def test_whole_table_and_context_pages_preserved(self):
        r = fixture(); c = r['results'][0]; c['table_id'] = 0
        c['display_tables'] = [{'header_present': True, 'title': '贸易业务', 'unit': '万元',
                                'rows': [{'cells': ['项目', '2025', '2024调整后']},
                                         {'cells': ['代理产品', '100', '90']}],
                                'context_sources': [{'pdf_page': 7}]}]
        p = prepare(r)
        self.assertIn('代理产品 | 100 | 90', p['sources'][0]['content'])
        self.assertIn('2024调整后', p['sources'][0]['content'])
        self.assertEqual(p['sources'][0]['context_pages'], [7])
        self.assertFalse(prepare(r, max_chars=5)['sources'])

    def test_incomplete_and_refusal(self):
        for b in [{'status': 'incomplete'}, {'status': 'completed', 'output': [
                {'type': 'message', 'content': [{'type': 'refusal'}]}]}]:
            with self.assertRaises(AnswerError): parse_response(b, prepare(fixture()))

    def test_no_key_never_calls_api(self):
        with patch('answer_reports.config', return_value={'OPENAI_API_KEY': '', 'OPENAI_MODEL': 'test'}), patch('answer_reports.requests.post') as post:
            with self.assertRaises(AnswerError): generate(prepare(fixture()))
            post.assert_not_called()

    def test_no_retry_and_no_secret_in_error(self):
        cfg = {'OPENAI_API_KEY': 'fake-private-test-key', 'OPENAI_MODEL': 'test'}
        with patch('answer_reports.config', return_value=cfg), patch('answer_reports.requests.post', side_effect=requests.Timeout('fake-private-test-key')) as post:
            with self.assertRaises(AnswerError) as caught: generate(prepare(fixture()))
            self.assertNotIn(cfg['OPENAI_API_KEY'], str(caught.exception))
            post.assert_called_once()

    def test_http_error_no_raw_body(self):
        with patch('answer_reports.config', return_value={'OPENAI_API_KEY': 'fake', 'OPENAI_MODEL': 'test'}), patch('answer_reports.requests.post', return_value=Mock(status_code=401)):
            with self.assertRaisesRegex(AnswerError, '认证'): generate(prepare(fixture()))

    def test_insufficient_has_no_claims(self):
        a = {'status': 'insufficient', 'claims': [], 'gaps': ['未找到所需年份的资料。']}
        self.assertEqual(validate(a, prepare(fixture())), a)
        a['claims'] = valid()['claims']
        with self.assertRaises(AnswerError): validate(a, prepare(fixture()))


if __name__ == '__main__':
    unittest.main()
