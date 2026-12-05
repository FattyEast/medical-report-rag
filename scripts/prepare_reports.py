"""Download source PDFs and extract page text; this does not build a RAG index."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    sources = json.loads((ROOT / 'sources.json').read_text(encoding='utf-8'))
    for source in sources:
        path = ROOT / source['path']
        if not path.exists():
            if args.verify_only:
                raise FileNotFoundError(path)
            request = Request(source['url'], headers={'User-Agent': 'Mozilla/5.0'})
            with urlopen(request, timeout=60) as response:
                content = response.read()
            if not content.startswith(b'%PDF-'):
                raise ValueError('Not a PDF: ' + source['id'])
            if hashlib.sha256(content).hexdigest() != source['sha256']:
                raise ValueError('Source changed; review before using: ' + source['id'])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        if hashlib.sha256(path.read_bytes()).hexdigest() != source['sha256']:
            raise ValueError('File hash mismatch: ' + source['id'])
        reader = PdfReader(path)
        if len(reader.pages) != source['pdf_page_count']:
            raise ValueError('Page count mismatch: ' + source['id'])
        first_page = reader.pages[0].extract_text() or ''
        if source['report_period'] not in first_page or source['company_keyword'] not in first_page:
            raise ValueError('Report title mismatch: ' + source['id'])
        if not args.verify_only:
            pages = [{'pdf_page': i, 'text': page.extract_text() or ''}
                     for i, page in enumerate(reader.pages, 1)]
            output = ROOT / 'data' / 'extracted' / (source['id'] + '.pages.json')
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(pages, ensure_ascii=False), encoding='utf-8')
        print(source['company'], len(reader.pages), 'pages: verified')


if __name__ == '__main__':
    main()
