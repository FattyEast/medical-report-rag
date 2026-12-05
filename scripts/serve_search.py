"""Loopback-only search demo; PDFs are restricted to the source manifest."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from urllib.parse import urlparse
from search_reports import ROOT, INDEX, SOURCES, Search
from source_display import enrich, preview
from answer_reports import prepare, generate, public_status, AnswerError
from retrieval_pipeline import retrieve

engine = Search()
metadata = json.loads((INDEX / 'metadata.json').read_text(encoding='utf-8'))
lock = threading.Lock()
answer_lock = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    def allowed_hosts(self):
        return (f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}')

    def send(self, body, mime='application/json; charset=utf-8', status=200):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if self.headers.get('Host') not in self.allowed_hosts():
            return self.send({'error': '仅允许本机访问'}, status=403)
        if path == '/':
            return self.send((ROOT / 'web/index.html').read_bytes(), 'text/html; charset=utf-8')
        if path == '/api/status':
            return self.send({**metadata, 'answer': public_status()})
        if path.startswith('/preview/'):
            try:
                _, _, rid, number = path.split('/')
                return self.send(preview(rid, int(number.removesuffix('.png'))), 'image/png')
            except (ValueError, IndexError):
                return self.send({'error': 'Unknown page'}, status=404)
        if path.startswith('/pdf/'):
            rid = path.removeprefix('/pdf/')
            for source in SOURCES:
                if source['id'] == rid:
                    return self.send((ROOT / source['path']).read_bytes(), 'application/pdf')
        self.send({'error': 'Not found'}, status=404)

    def do_POST(self):
        if self.path not in ('/api/search', '/api/answer', '/api/answer-preview'):
            return self.send({'error': 'Not found'}, status=404)
        if (self.headers.get('Host') not in self.allowed_hosts()
                or self.headers.get('Origin') not in (None, *('http://' + h for h in self.allowed_hosts()))
                or self.headers.get_content_type() != 'application/json'):
            return self.send({'error': '请从本机问答网页操作'}, status=403)
        answering = self.path == '/api/answer'
        acquired = False
        try:
            if answering:
                acquired = answer_lock.acquire(blocking=False)
                if not acquired:
                    return self.send({'error': '已有一个回答正在生成，请等待完成。'}, status=409)
            size = int(self.headers.get('Content-Length', '0'))
            if not 0 < size < 10000:
                raise ValueError('请求长度不正确')
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict) or not isinstance(data.get('query'), str):
                raise ValueError('请输入问题')
            with lock:
                result = retrieve(engine, data['query'], data.get('mode', 'hybrid'), data.get('company', ''))
            if self.path == '/api/answer-preview':
                return self.send(prepare(result))
            if answering:
                answer = generate(prepare(result))
                return self.send({**result, 'answer': answer})
            self.send(result)
        except AnswerError as exc:
            self.send({'error': str(exc)}, status=422)
        except (ValueError, TypeError) as exc:
            self.send({'error': str(exc)}, status=400)
        except Exception:
            self.send({'error': '本次处理失败，未自动重试，请检查本地服务'}, status=500)
        finally:
            if acquired:
                answer_lock.release()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=18630)
    port = parser.parse_args().port
    print(f'Search ready: http://127.0.0.1:{port}', flush=True)
    ThreadingHTTPServer(('127.0.0.1', port), Handler).serve_forever()
