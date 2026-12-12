#!/usr/bin/env python3
"""Local, fixed-command dashboard for reproducible XPv4 experiments."""
import json
import os
from pathlib import Path
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

ROOT = Path(__file__).resolve().parent.parent
HTML = Path(__file__).with_name('index.html').read_bytes()
lock = threading.Lock()
JOBS = {
    'oracle': {
        'title': 'Oracle top-k',
        'build': ['gcc', '-O2', '-march=native', '-fopenmp', 'code/test_vecdb_oracle.c', '-o', '/tmp/xeno-dashboard-oracle', '-lm'],
        'run': ['stdbuf', '-oL', '/tmp/xeno-dashboard-oracle'],
    },
    'attention': {
        'title': 'Attention INT8 / INT4',
        'build': ['gcc', '-O3', '-march=native', '-fopenmp', '-fPIC', '-shared', 'code/libxpv4.c', '-o', '/tmp/xeno-dashboard-lib.so', '-lm'],
        'run': ['python3', '-u', 'code/experiment_attention.py', '/tmp/xeno-dashboard-lib.so'],
    },
    'vector': {
        'title': 'Recherche vectorielle 1M',
        'build': ['gcc', '-O3', '-march=native', '-fopenmp', 'code/xp_uc2_vecdb_portable.c', '-o', '/tmp/xeno-dashboard-vector', '-lm'],
        'run': ['stdbuf', '-oL', '/tmp/xeno-dashboard-vector'],
    },
}

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == '/':
            self.send_response(200); self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(HTML))); self.end_headers(); self.wfile.write(HTML)
            return
        if parsed.path != '/api/run':
            self.send_error(404); return
        job = JOBS.get(parse_qs(parsed.query).get('test', [''])[0])
        if not job:
            self.send_error(400); return
        if not lock.acquire(blocking=False):
            self.send_error(409, 'Un test est déjà en cours'); return
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
        self.send_header('Cache-Control', 'no-cache, no-transform')
        self.send_header('X-Accel-Buffering', 'no')
        self.end_headers()
        def send(event, data):
            self.wfile.write(('event: ' + event + '\ndata: ' + json.dumps(data, ensure_ascii=False) + '\n\n').encode())
            self.wfile.flush()
        env = dict(os.environ, OMP_NUM_THREADS='2', PYTHONUNBUFFERED='1')
        try:
            for phase in ('build', 'run'):
                send('phase', 'Compilation' if phase == 'build' else 'Exécution')
                proc = subprocess.Popen(job[phase], cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
                try:
                    for line in proc.stdout:
                        send('line', line.rstrip('\n'))
                    code = proc.wait()
                except (BrokenPipeError, ConnectionResetError):
                    proc.terminate(); proc.wait(); raise
                if code:
                    send('done', {'ok': False, 'code': code, 'phase': phase}); return
            send('done', {'ok': True, 'code': 0, 'phase': 'run'})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            try: send('done', {'ok': False, 'error': str(exc)})
            except (BrokenPipeError, ConnectionResetError): pass
        finally:
            lock.release()

if __name__ == '__main__':
    port = int(os.environ.get('PORT', '8000'))
    print(f'XPv4 dashboard listening on 0.0.0.0:{port}', flush=True)
    ThreadingHTTPServer(('0.0.0.0', port), Handler).serve_forever()
