"""Capa web local. No modifica el detector, configuración ni pesos originales."""
import argparse
import json
import threading
import webbrowser
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit
from email.parser import BytesParser
from email.policy import default

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / 'model/model_config.json').read_text(encoding='utf-8'))
SAMPLES = {
    'defecto_remache_mal_prensado.jpg': 'Remache mal prensado',
    'ok_machete_sin_defecto.jpg': 'Machete sin defecto',
    'falla_abertura_mango_plastico.jpg': 'Abertura de mango plástico',
}
EXPECTED = json.loads((ROOT / 'samples/resultados_esperados.json').read_text(encoding='utf-8'))
LIMIT = 25 * 1024 * 1024
lock = threading.Lock()
detector = None
state = {'status': 'pending', 'message': 'Modelo pendiente de inicialización'}


def predict(data):
    global detector
    with lock:
        if detector is None:
            state.update(status='loading', message='Cargando modelo original')
            try:
                from inferencia import Detector
                detector = Detector(str(ROOT / 'model/best.pt'), str(ROOT / 'model/model_config.json'))
            except Exception as exc:
                state.update(status='error', message=f'No se pudo iniciar el modelo: {exc}')
                raise
            state.update(status='ready', message='Modelo original cargado')
        return detector.predecir(data)


class Handler(BaseHTTPRequestHandler):
    def send_data(self, body, content_type, status=200):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(body)

    def json(self, value, status=200):
        self.send_data(json.dumps(value, ensure_ascii=False, allow_nan=False).encode('utf-8'), 'application/json; charset=utf-8', status)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == '/health':
            return self.json({'status': 'ok', 'model': dict(state)})
        if path == '/info':
            return self.json({'station': 'PC10', 'config': CONFIG, 'samples': [{'name': k, 'title': v} for k,v in SAMPLES.items()]})
        if path == '/api/evidence':
            return self.json(EXPECTED)
        if path in ('/', '/index.html', '/dashboard.css', '/dashboard.js'):
            name = 'index.html' if path == '/' else path[1:]
            types = {'index.html':'text/html; charset=utf-8','dashboard.css':'text/css; charset=utf-8','dashboard.js':'text/javascript; charset=utf-8'}
            return self.send_data((ROOT / 'dashboard' / name).read_bytes(), types[name])
        if path.startswith('/samples/') and path[9:] in SAMPLES:
            return self.send_data((ROOT / 'samples' / path[9:]).read_bytes(), 'image/jpeg')
        return self.json({'error': 'Recurso no encontrado'}, 404)

    def do_POST(self):
        path = urlsplit(self.path).path
        if path != '/predict':
            return self.json({'error': 'Recurso no encontrado'}, 404)
        try:
            length = int(self.headers.get('Content-Length', '0'))
        except ValueError:
            return self.json({'error': 'Longitud inválida'}, 400)
        if not 0 < length <= LIMIT:
            return self.json({'error': 'Archivo vacío o mayor a 25 MB'}, 413)
        raw = self.rfile.read(length)
        content_type = self.headers.get('Content-Type', '')
        if content_type.startswith('multipart/form-data'):
            message = BytesParser(policy=default).parsebytes(('Content-Type: '+content_type+'\r\nMIME-Version: 1.0\r\n\r\n').encode() + raw)
            raw = next((part.get_payload(decode=True) for part in message.iter_parts() if part.get_param('name', header='content-disposition') == 'file'), None)
            if not raw:
                return self.json({'error': 'Falta el campo file'}, 400)
        try:
            from PIL import Image
            import io
            with Image.open(io.BytesIO(raw)) as img:
                if img.format not in ('JPEG','PNG','WEBP'):
                    return self.json({'error':'Formato de imagen no admitido'},400)
                img.verify()
        except Exception:
            return self.json({'error': 'No se pudo leer la imagen JPEG, PNG o WebP'}, 400)
        try:
            return self.json(predict(raw))
        except Exception as exc:
            return self.json({'error': f'No se completó la inferencia: {exc}'}, 503)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='IMACASA Vision - dashboard local')
    p.add_argument('--port', type=int, default=8080)
    p.add_argument('--no-browser', action='store_true')
    args = p.parse_args()
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    url = f'http://127.0.0.1:{args.port}/'
    print(f'IMACASA Vision | {url}\nCtrl+C para cerrar.', flush=True)
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
