import base64
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from app.inference_service import InferenceService


SERVICE = InferenceService()


class DeepfakeRequestHandler(BaseHTTPRequestHandler):
    server_version = "DeepfakeDetectionAPI/1.0"

    def do_OPTIONS(self):
        self.send_response(204)
        self._send_cors_headers()
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            self._send_json(200, {"status": "ok"})
            return

        self._send_json(404, {"error": "Endpoint not found."})

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path != "/predict":
            self._send_json(404, {"error": "Endpoint not found."})
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            if content_length <= 0:
                raise ValueError("Empty request body.")

            body = self.rfile.read(content_length)
            payload = json.loads(body.decode("utf-8"))

            media_type = payload.get("mediaType")
            filename = payload.get("filename", "upload.bin")
            content_b64 = payload.get("contentBase64")
            num_frames = int(payload.get("numFrames", 12))

            if media_type not in {"image", "video"}:
                raise ValueError("mediaType must be 'image' or 'video'.")
            if not content_b64:
                raise ValueError("contentBase64 is required.")

            file_bytes = base64.b64decode(content_b64)

            if media_type == "image":
                result = SERVICE.analyze_image_bytes(file_bytes)
            else:
                result = SERVICE.analyze_video_bytes(file_bytes, filename, num_frames=num_frames)

            self._send_json(200, result)
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
        except Exception as exc:
            self._send_json(500, {"error": f"Inference failed: {exc}"})

    def log_message(self, format, *args):
        return

    def _send_cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _send_json(self, status_code, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def run():
    host = "127.0.0.1"
    port = 8000
    server = ThreadingHTTPServer((host, port), DeepfakeRequestHandler)
    print(f"Deepfake API listening on http://{host}:{port}")
    server.serve_forever()


if __name__ == "__main__":
    run()
