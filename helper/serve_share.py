"""Read-only local-network download page for the secondary-PC kit.

Only Balatro-MX250.zip is exposed. Pairing credentials, reports and incoming
batches in the same folder are never reachable over HTTP.
"""
import argparse
import http.server
import ipaddress
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "output/Balatro-LAN"
KIT = "Balatro-MX250.zip"
PAGE = (
    "<!doctype html><html lang='zh'><meta charset='utf-8'>"
    "<title>小丑牌 副机包</title>"
    "<h1>小丑牌副机包</h1>"
    "<p><a href='/{kit}'>{kit}</a> ({mb:.1f} MB)</p>"
    "<p>下载后解压到 D 盘根目录：打开 D:\\BalatroWorker，双击 Train.cmd。</p>"
    "<p>这个页面只在局域网内可见，只提供这一个文件。</p>"
)


def host_ip(root):
    raw = (root / "Pairing/host.txt").read_text(encoding="ascii").strip()
    ip = ipaddress.IPv4Address(raw)
    if ip in ipaddress.ip_network("10.0.0.0/8") or ip in ipaddress.ip_network("172.16.0.0/12") \
            or ip in ipaddress.ip_network("192.168.0.0/16") or ip.is_loopback:
        return str(ip)
    raise SystemExit("host.txt is not a LAN address: " + raw)


class Handler(http.server.BaseHTTPRequestHandler):
    server_version = "BalatroShare/1"

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urllib.parse.urlsplit(self.path).path
        kit = self.server.kit
        if path in ("/", "/index.html"):
            body = PAGE.format(kit=KIT, mb=kit.stat().st_size / 1e6).encode("utf-8")
            self._send(200, body, "text/html; charset=utf-8")
            return
        if path == "/" + KIT:
            size = kit.stat().st_size
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Length", str(size))
            self.send_header("Content-Disposition", 'attachment; filename="%s"' % KIT)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            sent = 0
            try:
                with kit.open("rb") as fh:
                    while True:
                        chunk = fh.read(1 << 20)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        sent += len(chunk)
            except (ConnectionError, OSError):
                print("Aborted at %.1f MB for %s" % (sent / 1e6, self.client_address[0]), flush=True)
                return
            print("Sent %s (%.1f MB) to %s" % (KIT, sent / 1e6, self.client_address[0]), flush=True)
            return
        self._send(404, b"Not served here\n", "text/plain; charset=utf-8")

    def log_message(self, fmt, *args):
        print("%s %s" % (self.client_address[0], fmt % args), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--bind", default=None)
    ns = ap.parse_args()
    kit = ROOT / KIT
    if not kit.is_file():
        raise SystemExit("Kit zip not found: %s" % kit)
    addr = ns.bind or host_ip(ROOT)
    httpd = http.server.ThreadingHTTPServer((addr, ns.port), Handler)
    httpd.kit = kit
    httpd.daemon_threads = True
    print("Serving %s on http://%s:%d/  (Ctrl+C to stop)" % (KIT, addr, ns.port), flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()