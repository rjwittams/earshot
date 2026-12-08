"""Static dev server for app/: no caching, and cross-origin isolation so WASM can use threads.

usage: serve.py [port] [dir] [--lan]
--lan binds all interfaces over HTTPS with a self-signed cert in .certs/ (WebGPU, the
microphone and the Cache API need a secure context, so plain http on a LAN IP won't do).
"""

import functools
import http.server
import os
import ssl
import subprocess
import sys


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "credentialless")
        super().end_headers()


def local_ips():
    out = subprocess.run(["ifconfig"], capture_output=True, text=True).stdout
    return sorted({l.split()[1] for l in out.splitlines() if l.strip().startswith("inet ") and not l.split()[1].startswith("127.")})


def ensure_cert(ips):
    os.makedirs(".certs", exist_ok=True)
    cert, key = ".certs/cert.pem", ".certs/key.pem"
    marker = f".certs/{'_'.join(ips)}"
    san = ",".join([f"IP:{ip}" for ip in ips] + ["DNS:localhost"])
    if not (os.path.exists(cert) and os.path.exists(marker)):
        subprocess.run(
            ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "365",
             "-keyout", key, "-out", cert, "-subj", "/CN=cohere-transcribe-web",
             "-addext", f"subjectAltName={san}"],
            check=True, capture_output=True,
        )
        open(marker, "w").close()
    return cert, key


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    lan = "--lan" in sys.argv
    port = int(args[0]) if args else 8790
    directory = args[1] if len(args) > 1 else "app"
    handler = functools.partial(Handler, directory=directory)
    server = http.server.ThreadingHTTPServer(("0.0.0.0" if lan else "127.0.0.1", port), handler)
    if lan:
        ips = local_ips()
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(*ensure_cert(ips))
        server.socket = ctx.wrap_socket(server.socket, server_side=True)
        for ip in ips:
            print(f"serving https://{ip}:{port}/", flush=True)
    else:
        print(f"serving http://127.0.0.1:{port}/", flush=True)
    server.serve_forever()
