"""Exercise multi-turn chat on a fresh Linux direct-loader instance."""
import http.client
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import tempfile
import time


def check(directory, model):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    key = secrets.token_hex(24)
    (directory / "model.txt").write_text(str(model))
    (directory / "config.txt").write_text(
        f"port={port}\nloopback=1\nkey={key}\nthink=0\ntokens=32\nwarmup=1\nmtp=3\ntune=1\n")
    log = directory / "smoke.log"

    def request(path, text="", authenticated=True):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        headers = {"Authorization": "Bearer " + key} if authenticated else {}
        try:
            conn.request("GET" if path == "/" else "POST", path, text.encode(), headers)
            response = conn.getresponse()
            body = response.read().decode()
            assert response.status == (200 if authenticated else 401), body
            return body.strip()
        finally:
            conn.close()

    proc = subprocess.Popen(["build/ps5/reference/direct", directory])
    try:
        for _ in range(600):
            if log.exists() and "HTTP ready" in log.read_text():
                break
            if proc.poll() is not None:
                raise RuntimeError("Title stopped before opening the listener")
            time.sleep(0.25)
        else:
            raise TimeoutError("Model did not become ready")
        assert "QuarkStar" in request("/")
        request("/chat", "hello", False)
        # Cross the 32-token threshold for the column-wise prefill shader.
        assert request("/chat", "My pet bird is named Pepper. Reply with just its name.") == "Pepper"
        assert request("/chat", "What is my bird called? Reply with just the name.") == "Pepper"
        request("/reset")
        assert request("/chat", "What is 2+3? Reply with one digit.") == "5"
        request("/reset")
        long_prompt = ("Remember this number, 385. " + "Some extra text to process. "*25 +
                       " Return just the number from the first sentence.")
        assert request("/chat", long_prompt) == "385"
        request("/shutdown")
        assert proc.wait(timeout=30) == 0
        data = log.read_text()
        assert key not in data and "Pepper" not in data and data.count("loading 865 tensors") == 1
        assert data.count("generation status=0") == 4
        print("PS5 chat passed with one weight upload and four replies")
    except Exception:
        if log.exists():
            print(log.read_text()[-1200:], file=sys.stderr)
        raise
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        check(Path(work).resolve(), Path(sys.argv[1]).resolve(strict=True))
