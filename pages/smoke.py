"""Smoke test the built site from its actual GitHub Pages subpath."""
from pathlib import Path
from tempfile import TemporaryDirectory
from shutil import copytree
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from playwright.sync_api import sync_playwright

with TemporaryDirectory() as root:
    copytree("public", Path(root) / "edgevision-ai")
    server = ThreadingHTTPServer(("127.0.0.1", 0), lambda *a, **k: SimpleHTTPRequestHandler(*a, directory=root, **k))
    Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page()
            errors, missing = [], []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("response", lambda r: missing.append(r.url) if r.status >= 400 and r.url.startswith(base) and not r.url.endswith("/browser.json") else None)
            page.goto(base + "/edgevision-ai/index.html")
            assert page.locator("#steelImage").count() == 1
            assert page.locator("#boxFile").count() == 1
            assert page.request.get(base + "/edgevision-ai/runtime/compact.onnx").ok
            assert page.request.get(base + "/edgevision-ai/docs/scratch.jpg").ok
            assert page.request.get(base + "/edgevision-ai/runtime/ort-wasm-simd-threaded.wasm").ok
            page.locator("#steelImage").set_input_files("public/docs/scratch.jpg")
            page.locator("#steelResult progress").first.wait_for(timeout=120000)
            assert page.locator("#steelResult progress").count() == 3
            assert not errors and not missing, (errors, missing)
            browser.close()
    finally:
        server.shutdown()
