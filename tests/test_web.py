"""Exercise the actual browser UI with a mock API, never robot hardware."""

import functools
import http.server
import json
import shutil
import subprocess
import threading
from pathlib import Path

import pytest

from test_runtime import ready_runtime


ROOT = Path(__file__).resolve().parents[1]
CHROME = shutil.which("google-chrome") or shutil.which("chromium")
BROWSER_TIMEOUT_S = 30
VIRTUAL_TIME_MS = 18000  # Includes a delayed gain-write reply during a batch.


@pytest.mark.skipif(not CHROME, reason="Chrome/Chromium is required for browser interaction checks")
@pytest.mark.parametrize("viewport", ["390,844", "1440,1000"])
def test_browser_controls_and_responsive_layout(tmp_path, viewport):
    runtime, _ = ready_runtime((0, -1, 0))
    status = runtime.status()
    status.update(healthy=True, walk_ready=False, walk_blockers=["enter_neutral"],
                  positions=[0.0] * len(status["ids"]), mcu_targets=[0.0] * len(status["ids"]))
    bootstrap = "window.mockState = " + json.dumps(status) + ";\n" + (ROOT / "tests/web/mock.js").read_text(encoding="utf-8")
    html = (ROOT / "assets/index.html").read_text(encoding="utf-8")
    html = html.replace('<script src="app.js" defer></script>',
                        '<script src="mock.js"></script><script src="app.js" defer></script>'
                        '<script src="checks.js" defer></script>')
    for name in ("app.js", "style.css"):
        shutil.copy(ROOT / "assets" / name, tmp_path / name)
    (tmp_path / "mock.js").write_text(bootstrap, encoding="utf-8")
    (tmp_path / "checks.js").write_text((ROOT / "tests/web/checks.js").read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "index.html").write_text(html, encoding="utf-8")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(tmp_path))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        result = subprocess.run(
            [CHROME, "--headless", "--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage",
             "--no-proxy-server", "--no-first-run", "--disable-background-networking",
             f"--user-data-dir={tmp_path / 'chrome'}", f"--window-size={viewport}",
             f"--screenshot={tmp_path / 'workbench.png'}",
             f"--virtual-time-budget={VIRTUAL_TIME_MS}", "--dump-dom",
             f"http://127.0.0.1:{server.server_port}/"],
            capture_output=True, text=True, encoding="utf-8", timeout=BROWSER_TIMEOUT_S,
        )
        assert result.returncode == 0, result.stderr
        assert 'data-test-result="passed"' in result.stdout, result.stdout + result.stderr
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=BROWSER_TIMEOUT_S)
