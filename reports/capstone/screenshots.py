"""Screenshots of the running Streamlit app for the capstone report.

Drives a headless Chrome over the DevTools protocol (Tornado's websocket client, already
installed with Streamlit), so each shot is taken after the page has finished drawing.

    make app          # or any running instance; default http://localhost:8501
    (each shot opens with ?demo=1, the sample book, so no real holdings appear)
    uv run python reports/capstone/screenshots.py [base_url]
"""

import asyncio
import base64
import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from tornado.websocket import websocket_connect

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
OUT = Path(__file__).parent / "screens"
PORT = 9333
# (file name, page key, seconds to wait, full-page height or None for one screen)
SHOTS = [
    ("home", "home", 14, 1500),
    ("stocks", "stocks", 16, 1500),
    ("news", "news", 16, 1100),
    ("event", "event", 14, 1500),
    ("shocks", "shocks", 10, 1100),
    ("map", "map", 12, 1000),
    ("score", "score", 10, 1500),
    ("method", "method", 10, 1300),
]


class Tab:
    def __init__(self, ws):
        self.ws, self.n = ws, 0

    async def call(self, method, **params):
        self.n += 1
        await self.ws.write_message(json.dumps({"id": self.n, "method": method, "params": params}))
        while True:
            msg = json.loads(await self.ws.read_message())
            if msg.get("id") == self.n:
                return msg.get("result", {})


async def shoot(base: str) -> None:
    OUT.mkdir(exist_ok=True)
    tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json"))
    page = next(t for t in tabs if t["type"] == "page")
    tab = Tab(await websocket_connect(page["webSocketDebuggerUrl"], max_message_size=2**28))
    await tab.call("Page.enable")
    for name, key, wait, height in SHOTS:
        await tab.call(
            "Emulation.setDeviceMetricsOverride",
            width=1440,
            height=height or 900,
            deviceScaleFactor=1.5,
            mobile=False,
        )
        await tab.call("Page.navigate", url=f"{base}/?demo=1&page={key}")
        await asyncio.sleep(wait)
        shot = await tab.call("Page.captureScreenshot", format="png")
        (OUT / f"{name}.png").write_bytes(base64.b64decode(shot["data"]))
        print("saved", name)


def main() -> None:
    base = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8501").rstrip("/")
    prof = tempfile.mkdtemp(prefix="ripple-shots-")
    chrome = subprocess.Popen(
        [
            CHROME,
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            f"--remote-debugging-port={PORT}",
            f"--user-data-dir={prof}",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        time.sleep(10)  # Chrome can be slow to open its port
        asyncio.run(shoot(base))
    finally:
        chrome.terminate()


if __name__ == "__main__":
    main()
