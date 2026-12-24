"""
Captures crisp 1440x900 (plus interactive full-page) screenshots of every ChurnGuard AI
section running live against the real IBM Telco Customer Churn dataset using headless Chrome CDP.
"""
import asyncio
import base64
import json
import subprocess
import time
import urllib.request
from pathlib import Path
import websockets

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
OUT_DIR = Path(__file__).resolve().parents[1] / "docs" / "screenshots"
BASE_URL = "http://127.0.0.1:5173"
DEBUG_PORT = 9333


async def cdp_call(ws, msg_id, method, params=None):
    payload = {"id": msg_id, "method": method, "params": params or {}}
    await ws.send(json.dumps(payload))
    while True:
        raw = await ws.recv()
        data = json.loads(raw)
        if data.get("id") == msg_id:
            return data


async def capture_all(top_customer_id: int):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [
            CHROME,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--hide-scrollbars",
            f"--remote-debugging-port={DEBUG_PORT}",
            "--window-size=1440,920",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        # Wait for DevTools target
        tabs = None
        for _ in range(30):
            try:
                tabs = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{DEBUG_PORT}/json/list", timeout=2).read())
                if tabs:
                    break
            except Exception:
                time.sleep(0.3)
        if not tabs:
            raise RuntimeError("Chrome DevTools port did not come up.")

        page_tab = next(t for t in tabs if t.get("type") == "page")
        ws_url = page_tab["webSocketDebuggerUrl"]

        async with websockets.connect(ws_url, max_size=50 * 1024 * 1024) as ws:
            mid = 1
            await cdp_call(ws, mid, "Emulation.setDeviceMetricsOverride", {
                "width": 1440, "height": 920, "deviceScaleFactor": 1, "mobile": False
            }); mid += 1
            await cdp_call(ws, mid, "Page.enable"); mid += 1
            await cdp_call(ws, mid, "Runtime.enable"); mid += 1

            # Set dark theme preference cleanly before first load
            await cdp_call(ws, mid, "Page.navigate", {"url": BASE_URL}); mid += 1
            await asyncio.sleep(2.5)
            await cdp_call(ws, mid, "Runtime.evaluate", {"expression": "localStorage.setItem('cg-theme','dark'); localStorage.removeItem('cg-profile-id');"}); mid += 1

            async def snap(filename: str, path: str, wait_sec: float = 2.8, js_action: str | None = None, full_page: bool = False):
                nonlocal mid
                url = f"{BASE_URL}{path}"
                await cdp_call(ws, mid, "Page.navigate", {"url": url}); mid += 1
                await asyncio.sleep(wait_sec)
                if js_action:
                    await cdp_call(ws, mid, "Runtime.evaluate", {"expression": js_action, "awaitPromise": True}); mid += 1
                    await asyncio.sleep(2.2)
                # Scroll back to top so sticky header aligns cleanly
                await cdp_call(ws, mid, "Runtime.evaluate", {"expression": "window.scrollTo(0, 0);"}); mid += 1
                await asyncio.sleep(0.4)

                clip = None
                if full_page:
                    metrics = await cdp_call(ws, mid, "Page.getLayoutMetrics"); mid += 1
                    cs = metrics["result"]["contentSize"]
                    w = 1440
                    h = min(int(cs["height"]), 2600)
                    clip = {"x": 0, "y": 0, "width": w, "height": h, "scale": 1}

                params = {"format": "png", "captureBeyondViewport": full_page}
                if clip:
                    params["clip"] = clip
                res = await cdp_call(ws, mid, "Page.captureScreenshot", params); mid += 1
                img_bytes = base64.b64decode(res["result"]["data"])
                out_file = OUT_DIR / filename
                out_file.write_bytes(img_bytes)
                print(f"SAVED {filename} ({len(img_bytes):,} bytes)")

            # 1. Overview Dashboard (full page captures all KPIs + all charts!)
            await snap("01_overview_dashboard.png", "/", wait_sec=3.5, full_page=True)

            # 2. Customer Explorer
            await snap("02_customer_explorer.png", "/customers", wait_sec=3.0, full_page=False)

            # 3. Customer Profile + SHAP + Retention Plan (click Generate Retention Plan!)
            click_plan = """
            (function(){
              const btns = Array.from(document.querySelectorAll('button'));
              const b = btns.find(x => x.textContent && x.textContent.includes('Generate Retention Plan'));
              if (b) b.click();
            })()
            """
            await snap("03_customer_profile_shap.png", f"/customers/{top_customer_id}", wait_sec=3.2, js_action=click_plan, full_page=True)

            # 4. Churn Prediction (trigger live prediction!)
            click_predict = """
            (function(){
              const btns = Array.from(document.querySelectorAll('button'));
              const b = btns.find(x => x.textContent && x.textContent.includes('Predict Churn Probability'));
              if (b) b.click();
            })()
            """
            await snap("04_churn_prediction.png", "/predict", wait_sec=2.8, js_action=click_predict, full_page=False)

            # 5. AI Retention Advisor
            await snap("05_ai_retention_advisor.png", "/advisor", wait_sec=3.5, full_page=False)

            # 6. Customer Segmentation
            await snap("06_customer_segmentation.png", "/segments", wait_sec=3.0, full_page=True)

            # 7. Analytics & Safe AI Assistant Chatbot (ask 2 real questions!)
            ask_chat = """
            (function(){
              const chips = Array.from(document.querySelectorAll('button'));
              const q1 = chips.find(x => x.textContent && x.textContent.includes('How many customers are at high or critical risk'));
              if (q1) q1.click();
              setTimeout(() => {
                const chips2 = Array.from(document.querySelectorAll('button'));
                const q2 = chips2.find(x => x.textContent && x.textContent.includes('What are the most important churn factors'));
                if (q2) q2.click();
              }, 900);
            })()
            """
            await snap("07_analytics_and_chat.png", "/analytics", wait_sec=2.8, js_action=ask_chat, full_page=False)

            # 8. What-If Simulator (click Run Scenario Prediction!)
            run_sim = """
            (function(){
              const selects = Array.from(document.querySelectorAll('select'));
              const contractSel = selects.find(s => Array.from(s.options).some(o => o.value === 'Two year'));
              if (contractSel) {
                const setter = Object.getOwnPropertyDescriptor(window.HTMLSelectElement.prototype, 'value').set;
                setter.call(contractSel, 'Two year');
                contractSel.dispatchEvent(new Event('change', { bubbles: true }));
              }
              setTimeout(() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const b = btns.find(x => x.textContent && x.textContent.includes('Run Scenario Prediction'));
                if (b) b.click();
              }, 300);
            })()
            """
            await snap("08_what_if_simulator.png", "/simulator", wait_sec=3.2, js_action=run_sim, full_page=False)

            # 9. Model Performance & AutoML Metrics
            await snap("09_model_performance.png", "/models", wait_sec=3.0, full_page=True)

            # 10. Universal Dataset Management & AutoML Wizard
            await snap("10_datasets_automl.png", "/datasets", wait_sec=2.8, full_page=True)

            # 11. Multi-Industry Profile Switcher Modal
            open_modal = """
            (function(){
              const btns = Array.from(document.querySelectorAll('button'));
              const b = btns.find(x => x.textContent && x.textContent.includes('New Profile'));
              if (b) b.click();
            })()
            """
            await snap("11_multi_industry_profile_modal.png", "/", wait_sec=2.5, js_action=open_modal, full_page=False)

            # 12. Light Mode Executive Overview
            await cdp_call(ws, mid, "Runtime.evaluate", {"expression": "localStorage.setItem('cg-theme','light');"}); mid += 1
            await snap("12_overview_light_theme.png", "/", wait_sec=3.0, full_page=False)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    import sys
    cid = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    asyncio.run(capture_all(cid))
