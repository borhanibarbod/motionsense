"""Exercise the actual HTTP application in Chromium. No mock predictions."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request

from playwright.sync_api import sync_playwright, expect

expect.set_options(timeout=20000)

ROOT = Path(__file__).resolve().parents[1]


def verify(output, chromium, screenshots=True):
    output.mkdir(parents=True, exist_ok=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    with (output / "server.log").open("w", encoding="utf-8") as log:
        server = subprocess.Popen([sys.executable, "-m", "uvicorn", "motionsense.api:app",
                                   "--host", "127.0.0.1", "--port", str(port)], cwd=ROOT,
                                  stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(80):
                try:
                    urllib.request.urlopen(url + "/health", timeout=1).close()
                    break
                except OSError:
                    time.sleep(.25)
            else:
                raise RuntimeError("Server startup failed")
            with sync_playwright() as p:
                browser = p.chromium.launch(executable_path=chromium, headless=True,
                    args=["--no-sandbox", "--disable-dev-shm-usage", "--use-gl=angle",
                          "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
                page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.goto(url,wait_until="domcontentloaded")
                expect(page.get_by_role("heading", name="Activity lab")).to_be_visible()
                page.get_by_role("button", name="Run inference").click()
                expect(page.locator("#pred-title")).to_have_text("Walking")
                assert page.locator("#avatar canvas").count() == 1
                # Pause on an illustrative walking frame, preserving actual sensor time.
                page.locator("#timeline").fill("46")
                expect(page.locator("#time")).to_have_text("0.92 s")
                if screenshots:page.screenshot(path=str(output / "activity-dark.png"), full_page=True, animations="disabled", timeout=90000)
                page.get_by_role("button", name="Switch to light theme").click()
                if screenshots:page.screenshot(path=str(output / "activity-light.png"), full_page=True, animations="disabled", timeout=90000)
                # Tooltips support hover, focus and Escape.
                tip = page.get_by_role("button", name="About Median benchmark")
                tip.hover()
                expect(page.get_by_role("tooltip")).to_contain_text("600 measured CPU predictions")
                page.keyboard.press("Escape")
                expect(page.get_by_role("tooltip")).not_to_be_visible()
                tip.focus()
                expect(page.get_by_role("tooltip")).to_be_visible()
                page.keyboard.press("Escape")
                # Control state, model/runtime change, asynchronous failure and retry.
                page.select_option("#lab-model", "rbf_pca95")
                page.locator("#engine-sklearn").click()
                expect(page.locator("#pred-title")).to_have_text("—")
                page.route("**/predict", lambda route: route.abort())
                page.get_by_role("button", name="Run inference").click()
                expect(page.locator("#pred-title")).to_have_text("Inference failed")
                page.unroute("**/predict")
                page.get_by_role("button", name="Run inference").click()
                expect(page.locator("#pred-title")).to_have_text("Walking")
                page.select_option("#sample-select", "6")
                expect(page.locator("#pred-title")).to_have_text("—")
                page.get_by_role("button", name="Run inference").click()
                expect(page.locator("#pred-title")).not_to_have_text("Processing…")
                expect(page.locator("#pred-title")).not_to_have_text("—")
                assert page.locator("#pred-title").inner_text() != "Inference failed"
                page.get_by_role("button", name="Play recorded window").click()
                expect(page.locator("#time")).to_have_text("2.54 s", timeout=15000)
                expect(page.get_by_role("button", name="Play recorded window")).to_be_visible()
                page.get_by_role("button", name="Reset playback").click()
                expect(page.locator("#time")).to_have_text("0.00 s")
                # Verify all six routes, controls, and actual contents.
                audit = {}
                for route, heading in [("signals","Signal explorer"),("models","Model comparison"),
                                       ("evaluation","Evaluation"),("features","Feature analysis"),
                                       ("experiments","Experiments")]:
                    page.locator(f'[data-page="{route}"]').click()
                    expect(page.get_by_role("heading", name=heading, exact=True)).to_be_visible()
                    if route == "signals":
                        page.locator('[data-activity="WALKING_UPSTAIRS"]').click()
                        expect(page.locator("#sample-select")).to_have_value("2")
                        assert page.locator("canvas").count() == 3
                        axis=page.get_by_role("button",name="Show X axis").first
                        axis.click()
                        expect(axis).to_have_attribute("aria-pressed","false")
                        axis.click()
                        expect(axis).to_have_attribute("aria-pressed","true")
                        page.locator("#acc").click()
                        assert int(page.locator("#timeline").input_value())>0
                    if route == "evaluation":
                        page.locator("#matrix-norm").click()
                        expect(page.locator("#matrix-norm")).to_have_attribute("aria-pressed","true")
                        page.select_option("#eval-model","rbf_pca95")
                        assert "94.10%" in page.locator("#content").inner_text()
                    if route == "features":
                        page.select_option("#feature-model","rbf_pca95")
                        expect(page.locator("#pca")).to_be_visible()
                    if route == "experiments":
                        page.select_option("#phase","0")
                        expect(page.locator("#phase")).to_have_value("0")
                    page.evaluate("document.activeElement.blur(); window.scrollTo(0,0)")
                    if screenshots:page.screenshot(path=str(output / f"{route}.png"), full_page=True, animations="disabled", timeout=90000)
                    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+1"), route
                    axe = ROOT / "frontend/node_modules/axe-core/axe.min.js"
                    if axe.is_file():
                        page.add_script_tag(path=str(axe))
                        result = page.evaluate("async()=>await axe.run(document,{runOnly:{type:'tag',values:['wcag2a','wcag2aa','wcag21a','wcag21aa']}})")
                        audit[route] = [{"id":v["id"],"impact":v["impact"],"nodes":[n["target"] for n in v["nodes"]]} for v in result["violations"]]
                (output/"accessibility.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
                # Browser history and local API reference.
                page.go_back()
                expect(page.get_by_role("heading", name="Feature analysis", exact=True)).to_be_visible()
                page.goto(url+"/docs",wait_until="domcontentloaded")
                expect(page.get_by_role("heading", name="MotionSense HAR", exact=False)).to_be_visible(timeout=15000)
                page.goto(url,wait_until="domcontentloaded")
                expect(page.get_by_role("heading", name="Activity lab")).to_be_visible()
                page.keyboard.press("Tab")
                expect(page.get_by_role("link",name="Skip to workspace")).to_be_focused()
                page.keyboard.press("Enter")
                expect(page.locator("#workspace")).to_be_focused()
                if axe.is_file():
                    page.add_script_tag(path=str(axe))
                    result=page.evaluate("async()=>await axe.run(document,{runOnly:{type:'tag',values:['wcag2a','wcag2aa','wcag21a','wcag21aa']}})")
                    audit["lab"]=[{"id":v["id"],"impact":v["impact"],"nodes":[n["target"] for n in v["nodes"]]} for v in result["violations"]]
                (output/"accessibility.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
                # Context loss must not disable inference or the playback controls.
                page.locator("#avatar canvas").click()
                expect(page.locator("#engine-onnx")).to_have_attribute("aria-pressed","true")
                page.get_by_role("button",name="Run inference").click()
                expect(page.locator("#pred-title")).to_have_text("Walking")
                page.locator("#avatar canvas").evaluate("""canvas => {
                    const gl = canvas.getContext('webgl2');
                    const ext = gl?.getExtension('WEBGL_lose_context');
                    if (ext) ext.loseContext();
                    else canvas.dispatchEvent(new Event('webglcontextlost', {cancelable:true}));
                }""")
                expect(page.locator("#avatar")).to_have_attribute("data-renderer","2d")
                expect(page.locator("#avatar canvas")).to_have_count(1)
                page.locator("#timeline").fill("30")
                expect(page.locator("#time")).to_have_text("0.60 s")
                page.select_option("#lab-model","rbf_pca95")
                expect(page.locator("#avatar")).to_have_attribute("data-renderer","2d")
                page.get_by_role("button",name="Run inference").click()
                expect(page.locator("#pred-title")).to_have_text("Walking")
                assert not errors, errors
                assert not any(audit.values()), audit
                browser.close()
                # Mobile reduced-motion, keyboard, loading error recovery.
                browser = p.chromium.launch(executable_path=chromium,headless=True,args=["--no-sandbox","--disable-dev-shm-usage","--disable-webgl"])
                mobile = browser.new_page(viewport={"width":390,"height":844}, device_scale_factor=1,
                                          is_mobile=True, has_touch=True, reduced_motion="reduce")
                mobile.on("pageerror",lambda error: errors.append(str(error)))
                mobile.route("**/health",lambda route:route.abort())
                mobile.goto(url,wait_until="domcontentloaded")
                expect(mobile.get_by_text("Unable to load the workbench")).to_be_visible()
                mobile.unroute("**/health")
                mobile.get_by_role("button",name="Retry connection").click()
                expect(mobile.get_by_role("heading",name="Activity lab")).to_be_visible()
                mobile.get_by_role("button",name="Run inference").click()
                expect(mobile.locator("#pred-title")).to_have_text("Walking")
                expect(mobile.locator("#avatar")).to_have_attribute("data-renderer","2d")
                if screenshots:mobile.screenshot(path=str(output/"mobile.png"),full_page=True,animations="disabled",timeout=90000)
                assert mobile.evaluate("document.documentElement.scrollWidth <= innerWidth+1"), "mobile lab"
                for route in ("signals","models","evaluation","features","experiments"):
                    mobile.locator(f'[data-page="{route}"]').click()
                    expect(mobile.locator("#page-title")).to_be_visible()
                    assert mobile.evaluate("document.documentElement.scrollWidth <= innerWidth+1"), f"mobile {route}"
                assert not errors, errors
                browser.close()
                print("Browser acceptance passed: desktop/light/dark, 6 routes, mobile reduced motion, API docs, prediction, retry, playback, keyboard, and axe (when installed).")
        finally:
            server.terminate()
            server.wait(timeout=15)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=ROOT/"browser-results")
    parser.add_argument("--chromium",default=os.getenv("CHROMIUM_PATH"))
    parser.add_argument("--no-screenshots",action="store_true",help="Run acceptance checks without capturing screenshots")
    args=parser.parse_args()
    verify(args.output.resolve(),args.chromium,not args.no_screenshots)
