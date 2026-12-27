"""Offline Chromium smoke test. Run python inspector_smoke.py web/dist [--folder path]."""

import argparse
import json
import os
from collections import Counter
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass


def exercise(page, url, folder):
    errors = []
    external = []
    page.on("pageerror", lambda error: errors.append(str(error)))

    def local_only(route):
        target = route.request.url
        if urlparse(target).scheme in ("http", "https") and not target.startswith(url):
            external.append(urlparse(target).hostname)
            return route.abort()
        return route.continue_()

    page.route("**/*", local_only)
    page.goto(url)
    page.context.grant_permissions(["clipboard-read", "clipboard-write"], origin=url)
    page.locator("#offset").fill("1099")
    page.locator("#seconds").click()
    page.locator("#share").click()
    shared = page.evaluate("navigator.clipboard.readText()")
    assert shared == url + "#wash-pan/48/cam_high?frame=1099&unit=s"
    page.reload()
    assert page.locator("#offset").input_value() == "1099"
    assert page.locator("#seconds").get_attribute("aria-pressed") == "true"
    page.locator("#frames").click()
    page.locator("#offset").fill("0")
    page.locator("#steps button").nth(1).click()
    page.locator("#copy-command").click()
    comparison = page.evaluate("navigator.clipboard.readText()")
    assert "--compare-v2" in comparison and "--overlay proposed" in comparison
    page.locator("#next").click()
    assert "#berkeley-ur5/40/" in page.url
    page.go_back()
    page.wait_for_function("document.title.includes('Wash pan')")
    cases = page.evaluate("""() => Array.from({length: 63}, (_, i) => {
        const $ = id => document.getElementById(id);
        const row = [location.hash, $('ordinal').textContent,
            $('evidence').classList[2], $('command').textContent];
        $('next').click();
        return row;
    })""")
    assert len({h for h, *_ in cases}) == 63
    assert Counter(c[2] for c in cases) == {"confirmed": 63}
    assert all(c[1] == f"{i + 1} / 63" and "--revision" in c[3] for i, c in enumerate(cases))
    page.locator("#next").click()
    assert "#berkeley-ur5/40/" in page.url
    for step in (1, 2):
        page.locator("#steps button").nth(step).click()
        command = page.locator("#command").text_content()
        assert "--max-mib 1024" in command and "proposed" in command
        assert "response bytes" in page.locator("#command-note").inner_text()
    assert "same length" in page.locator("#evidence").inner_text()
    for width in (320, 390, 768, 1024, 1320):
        page.set_viewport_size({"width": width, "height": 850})
        for slug in ("wash-pan", "berkeley-ur5", "unitree-h1", "chair"):
            page.locator("#dataset-mobile").evaluate(
                "(el, id) => { el.value=id; el.dispatchEvent(new Event('change')); }",
                slug,
            )
            assert page.evaluate("document.body.scrollWidth <= window.innerWidth")
    if folder:
        page.locator("#rs-files").set_input_files(folder)
        page.locator("#rs-save").wait_for()
        with page.expect_download() as info:
            page.locator("#rs-save").click()
        report = json.loads(info.value.path().read_text())
        assert report["schema"] == "robosnip-audit/1"
        assert page.evaluate("r => RoboSnip.showAudit(r)", report)

    camera = "observation.images.front"
    f0 = f"videos/{camera}/chunk-000/file-000.mp4"
    f1 = f"videos/{camera}/chunk-000/file-001.mp4"
    report = {
        "schema": "robosnip-audit/1",
        "source": {"dataset": "local", "revision": None},
        "fps": 20,
        "cameras": [camera],
        "total_episodes": 3,
        "excluded_episodes": [1],
        "within_header_bounds": [0, 2],
        "files": [
            {"path": f0, "frames": 20, "first_assigned": 0},
            {"path": f1, "frames": 40, "first_assigned": 20},
        ],
        "findings": [
            {
                "episode": 1,
                "camera": camera,
                "path": f0,
                "reasons": ["past_end"],
                "first": 20,
                "end": 40,
                "video_frames": 20,
                "candidate": {"path": f1, "unassigned_prefix": 20},
                "comparison": {"compared": 20, "equal_rgb": 19, "identical": False},
            }
        ],
    }
    page.locator("#audit-file").set_input_files(
        {
            "name": "private.json",
            "mimeType": "application/json",
            "buffer": json.dumps(report).encode(),
        }
    )
    page.wait_for_function("document.querySelector('#evidence').textContent.includes('Incomplete')")
    assert page.url == url + "#local"
    assert page.locator("#share").is_hidden()
    report.update(findings=[], excluded_episodes=[], within_header_bounds=[0, 1, 2])
    assert page.evaluate("r => RoboSnip.showAudit(r)", report)
    assert page.locator("#clean").is_visible()
    assert not errors, errors
    assert not external, external
    print("All 63 public findings, clipboard, hash, responsive layouts and session checks passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path)
    parser.add_argument("--folder", type=Path)
    args = parser.parse_args()
    handler = partial(QuietHandler, directory=str(args.site.resolve()))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/"
            with sync_playwright() as playwright:
                binary = os.environ.get("CHROMIUM_BIN")
                browser = playwright.chromium.launch(executable_path=binary)
                exercise(browser.new_page(), url, args.folder)
                browser.close()
        finally:
            server.shutdown()


if __name__ == "__main__":
    main()
