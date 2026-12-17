"""Headless check of the demo Space page against a mocked Sunbol server.

Serves space/static over HTTP, answers /health and /v1/* with Playwright
routes, and drives the page as a visitor would. Skipped when Playwright or
its Chromium is missing. Set SUNBOL_SCREENSHOTS=/some/dir to keep the
screenshots (1280 and 400 px, light and dark).
"""
from __future__ import annotations

import functools
import json
import os
import struct
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "space" / "static"
ADVICE_START = "Try again closer to the microphone"
CONFIG = json.loads((ROOT / "space" / "space-config.json").read_text())
# A wider config, served instead of space-config.json, to test features the English demo hides.
MULTI = {"languages": ["en", "hi", "ur", "kn"], "voices": ["light", "studio"]}


def _wav(seconds: float = 0.5, rate: int = 16000) -> bytes:
    n = int(seconds * rate)
    hdr = b"RIFF" + struct.pack("<I", 36 + 2 * n) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, 2 * rate, 2, 16)
    return hdr + b"data" + struct.pack("<I", 2 * n) + b"\x00\x00" * n


class _Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


@pytest.fixture(scope="module")
def site():
    if not (STATIC / "vendor" / "sunbol" / "index.js").exists():
        pytest.skip("space/static/vendor/sunbol is missing: run tools/build_space.sh --js-only")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_Quiet, directory=str(STATIC)))
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/"
    httpd.shutdown()


@pytest.fixture(scope="module")
def browser():
    try:
        pw = sync_api.sync_playwright().start()
    except Exception as e:  # pragma: no cover
        pytest.skip(f"playwright unavailable: {e}")
    try:
        b = pw.chromium.launch(args=["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream"])
    except Exception as e:  # pragma: no cover
        pw.stop()
        pytest.skip(f"chromium unavailable: {e}")
    yield b
    b.close()
    pw.stop()


class MockServer:
    """Answers the page's API calls. Tests set .health and .next_results."""

    def __init__(self):
        self.health = "ok"
        self.next_results: list[tuple[int, dict]] = []
        self.requests: list[dict] = []

    def install(self, page):
        page.route("**/health", self._health)
        page.route("**/v1/**", self._api)

    def _health(self, route):
        if self.health == "down":
            return route.abort()
        status = 200 if self.health == "ok" else 503
        route.fulfill(status=status, content_type="application/json", body=json.dumps({"status": self.health}))

    def _api(self, route):
        req = route.request
        body = req.post_data_buffer or b""
        rec = {"url": req.url, "method": req.method, "body": body}
        self.requests.append(rec)
        if req.url.endswith("/audio/speech"):
            return route.fulfill(
                status=200, content_type="audio/wav", body=_wav(0.2),
                headers={"X-Sunbol-Synthetic": "true", "X-Sunbol-Language": "en", "X-Sunbol-Voice": "af_heart", "X-Sunbol-Warnings": "[]"},
            )
        status, payload = self.next_results.pop(0) if self.next_results else (200, {"text": "", "warnings": []})
        route.fulfill(status=status, content_type="application/json", body=json.dumps(payload))

    def form_field(self, rec, name: str) -> str | None:
        marker = f'name="{name}"\r\n\r\n'.encode()
        i = rec["body"].find(marker)
        if i < 0:
            return None
        j = rec["body"].find(b"\r\n", i + len(marker))
        return rec["body"][i + len(marker) : j].decode()


def _open(browser, site, *, width=1280, scheme="light", health="ok", config=None):
    ctx = browser.new_context(viewport={"width": width, "height": 900}, color_scheme=scheme)
    ctx.grant_permissions(["microphone"])
    page = ctx.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    # Network failures we mock on purpose (503 while starting) also log; only script errors count.
    page.on("console", lambda m: m.type == "error" and not m.text.startswith("Failed to load resource") and errors.append(m.text))
    mock = MockServer()
    mock.health = health
    mock.install(page)
    if config is not None:
        page.route("**/space-config.json", lambda r: r.fulfill(status=200, content_type="application/json", body=json.dumps(config)))
    page.goto(site)
    page.wait_for_function("document.querySelectorAll('#tts-lang option').length > 0 && document.querySelector('#tts-voice').options.length > 0")
    return ctx, page, mock, errors


def _upload(page, name="clip.wav"):
    page.set_input_files("#file", files=[{"name": name, "mimeType": "audio/wav", "buffer": _wav()}])


def _shot(page, name: str) -> None:
    out = os.environ.get("SUNBOL_SCREENSHOTS")
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(Path(out) / f"{name}.png"), full_page=True)


def _no_sideways_scroll(page) -> bool:
    return page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth")


def test_getting_ready_disables_actions_until_health_is_ok(browser, site):
    ctx, page, mock, errors = _open(browser, site, health="starting")
    try:
        page.wait_for_selector("#ready:not([hidden])")
        assert "Getting ready" in page.inner_text("#ready")
        assert page.is_disabled("#record")
        assert page.is_disabled("#file")
        assert page.is_disabled("#speak")
        _shot(page, "state-getting-ready")
        mock.health = "ok"
        page.wait_for_selector("#ready", state="hidden", timeout=10000)
        assert page.is_enabled("#record")
        assert page.is_enabled("#file")
        assert page.is_enabled("#speak")
        assert not errors, errors
    finally:
        ctx.close()


def test_server_down_shows_an_error_banner_and_keeps_actions_off(browser, site):
    ctx, page, mock, errors = _open(browser, site, health="down")
    try:
        page.wait_for_selector("#ready.is-error")
        assert "Can't reach the demo server" in page.inner_text("#ready")
        assert page.is_disabled("#record") and page.is_disabled("#speak")
    finally:
        ctx.close()


def test_english_only_demo_offers_only_english(browser, site):
    assert CONFIG == {"languages": ["en"], "voices": ["light"]}, "update this test if the demo grows"
    ctx, page, mock, errors = _open(browser, site)
    try:
        page.wait_for_selector("#record:not([disabled])")
        stt = page.eval_on_selector_all("#stt-lang option", "os => os.map(o => o.value)")
        tts = page.eval_on_selector_all("#tts-lang option", "os => os.map(o => o.value)")
        voices = page.eval_on_selector_all("#tts-voice option", "os => os.map(o => o.value)")
        assert stt == CONFIG["languages"] and "auto" not in stt, "no 'Detect automatically' with one language"
        assert tts == CONFIG["languages"] and page.input_value("#tts-lang") == "en"
        assert voices == CONFIG["voices"]
        assert page.is_hidden("#tts-voice-field"), "one voice: no voice picker"
        assert page.is_visible("#demo-scope")
        assert "English only" in page.inner_text("#demo-scope")
        foot = page.inner_text("footer")
        assert foot.startswith("Privacy.") and "scrambled form of your IP address" in foot and "18 and over" in foot
        assert "Voices you hear here are AI-generated." in foot
        links = page.eval_on_selector_all("footer a", "as => as.map(a => a.getAttribute('href'))")
        assert links == ["https://github.com/WhyInat1/sunbol/security/advisories/new", "https://huggingface.co/privacy"]
        assert not errors, errors
    finally:
        ctx.close()


def test_upload_shows_text_and_the_pinned_language(browser, site):
    ctx, page, mock, errors = _open(browser, site)
    try:
        page.wait_for_selector("#record:not([disabled])")
        mock.next_results.append((200, {"text": "hello there", "language": "en", "language_confidence": 1.0, "warnings": []}))
        _upload(page)
        page.wait_for_selector("#result-meta:not([hidden])")
        assert page.inner_text("#output") == "hello there"
        assert page.inner_text("#detected") == "Written as English."
        assert page.is_hidden("#choice")
        assert mock.form_field(mock.requests[-1], "language") == "en"
        assert not errors, errors
    finally:
        ctx.close()


def test_wider_config_detects_the_language_and_shows_confidence(browser, site):
    ctx, page, mock, errors = _open(browser, site, config=MULTI)
    try:
        page.wait_for_selector("#record:not([disabled])")
        assert page.eval_on_selector_all("#stt-lang option", "os => os.map(o => o.value)") == ["auto", "en", "hi", "ur", "kn"]
        assert page.is_visible("#tts-voice-field")
        mock.next_results.append((200, {"text": "ನಮಸ್ಕಾರ", "language": "kn", "language_confidence": 0.97, "warnings": []}))
        _upload(page)
        page.wait_for_selector("#result-meta:not([hidden])")
        assert page.inner_text("#output") == "ನಮಸ್ಕಾರ"
        assert page.inner_text("#detected") == "Heard as Kannada (97% sure)."
        assert mock.form_field(mock.requests[-1], "language") == "auto"
        assert not errors, errors
    finally:
        ctx.close()


def test_hindi_urdu_choice_resends_with_the_chosen_language(browser, site):
    ctx, page, mock, errors = _open(browser, site, config=MULTI)
    try:
        page.wait_for_selector("#record:not([disabled])")
        mock.next_results.append((200, {"text": "आप कैसे हैं", "language": "hi", "language_confidence": 0.6, "warnings": []}))
        _upload(page)
        page.wait_for_selector("#choice:not([hidden])")
        assert page.get_attribute('#choice button[data-lang="hi"]', "aria-pressed") == "true"
        mock.next_results.append((200, {"text": "آپ کیسے ہیں", "language": "ur", "language_confidence": 0.6, "warnings": []}))
        page.click('#choice button[data-lang="ur"]')
        page.wait_for_function("document.querySelector('#output').textContent.includes('آپ')")
        assert mock.form_field(mock.requests[-1], "language") == "ur"
        assert page.get_attribute('#choice button[data-lang="ur"]', "aria-pressed") == "true"
        assert page.evaluate("getComputedStyle(document.querySelector('#output')).direction") == "rtl"
        _shot(page, "state-hindi-urdu-choice")
        assert page.inner_text("#detected") == "Written as Urdu."

        # Now an empty result: the placeholder must read left to right even after Urdu.
        mock.next_results.append((200, {"text": "", "language": "ur", "warnings": []}))
        _upload(page)
        page.wait_for_function("document.querySelector('#output .placeholder') !== null")
        assert page.evaluate("getComputedStyle(document.querySelector('#output .placeholder')).direction") == "ltr"
        assert page.evaluate("getComputedStyle(document.querySelector('#output')).direction") == "ltr"
        assert page.is_hidden("#choice")
        _shot(page, "state-empty-after-urdu")
        assert not errors, errors
    finally:
        ctx.close()


def test_no_speech_shows_the_advice_exactly_once(browser, site):
    ctx, page, mock, errors = _open(browser, site)
    try:
        page.wait_for_selector("#record:not([disabled])")
        server_msg = "No speech found. Try again closer to the microphone."
        mock.next_results.append((200, {"text": "", "warnings": [{"code": "no_speech", "message": server_msg}]}))
        _upload(page)
        page.wait_for_selector("#output .advice")
        body = page.inner_text("body")
        assert body.count(ADVICE_START) == 1, body
        assert server_msg not in body
        assert "No speech heard." in page.inner_text("#output")
        assert page.evaluate("getComputedStyle(document.querySelector('#output .placeholder')).direction") == "ltr"
        assert page.is_hidden("#warnings")
        assert page.is_hidden("#result-meta")
        _shot(page, "state-no-speech")
    finally:
        ctx.close()


def test_other_warnings_are_listed(browser, site):
    ctx, page, mock, errors = _open(browser, site)
    try:
        page.wait_for_selector("#record:not([disabled])")
        w = {"code": "xlit_unavailable", "message": "Roman-letter Hinglish is off: the transliterator is not installed."}
        mock.next_results.append((200, {"text": "aap kaise ho", "language": "hi", "language_confidence": 0.9, "warnings": [w]}))
        _upload(page)
        page.wait_for_selector("#warnings:not([hidden])")
        assert page.inner_text("#warnings") == w["message"]
        assert page.is_hidden("#choice"), "no Hindi/Urdu choice when the demo offers neither"
    finally:
        ctx.close()


def test_server_error_is_shown_with_its_hint(browser, site):
    ctx, page, mock, errors = _open(browser, site)
    try:
        page.wait_for_selector("#record:not([disabled])")
        err = {"error": {"code": "MODEL_UNAVAILABLE", "message": "The Kannada model is not installed.", "hint": "See Status in the README.", "param": "language"}}
        mock.next_results.append((503, err))
        _upload(page)
        page.wait_for_selector("#stt-status.is-error")
        st = page.inner_text("#stt-status")
        assert "The Kannada model is not installed." in st and "See Status in the README." in st
        assert page.get_attribute("#stt-status", "role") == "alert"
        assert page.is_enabled("#file"), "the page recovers and lets the visitor try again"
        _shot(page, "state-error")
    finally:
        ctx.close()


def test_upload_over_25_mb_is_refused_before_sending(browser, site):
    ctx, page, mock, errors = _open(browser, site)
    try:
        page.wait_for_selector("#record:not([disabled])")
        page.set_input_files("#file", files=[{"name": "big.wav", "mimeType": "audio/wav", "buffer": b"\0" * (25 * 1024 * 1024 + 1)}])
        page.wait_for_selector("#stt-status.is-error")
        assert "25 MB" in page.inner_text("#stt-status")
        assert not [r for r in mock.requests if r["url"].endswith("/audio/transcriptions")]
    finally:
        ctx.close()


def test_recording_with_a_fake_microphone_sends_a_wav(browser, site):
    ctx, page, mock, errors = _open(browser, site)
    try:
        page.wait_for_selector("#record:not([disabled])")
        mock.next_results.append((200, {"text": "hello", "language": "en", "language_confidence": 0.99, "warnings": []}))
        page.click("#record")
        page.wait_for_selector('#record[aria-pressed="true"]')
        page.wait_for_timeout(1200)
        page.click("#record")
        page.wait_for_function("document.querySelector('#output').textContent === 'hello'", timeout=15000)
        rec = mock.requests[-1]
        assert b'filename="recording.wav"' in rec["body"]
        assert b"RIFF" in rec["body"] and b"WAVE" in rec["body"]
        assert not errors, errors
    finally:
        ctx.close()


def test_speak_plays_the_audio_with_the_ai_label(browser, site):
    ctx, page, mock, errors = _open(browser, site)
    try:
        page.wait_for_selector("#speak:not([disabled])")
        assert page.input_value("#tts-lang") == "en"
        assert "₹2,50,000" in page.input_value("#tts-text"), "sample text is kept"
        assert page.is_hidden("#ai-label") and page.is_hidden("#player")
        page.click("#speak")
        page.wait_for_selector("#player:not([hidden])")
        assert page.is_visible("#ai-label"), "the label shows whenever the player does"
        assert page.inner_text("#ai-label") == "AI-generated voice"
        assert page.get_attribute("#ai-label", "data-marked") == "true"
        assert page.get_attribute("#player", "aria-describedby") == "ai-label"
        assert page.get_attribute("#player", "src").startswith("blob:")
        sent = json.loads(mock.requests[-1]["body"])
        assert sent["language"] == "en" and sent["voice"] == "light" and "₹2,50,000" in sent["input"]
        _shot(page, "state-ai-label")
        page.fill("#tts-text", "   ")
        page.click("#speak")
        assert page.get_attribute("#tts-status", "role") == "alert"
        assert not errors, errors
    finally:
        ctx.close()


def test_no_speed_control_on_the_page(browser, site):
    ctx, page, mock, errors = _open(browser, site)
    try:
        assert page.evaluate("document.querySelectorAll('[id*=speed i], [name*=speed i]').length") == 0
        assert "speed" not in page.inner_text("body").lower()
    finally:
        ctx.close()


@pytest.mark.parametrize("width", [1280, 400])
@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_layout_and_screenshots(browser, site, width, scheme, tmp_path):
    out = Path(os.environ.get("SUNBOL_SCREENSHOTS") or tmp_path)
    out.mkdir(parents=True, exist_ok=True)
    ctx, page, mock, errors = _open(browser, site, width=width, scheme=scheme)
    try:
        page.wait_for_selector("#record:not([disabled])")
        assert _no_sideways_scroll(page), "index.html scrolls sideways"
        bg = page.evaluate("getComputedStyle(document.body).backgroundColor")
        assert (bg == "rgb(16, 20, 28)") == (scheme == "dark")
        page.screenshot(path=str(out / f"space-{width}-{scheme}-ready.png"), full_page=True)

        mock.next_results.append((200, {"text": "The meeting is at 4 PM tomorrow.", "language": "en", "language_confidence": 1.0, "warnings": []}))
        _upload(page)
        page.wait_for_selector("#result-meta:not([hidden])")
        page.click("#speak")
        page.wait_for_selector("#ai-label:not([hidden])")
        assert _no_sideways_scroll(page)
        page.screenshot(path=str(out / f"space-{width}-{scheme}-result.png"), full_page=True)

        page.goto(site + "languages.html")
        assert _no_sideways_scroll(page), "languages.html scrolls sideways"
        page.screenshot(path=str(out / f"languages-{width}-{scheme}.png"), full_page=True)
        assert not errors, errors
    finally:
        ctx.close()
