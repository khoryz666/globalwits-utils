"""Blockage resolver tests."""

from __future__ import annotations

import asyncio
import base64
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures" / "prompts"


@pytest.fixture(autouse=True)
def _fresh_cache():
    from globalwits_utils import blockage

    blockage._math_config_cache.clear()
    yield
    blockage._math_config_cache.clear()


def _prompt_html(image_name: str, placeholder: str = "Enter your answer", dialog_class: str = "el-dialog__wrapper") -> str:
    image_b64 = base64.b64encode((FIXTURES / image_name).read_bytes()).decode()
    return f"""
<div class="{dialog_class}" id="dialog">
  <img id="cap" src="data:image/jpeg;base64,{image_b64}" width="130" height="48">
  <input id="answer" placeholder="{placeholder}">
  <button id="ok">OK</button>
</div>"""


@pytest.mark.parametrize(
    ("name", "expression", "result"),
    [
        ("math_90_minus_9.jpg", "90 - 9", 81),
        ("math_12_plus_34.jpg", "12 + 34", 46),
        ("arith_9.jpg", "5 + 4", 9),
        ("arith_3.jpg", "5 - 2", 3),
    ],
)
def test_recognises_math_expressions(name: str, expression: str, result: int) -> None:
    from globalwits_utils.blockage import recognize_math_prompt

    outcome = recognize_math_prompt((FIXTURES / name).read_bytes())
    assert outcome == {"expression": expression, "result": result}


async def test_detects_dialog_without_answer_placeholder_or_dialog_classes(tmp_path: Path) -> None:
    from playwright.async_api import async_playwright

    from globalwits_utils.resolver import resolve_blockage
    from globalwits_utils.blockage import detect_blockage_dialog

    html = f"""<!doctype html>
<html><body>
{_prompt_html("math_90_minus_9.jpg", placeholder="type here", dialog_class="plainBox")}
<script>
  window.events = [];
  document.addEventListener('blockage-resolved', e => window.events.push(e.detail));
  document.getElementById('ok').onclick = () => {{
    window.filled = document.getElementById('answer').value;
    document.getElementById('dialog').remove();
  }};
</script>
</body></html>"""
    page_file = tmp_path / "plain.html"
    page_file.write_text(html, encoding="utf-8")

    async with async_playwright() as pw:
        browser = await pw.chromium.launch()
        page = await browser.new_page()
        await page.goto(page_file.as_uri())
        assert await detect_blockage_dialog(page) is not None
        await resolve_blockage(page, delay_s=(0.0, 0.0))
        assert (await page.evaluate("window.filled")) == "81"
        assert await page.evaluate("window.events") == [{"expression": "90 - 9", "result": 81}]
        await browser.close()


async def test_detects_gitis_element_ui_dialog_and_spaced_chinese_button(tmp_path: Path) -> None:
    from playwright.async_api import async_playwright

    from globalwits_utils.resolver import resolve_blockage

    image_b64 = base64.b64encode((FIXTURES / "math_90_minus_9.jpg").read_bytes()).decode()
    html = f"""<!doctype html>
<html><body>
<div class="el-dialog__wrapper" style="position:fixed;inset:0;pointer-events:none">
  <div class="el-dialog"><p>Unrelated notice</p></div>
</div>
<div class="el-dialog__wrapper" id="dialog">
  <div class="el-dialog">
    <img class="el-image__inner" src="data:image/jpeg;base64,{image_b64}" width="130" height="48">
    <input class="el-input__inner" type="text" placeholder="验证码">
    <button class="el-button el-button--primary" id="ok"><span>确 定</span></button>
  </div>
</div>
<script>
  document.getElementById('ok').onclick = () => {{
    window.filled = document.querySelector('input.el-input__inner').value;
    document.getElementById('dialog').remove();
  }};
</script>
</body></html>"""
    page_file = tmp_path / "gitis.html"
    page_file.write_text(html, encoding="utf-8")

    async with async_playwright() as pw:
        browser = await pw.chromium.launch()
        page = await browser.new_page()
        await page.goto(page_file.as_uri())
        await resolve_blockage(page, delay_s=(0.0, 0.0))
        assert await page.evaluate("window.filled") == "81"
        await browser.close()


async def test_resolves_blockage_and_signals_done_event(tmp_path: Path) -> None:
    from playwright.async_api import async_playwright

    from globalwits_utils import resolver

    html = f"""<!doctype html>
<html><body>
{_prompt_html("math_90_minus_9.jpg")}
<script>
  window.events = [];
  document.addEventListener('blockage-resolved', e => window.events.push(e.detail));
  window.addEventListener('blockage-resolved', e => window.windowEvents = (window.windowEvents || []).concat(e.detail));
  document.getElementById('ok').onclick = () => {{
    window.filled = document.getElementById('answer').value;
    document.getElementById('dialog').remove();
  }};
</script>
</body></html>"""
    page_file = tmp_path / "math.html"
    page_file.write_text(html, encoding="utf-8")

    async with async_playwright() as pw:
        browser = await pw.chromium.launch()
        page = await browser.new_page()
        await page.goto(page_file.as_uri())
        calls: list[tuple[float, float]] = []
        original_uniform = resolver.random.uniform

        def fake_uniform(low: float, high: float) -> float:
            calls.append((low, high))
            return 0.0

        resolver.random.uniform = fake_uniform  # type: ignore[assignment]
        try:
            await resolver.resolve_blockage(page)
        finally:
            resolver.random.uniform = original_uniform  # type: ignore[assignment]
        assert (await page.evaluate("window.filled")) == "81"
        assert calls == [(2.0, 5.0), (2.0, 5.0)]
        expected = [{"expression": "90 - 9", "result": 81}]
        assert await page.evaluate("window.events") == expected
        assert await page.evaluate("window.windowEvents") == expected
        await browser.close()


async def test_wait_for_resolution_reads_the_event(tmp_path: Path) -> None:
    from playwright.async_api import async_playwright

    from globalwits_utils.resolver import resolve_blockage, wait_for_resolution

    html = f"""<!doctype html>
<html><body>
{_prompt_html("math_12_plus_34.jpg")}
<script>
  document.getElementById('ok').onclick = () => {{
    document.getElementById('dialog').remove();
  }};
</script>
</body></html>"""
    page_file = tmp_path / "wait.html"
    page_file.write_text(html, encoding="utf-8")

    async with async_playwright() as pw:
        browser = await pw.chromium.launch()
        page = await browser.new_page()
        await page.goto(page_file.as_uri())
        listener = asyncio.create_task(wait_for_resolution(page, timeout_s=10))
        await page.wait_for_timeout(100)
        await resolve_blockage(page, delay_s=(0.0, 0.0))
        assert await listener == {"expression": "12 + 34", "result": 46}
        await browser.close()


async def test_ignores_a_plain_logo_near_inputs(tmp_path: Path) -> None:
    from io import BytesIO

    from PIL import Image
    from playwright.async_api import async_playwright

    from globalwits_utils.resolver import BlockageError, resolve_blockage
    from globalwits_utils.blockage import detect_blockage_dialog

    buf = BytesIO()
    Image.new("RGB", (120, 40), (20, 90, 200)).save(buf, "PNG")
    logo = base64.b64encode(buf.getvalue()).decode()
    html = f"""<!doctype html>
<html><body>
<img id="logo" src="data:image/png;base64,{logo}" width="120" height="40">
<input class="el-input__inner" type="text" placeholder="Account">
<input type="password">
<button class="loginbutton">Login</button>
</body></html>"""
    page_file = tmp_path / "logo.html"
    page_file.write_text(html, encoding="utf-8")

    async with async_playwright() as pw:
        browser = await pw.chromium.launch()
        page = await browser.new_page()
        await page.goto(page_file.as_uri())
        assert await detect_blockage_dialog(page) is None
        with pytest.raises(BlockageError):
            await resolve_blockage(page, delay_s=(0.0, 0.0))
        await browser.close()


def test_evaluates_math_expressions_and_rejects_unsafe_input() -> None:
    from globalwits_utils.blockage import evaluate_math_expression

    assert evaluate_math_expression("90 - 9") == 81
    assert evaluate_math_expression("12 + 34 - 5") == 41
    assert evaluate_math_expression("5-9") == -4
    with pytest.raises(ValueError):
        evaluate_math_expression("__import__('os').system('id')")
    with pytest.raises(ValueError):
        evaluate_math_expression("1 * 2")


def test_cli_requires_a_browser_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    from globalwits_utils.resolver import main

    monkeypatch.delenv("BLOCKAGE_RESOLVER_CDP_URL", raising=False)
    with pytest.raises(SystemExit):
        main([])
