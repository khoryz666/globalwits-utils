"""Resolve unexpected pop-up blockages on a Playwright-controlled page.

The calling tool supplies the Playwright page or browser DevTools endpoint.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import os
import random
import sys
import time
from typing import Any

from playwright.async_api import async_playwright

from globalwits_utils.blockage import (
    _looks_like_blockage,
    detect_blockage_dialog,
    recognize_math_prompt,
)

RESOLVED_EVENT = "blockage-resolved"
__all__ = [
    "BlockageError",
    "RESOLVED_EVENT",
    "DEFAULT_DELAY_S",
    "read_math_prompt",
    "resolve_blockage",
    "wait_for_resolution",
    "main",
]
DEFAULT_DELAY_S = (2.0, 5.0)


class BlockageError(RuntimeError):
    """The blockage dialog could not be found, read or submitted."""


async def _random_pause(delay_range: tuple[float, float]) -> None:
    low, high = delay_range
    if high <= 0:
        return
    await asyncio.sleep(random.uniform(low, high))


async def _wait_for_dialog(page, wait_s: float) -> dict | None:
    deadline = time.monotonic() + wait_s
    while True:
        info = await detect_blockage_dialog(page)
        if info:
            return info
        if time.monotonic() >= deadline:
            return None
        await page.wait_for_timeout(200)


async def resolve_blockage(
    page,
    *,
    delay_s: tuple[float, float] = DEFAULT_DELAY_S,
    wait_s: float = 0.0,
    event_name: str = RESOLVED_EVENT,
    emit=None,
) -> None:
    """Fix an unexpected blockage on a Playwright page."""

    def report(msg: str) -> None:
        if emit:
            emit(msg)

    info = await _wait_for_dialog(page, wait_s)
    if not info:
        raise BlockageError("no blockage dialog found on the page")
    rect = info.get("image")
    if not rect:
        raise BlockageError("blockage dialog found but its image is missing")
    if info.get("data"):
        shot = base64.b64decode(info["data"])
    else:
        shot = await page.screenshot(clip=rect)
    if not _looks_like_blockage(shot):
        raise BlockageError("the detected image does not look like a math prompt")

    # Step 1 and 2: recognise the numbers and +/- symbols and chain them into a string.
    recognised = await asyncio.to_thread(recognize_math_prompt, shot)
    expression = str(recognised["expression"])
    result = int(recognised["result"])
    report(f"Recognised prompt expression: {expression}")

    # Wait 2 to 5 seconds after recognition before typing the response.
    await _random_pause(delay_s)

    # Fill the computed result and submit.
    inp = page.locator("[data-gw-blockage='input']").first
    try:
        await inp.fill(str(result))
        ok = page.locator("[data-gw-blockage='ok']").first
        if await ok.count():
            await ok.click()
        else:
            await inp.press("Enter")
    except Exception as exc:
        raise BlockageError(f"could not fill or submit the blockage response: {exc}") from exc

    # Wait 2 to 5 seconds after submitting.
    await _random_pause(delay_s)

    # Signal the calling tool through a browser event.
    detail = {"expression": expression, "result": result}
    await page.evaluate(
        """({name, detail}) => {
          const event = new CustomEvent(name, {detail, bubbles: true});
          document.dispatchEvent(event);
        }""",
        {"name": event_name, "detail": detail},
    )
    report(f"Response submitted: {expression} = {result}")


async def wait_for_resolution(page, *, event_name: str = RESOLVED_EVENT, timeout_s: float = 60.0) -> dict[str, Any]:
    """Wait for the tool to finish and return its result."""
    detail = await page.evaluate(
        """({name, timeout}) => new Promise((resolve) => {
          const handler = (event) => { document.removeEventListener(name, handler); resolve(event.detail); };
          document.addEventListener(name, handler);
          setTimeout(() => { document.removeEventListener(name, handler); resolve(null); }, timeout * 1000);
        })""",
        {"name": event_name, "timeout": timeout_s},
    )
    if detail is None:
        raise BlockageError("timed out waiting for the resolution event")
    return detail


def read_math_prompt(data: bytes) -> dict[str, Any]:
    """Read a blockage prompt image."""
    return recognize_math_prompt(data)


async def _cli_async(args: argparse.Namespace) -> int:
    async with async_playwright() as pw:
        browser = await pw.chromium.connect_over_cdp(args.cdp_url)
        pages = [page for context in browser.contexts for page in context.pages if not page.is_closed()]
        if args.page_url:
            pages = [page for page in pages if args.page_url in page.url]
        if not pages:
            raise BlockageError("no matching browser page found")

        deadline = time.monotonic() + max(0.0, args.timeout)
        target = None
        while True:
            for page in pages:
                if await detect_blockage_dialog(page):
                    target = page
                    break
            if target is not None:
                break
            if time.monotonic() >= deadline:
                break
            await asyncio.sleep(0.2)
        if target is None:
            raise BlockageError("no blockage dialog found on the selected page")
        messages: list[str] = []
        await resolve_blockage(target, wait_s=0.0, emit=(None if args.quiet else messages.append))
        for message in messages:
            print(message, file=sys.stderr)
        return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Resolve an unexpected blockage dialog on a Playwright page.")
    parser.add_argument(
        "--cdp-url",
        default=os.getenv("BLOCKAGE_RESOLVER_CDP_URL", ""),
        help="Chrome/Chromium DevTools endpoint, for example http://127.0.0.1:9222",
    )
    parser.add_argument("--page-url", default="", help="only consider pages whose URL contains this text")
    parser.add_argument("--timeout", type=float, default=10.0, help="seconds to wait for the blockage dialog")
    parser.add_argument("--quiet", action="store_true", help="do not print progress to stderr")
    args = parser.parse_args(argv)
    if not args.cdp_url:
        parser.error("--cdp-url or BLOCKAGE_RESOLVER_CDP_URL is required")
    try:
        return asyncio.run(_cli_async(args))
    except Exception as exc:
        print(f"resolve-blockage: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
