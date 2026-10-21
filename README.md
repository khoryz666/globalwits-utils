# globalwits-utils

Fixes unexpected pop-up blockages on a Playwright-controlled Chrome or Chromium page.

## Install

```bash
pip install -e .
```

## CLI

```bash
resolve-blockage --cdp-url http://127.0.0.1:9222 --page-url example.com
```

## Library

```python
from globalwits_utils.resolver import resolve_blockage

await resolve_blockage(page)
```

The caller supplies the Playwright page or browser endpoint.
