---
name: blockage-resolver
description: >-
  Fix unexpected pop-up blockages on a Playwright-controlled Chrome or Chromium
  page when the resolve-blockage command or globalwits_utils.resolver library
  is available.
---

# Blockage resolver

Use `resolve-blockage` or `globalwits_utils.resolver.resolve_blockage(page)` when a page is blocked by an unexpected pop-up. It fixes the blockage. The caller supplies the Playwright page or browser endpoint.
