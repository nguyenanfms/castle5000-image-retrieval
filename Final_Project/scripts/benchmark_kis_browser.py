"""Measure the real local KIS grid in Chrome with a fixed scripted viewport policy."""

import argparse
import json
from pathlib import Path
import sys
from urllib.parse import urlparse

import numpy as np

from castle.index import atomic_json


ROOT = Path(__file__).resolve().parents[1]
PROBE = """
() => {
  const form = document.querySelector('#searchForm');
  const grid = document.querySelector('#results');
  window.kisVisible = () => Array.from(grid.querySelectorAll('img')).filter(img => {
    const rect = img.getBoundingClientRect();
    const w = Math.max(0, Math.min(innerWidth, rect.right) - Math.max(0, rect.left));
    const h = Math.max(0, Math.min(innerHeight, rect.bottom) - Math.max(0, rect.top));
    return img.complete && img.naturalWidth > 0 && rect.width * rect.height > 0
        && w * h >= rect.width * rect.height / 2;
  }).map(img => img.alt);
  form.addEventListener('submit', () => {
    const start = performance.now();
    const probe = window.kisProbe = {ms: null, replaced: false};
    const observer = new MutationObserver(() => probe.replaced = true);
    observer.observe(grid, {childList: true});
    const sample = () => {
      if (probe.replaced && window.kisVisible().length) {
        probe.ms = performance.now() - start;
        observer.disconnect();
      } else if (performance.now() - start < 180000) {
        requestAnimationFrame(sample);
      } else {
        observer.disconnect();
      }
    };
    requestAnimationFrame(sample);
  }, {capture: true});
}
"""


def run(page, base, manifest):
    page.goto(base, wait_until="domcontentloaded")
    page.locator("#results img").first.wait_for(timeout=30000)
    page.wait_for_function("document.querySelector('#searchMode').value === 'siglip2_hybrid'")
    page.evaluate(PROBE)
    # Use three disjoint four-hint cases per grid size. Browser scroll is a measurement policy.
    cases = manifest["cases"]
    selected = [[cases[i] for i in (0, 8, 12)], [cases[i] for i in (1, 9, 13)],
                [cases[i] for i in (2, 10, 14)]]
    rows = []
    for size, group in zip((20, 24, 48), selected, strict=True):
        page.locator("#limit").evaluate("(el, k) => { if (!Array.from(el.options || []).some(o => "
                                       "o.value === String(k)) && el.tagName === 'SELECT') "
                                       "el.add(new Option(String(k), String(k))); el.value = String(k); }", size)
        for case in group:
            targets = {manifest["records"][i]["filename"] for i in case["targets"]}
            viewed = set()
            for step, query in enumerate(case["queries"], 1):
                page.evaluate("window.scrollTo(0, 0)")
                page.locator("#query").fill(query)
                with page.expect_response(lambda response: response.url.endswith("/api/search")
                                          and response.request.method == "POST", timeout=180000) as response:
                    page.locator("#searchButton").click()
                data = response.value.json()
                if data["search_mode"] != "siglip2_hybrid" or len(data["results"]) != size or not data["search_id"]:
                    raise ValueError("Browser result differs from requested mode or grid size")
                page.wait_for_function("typeof window.kisProbe?.ms === 'number'", timeout=30000)
                names = [r["filename"] for r in data["results"]]
                actual = page.locator("#results img").evaluate_all("(imgs) => imgs.map(i => i.alt)")
                if actual != names:
                    raise ValueError("The displayed order differs from the API")
                first_visible = page.evaluate("window.kisVisible()")
                fresh = [name for name in names if name in first_visible and name not in viewed]
                budget = max(0, size * step // len(case["queries"]) - len(viewed))
                credited = fresh[:budget]
                viewed.update(credited)
                rows.append({"case_id": case["id"], "second": 30 * (step - 1), "k": size,
                             "search_id": data["search_id"], "server_ms": data["took_ms"],
                             "first_thumbnail_ms": page.evaluate("window.kisProbe.ms"),
                             "visible_thumbnails": first_visible, "credited_under_budget": credited,
                             "hit_grid": bool(targets.intersection(names)),
                             "hit_viewport": bool(targets.intersection(first_visible)),
                             "hit_budgeted_viewport": bool(targets.intersection(credited))})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8006")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    url = urlparse(args.url)
    if url.scheme != "http" or url.hostname not in ("127.0.0.1", "localhost"):
        parser.error("The browser benchmark only accepts a local Castle server")
    sys.path.insert(0, str(ROOT / ".runtime" / "browser-tools"))
    from playwright.sync_api import sync_playwright

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    external, errors = [], []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", headless=True)
        context = browser.new_context(viewport={"width": 1440, "height": 900})
        def local_only(route):
            if urlparse(route.request.url).netloc != url.netloc:
                external.append(route.request.url)
                route.abort()
            else:
                route.continue_()
        context.route("**/*", local_only)
        page = context.new_page()
        page.on("pageerror", lambda error: errors.append(str(error)))
        rows = run(page, args.url, manifest)
        browser.close()
    if external or errors:
        raise RuntimeError(f"Browser errors={errors}; external requests={external}")
    summary = {k: {
        "hints": len(group),
        "grid_hits": sum(row["hit_grid"] for row in group),
        "viewport_hits": sum(row["hit_viewport"] for row in group),
        "budgeted_viewport_hits": sum(row["hit_budgeted_viewport"] for row in group),
        "first_thumbnail_p50_p95_ms": np.percentile([row["first_thumbnail_ms"] for row in group], [50, 95]).tolist(),
        "server_p50_p95_ms": np.percentile([row["server_ms"] for row in group], [50, 95]).tolist(),
    } for k in (20, 24, 48) if (group := [row for row in rows if row["k"] == k])}
    atomic_json(args.out, {"viewport": [1440, 900], "protocol": "Top of viewport after each search, no user or manual scroll",
                           "summary": summary, "rows": rows})
    print(f"Measured {len(rows)} live local grids with {len(errors)} page errors.", flush=True)


if __name__ == "__main__":
    main()
