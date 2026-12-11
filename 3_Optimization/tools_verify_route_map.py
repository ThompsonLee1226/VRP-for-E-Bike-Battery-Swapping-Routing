"""Load a generated route map in a headless browser and report what actually painted.

Usage
-----
    python tools_verify_route_map.py <route_map.html> <screenshot.png>
"""
import os
import sys

from playwright.sync_api import sync_playwright

html = os.path.abspath(sys.argv[1])
out = os.path.abspath(sys.argv[2])

msgs = []
with sync_playwright() as pw:
    try:
        browser = pw.chromium.launch()
    except Exception:
        print("[info] bundled chromium unavailable; using channel=chrome")
        browser = pw.chromium.launch(channel="chrome")
    page = browser.new_page(viewport={"width": 1500, "height": 950})
    page.on("console", lambda m: msgs.append(f"{m.type}: {m.text}"))
    page.on("pageerror", lambda e: msgs.append(f"PAGEERROR: {e}"))
    # Block only the remote tile servers; blocking file:// would kill the document.
    page.route("http://**", lambda route: route.abort())
    page.route("https://**", lambda route: route.abort())
    page.goto("file:///" + html.replace("\\", "/"), wait_until="domcontentloaded")
    page.wait_for_timeout(4000)

    stats = page.evaluate(
        r"""() => {
            const canvases = document.querySelectorAll('canvas');
            let painted = 0, total = 0;
            canvases.forEach(c => {
              total += c.width * c.height;
              try {
                const d = c.getContext('2d').getImageData(0,0,c.width,c.height).data;
                for (let i = 3; i < d.length; i += 4) { if (d[i] > 0) painted++; }
              } catch (e) { painted = -1; }
            });
            // SVG polylines are how folium draws the route, markers and overlay.
            const svgPaths = document.querySelectorAll('svg path').length;
            const markers  = document.querySelectorAll('.leaflet-marker-icon').length;
            const controls = document.querySelectorAll('.leaflet-control-layers-base label').length;
            const panel    = !!document.querySelector('div[style*="position:fixed"]');
            const text     = document.body.innerText;
            return {
              nCanvas: canvases.length, canvasPixels: total, paintedPixels: painted,
              svgPaths, markers, basemapChoices: controls, infoPanel: panel,
              hasRouteWord: /Route/.test(text),
              hasDepotWord: /Depot/.test(text),
              hasInstance: /R01/.test(text),
            };
        }"""
    )
    try:
        import base64

        cdp = page.context.new_cdp_session(page)
        res = cdp.send("Page.captureScreenshot", {"format": "png"})
        with open(out, "wb") as fh:
            fh.write(base64.b64decode(res["data"]))
        print("screenshot written:", out)
    except Exception as exc:
        print(f"[warn] screenshot failed: {type(exc).__name__}: {exc}")
    browser.close()

print("stats:", stats)
print("console messages:")
for m in msgs[:25]:
    print("  ", m)
if not msgs:
    print("   (none)")
