from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 1440, "height": 1000})
    page.goto("http://127.0.0.1:5173", wait_until="networkidle")
    page.click("button:has-text('FORECAST')")
    page.wait_for_timeout(1500)

    select_count = page.locator("select").count()
    print("select_count", select_count)

    labels = []
    for i in range(select_count):
        opts = page.locator("select").nth(i).locator("option")
        labels.append([opts.nth(j).text_content() for j in range(min(3, opts.count()))])
    print("select_samples", labels)

    page.click("button:has-text('RUN INFERENCE')")
    page.wait_for_timeout(2500)

    has_error = page.locator("text=DATA NOT FOUND").count() > 0 or page.locator("text=API 500").count() > 0
    print("has_error", has_error)

    wrapper = page.locator(".recharts-wrapper")
    wrapper_info = page.evaluate("el => ({w: el.clientWidth, h: el.clientHeight})", wrapper.first.element_handle()) if wrapper.count() else None
    print("wrapper_info", wrapper_info)

    area_count = page.locator(".recharts-area-area").count()
    line_count = page.locator(".recharts-area-curve").count()
    axis_ticks = page.locator(".recharts-cartesian-axis-tick").count()
    print("area_count", area_count, "line_count", line_count, "axis_ticks", axis_ticks)

    page.screenshot(path="artifacts/ui-driver-check/forecast_debug.png", full_page=True)
    browser.close()
