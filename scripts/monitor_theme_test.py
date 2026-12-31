"""Browser regression for all appearance modes, real SVG colors and offline use."""
import argparse
import json
import os
from pathlib import Path
from playwright.sync_api import sync_playwright, expect

def verify_contrast(page, selector, background, ratio=4.5, prop="color"):
    result=page.evaluate(r"""([selector,background,prop])=>{
      const fg=getComputedStyle(document.querySelector(selector))[prop];
      const bg=getComputedStyle(document.querySelector(background)).backgroundColor;
      function lum(color){const rgb=color.match(/[\d.]+/g).slice(0,3).map(Number).map(v=>v/255).map(v=>v<=.04045?v/12.92:((v+.055)/1.055)**2.4);return rgb[0]*.2126+rgb[1]*.7152+rgb[2]*.0722}
      const a=lum(fg),b=lum(bg);return {fg,bg,ratio:(Math.max(a,b)+.05)/(Math.min(a,b)+.05)};
    }""",[selector,background,prop])
    assert result["ratio"]>=ratio,(selector,result)
    return {**result,"selector":selector,"theme":page.locator("html").get_attribute("data-theme")}

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--url",required=True);parser.add_argument("--preview",type=Path,required=True);parser.add_argument("--out",type=Path,required=True);a=parser.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    results=[];errors=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True,executable_path=os.environ.get("CHROMIUM_BIN") or None,args=["--no-sandbox","--disable-dev-shm-usage","--disable-gpu"])
        page=browser.new_page(viewport={"width":1440,"height":1000},color_scheme="light",accept_downloads=True)
        page.on("pageerror",lambda err:errors.append(str(err)))
        page.goto(a.url);expect(page.locator("#network-svg .map-node")).to_have_count(22)
        expect(page.locator("#theme-select")).to_have_value("system")
        expect(page.locator("html")).to_have_attribute("data-theme","light")
        page.locator("#timeline-slider").fill("12");page.locator("#asset-picker").select_option("J-05");page.locator("#map-values").check()
        for mode in ["light","dark"]:
            page.locator("#theme-select").select_option(mode)
            expect(page.locator("html")).to_have_attribute("data-theme",mode)
            expect(page.locator("#hour-label")).to_have_text("12:00")
            expect(page.locator("#asset-picker")).to_have_value("J-05")
            for sel,bg,prop,ratio in [(".kpi-top",".kpi-grid","color",4.5),(".page-head p","body","color",4.5),(".banner b",".banner","color",4.5),("#theme-select","#theme-select","color",4.5),(".primary-btn",".primary-btn","color",4.5),(".map-label",".map-stage","fill",4.5),(".map-value",".map-stage","fill",4.5),("#asset-chart text",".asset-panel","fill",4.5),("#asset-chart path[stroke='var(--series-a)']",".asset-panel","stroke",3)]:
                results.append(verify_contrast(page,sel,bg,ratio,prop))
            page.screenshot(path=str(a.out/f"network_{mode}.png"),full_page=True)
        page.locator("#map-values").uncheck()
        page.locator("#asset-register summary").click();expect(page.locator("#register-body tbody tr")).to_have_count(51)
        results.append(verify_contrast(page,".data-table th",".data-table th"))
        page.get_by_role("button",name="Scenario comparison").click();expect(page.get_by_role("heading",name="Asset-level comparison")).to_be_visible()
        assert page.locator("#cmp-pressure path[stroke='var(--series-b)']").get_attribute("stroke-dasharray")=="5 3"
        page.screenshot(path=str(a.out/"comparison_dark.png"),full_page=True)
        page.get_by_role("button",name="Model benchmark").click();expect(page.locator("#model-body")).to_contain_text("GraphSAGE")
        page.screenshot(path=str(a.out/"benchmark_dark.png"),full_page=True)
        page.get_by_role("button",name="Evidence & QA").click();expect(page.locator("#evidence-body")).to_contain_text("192/192")
        page.screenshot(path=str(a.out/"evidence_dark.png"),full_page=True)
        page.get_by_role("button",name="About this workspace").click();expect(page.locator("#about-dialog")).to_be_visible()
        results.append(verify_contrast(page,"#about-dialog p","#about-dialog"));page.get_by_role("button",name="Got it").click()
        page.reload();expect(page.locator("#theme-select")).to_have_value("dark");expect(page.locator("html")).to_have_attribute("data-theme","dark")
        page.locator("#theme-select").select_option("system");expect(page.locator("html")).to_have_attribute("data-theme","light")
        page.emulate_media(color_scheme="dark");expect(page.locator("html")).to_have_attribute("data-theme","dark")
        page.locator("#theme-select").select_option("light");page.emulate_media(color_scheme="dark");expect(page.locator("html")).to_have_attribute("data-theme","light")
        page.locator("#theme-select").select_option("system");expect(page.locator("html")).to_have_attribute("data-theme","dark")
        mobile=browser.new_page(viewport={"width":390,"height":844},is_mobile=True,has_touch=True,color_scheme="dark",device_scale_factor=1)
        mobile.on("pageerror",lambda err:errors.append(str(err)));mobile.goto(a.url)
        expect(mobile.locator("#network-svg .map-node")).to_have_count(22);expect(mobile.locator("html")).to_have_attribute("data-theme","dark")
        assert mobile.evaluate("document.documentElement.scrollWidth<=innerWidth")
        mobile.screenshot(path=str(a.out/"mobile_dark.png"),full_page=True)
        mobile.locator("#theme-select").select_option("light");expect(mobile.locator("html")).to_have_attribute("data-theme","light")
        assert mobile.evaluate("document.documentElement.scrollWidth<=innerWidth")
        # Offline standalone preview: no hosted requests, all modes, CSV.
        offline=browser.new_page(viewport={"width":1440,"height":1000},color_scheme="dark",accept_downloads=True)
        requests=[];offline.on("request",lambda r:requests.append(r.url) if r.url.startswith(("http:","https:")) else None)
        offline.on("pageerror",lambda err:errors.append(str(err)))
        offline.goto(a.preview.resolve().as_uri());expect(offline.locator("#network-svg .map-node")).to_have_count(22)
        expect(offline.locator("html")).to_have_attribute("data-theme","dark")
        offline.locator("#theme-select").select_option("light");expect(offline.locator("html")).to_have_attribute("data-theme","light")
        offline.locator("#theme-select").select_option("dark");expect(offline.locator("html")).to_have_attribute("data-theme","dark")
        with offline.expect_download() as d:offline.get_by_role("link",name="Export CSV").click()
        assert d.value.suggested_filename.endswith("-synthetic.csv");assert not requests,requests
        assert not errors,errors
        browser.close()
    result={"status":"passed","contrast_checks":results,"min_contrast_ratio":min(x["ratio"] for x in results),"checked_modes":["system","light","dark"],"desktop":"1440x1000","mobile":"390x844","browser_errors":0,"offline_http_requests":0,"checks":["system detection and live OS change","user override","reload persistence","selection and replay preserved","computed SVG and text contrast","dark map and tables","dark comparison, model and evidence pages","mobile theme switch","offline file mode and CSV"]}
    (a.out/"theme_test.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=="__main__":main()
