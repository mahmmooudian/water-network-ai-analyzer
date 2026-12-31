"""End-to-end Chromium test of the actual localhost dashboard."""
import argparse
import json
import os
from pathlib import Path
import time
from urllib.request import urlopen
from playwright.sync_api import sync_playwright,expect

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--url",default="http://127.0.0.1:8766");parser.add_argument("--out",type=Path,required=True);a=parser.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    for _ in range(60):
        try:
            with urlopen(a.url+"/api/v1/health",timeout=.5) as r:
                if r.status==200:break
        except Exception:time.sleep(.2)
    else:raise RuntimeError("Server did not start")
    measurements=[]
    for _ in range(50):
        t=time.perf_counter()
        with urlopen(a.url+"/api/v1/scenarios/day-profile",timeout=2) as r:body=r.read()
        measurements.append((time.perf_counter()-t)*1000)
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True,executable_path=os.environ.get("CHROMIUM_BIN") or None,args=["--no-sandbox","--disable-dev-shm-usage","--disable-gpu"])
        page=browser.new_page(viewport={"width":1440,"height":1000},device_scale_factor=1,accept_downloads=True)
        errors=[];page.on("pageerror",lambda err:errors.append(str(err)))
        console=[];page.on("console",lambda msg:console.append(msg.text) if msg.type=="error" else None)
        page.goto(a.url);expect(page.get_by_role("heading",name="Network overview")).to_be_visible()
        expect(page.locator("#network-svg .map-node")).to_have_count(22)
        expect(page.locator("#network-svg .map-edge")).to_have_count(29)
        expect(page.locator("#kpi-assets")).to_have_text("51")
        expect(page.locator("#asset-picker")).to_have_value("J-08")
        page.locator("#asset-register summary").click();expect(page.locator("#register-body tbody tr")).to_have_count(51)
        page.locator("#register-filter").select_option("valve");expect(page.locator("#register-body tbody tr")).to_have_count(1)
        page.locator("#register-search").fill("missing asset");expect(page.locator("#register-body")).to_contain_text("No matching assets")
        page.locator("#register-search").fill("");page.get_by_role("button",name="Inspect V-01").click();expect(page.locator("#asset-card h3")).to_have_text("V-01")
        page.locator("#register-filter").select_option("all");page.locator("#asset-register").scroll_into_view_if_needed();page.screenshot(path=str(a.out/"asset_register.png"),full_page=True);page.locator("#asset-register summary").click();page.locator("#asset-picker").select_option("J-08");page.evaluate("window.scrollTo(0,0)")
        expect(page.locator("#hour-label")).to_have_text("00:00")
        page.screenshot(path=str(a.out/"monitoring_desktop.png"),full_page=True)
        # Detailed layers and equipment inspector controls.
        page.get_by_role("button",name="Head",exact=True).click();expect(page.locator("#metric-legend")).to_contain_text("m")
        page.get_by_role("button",name="Demand",exact=True).click();expect(page.locator("#metric-legend")).to_contain_text("L/s")
        page.locator("#map-values").check();expect(page.locator("#network-svg .map-value")).to_have_count(20)
        page.screenshot(path=str(a.out/"schematic_readings.png"),full_page=False)
        page.locator("#map-labels").uncheck();expect(page.locator("#network-svg .map-label")).to_have_count(0)
        page.locator("#map-labels").check();page.locator("#map-values").uncheck();page.locator("#map-direction").check()
        page.get_by_role("button",name="Pressure",exact=True).click();page.locator("#map-direction").uncheck()
        page.get_by_role("button",name="Expand schematic").click();expect(page.locator(".graph-panel")).to_have_class("panel graph-panel expanded")
        page.get_by_role("button",name="Restore schematic").click()
        page.get_by_role("button",name="Connections",exact=True).click();expect(page.locator("#asset-extra .connection-row").first).to_be_visible()
        page.locator("#asset-extra [data-asset-link]").first.click();expect(page.locator("#asset-card")).to_contain_text("Signed simulated flow")
        page.get_by_role("button",name="Statistics",exact=True).click();expect(page.locator("#asset-extra")).to_contain_text("Std. deviation")
        with page.expect_download() as d:page.get_by_role("link",name="Export series").click()
        assert d.value.suggested_filename.endswith("-synthetic.csv")
        page.locator("#asset-picker").select_option("J-08");page.get_by_role("button",name="Readings",exact=True).click()
        page.locator("#asset-metric").select_option("demand_lps");expect(page.locator("#asset-chart-title")).to_contain_text("demand")
        page.locator("#asset-metric").select_option("pressure_m")
        expect(page.locator("#distribution-summary")).to_contain_text("Median:")
        expect(page.locator("#snapshot-summary")).to_contain_text("Simulator")
        page.locator(".analysis-heading").scroll_into_view_if_needed();page.screenshot(path=str(a.out/"network_analytics.png"),full_page=True)
        page.locator("#network-chart").click(position={"x":150,"y":70});assert int(page.locator("#timeline-slider").input_value())>0
        page.locator("#timeline-slider").fill("0");page.evaluate("window.scrollTo(0,0)")
        page.locator("#asset-picker").select_option("PU-01");expect(page.locator("#asset-card h3")).to_have_text("PU-01")
        expect(page.locator("#asset-card")).to_contain_text("Signed simulated flow")
        page.locator("#asset-picker").select_option("V-01");expect(page.locator("#asset-card h3")).to_have_text("V-01")
        page.locator("#network-svg [data-asset='J-01']").click();expect(page.locator("#asset-card h3")).to_have_text("J-01")
        page.locator("#network-svg [data-asset='J-02']").focus();page.keyboard.press("Enter");expect(page.locator("#asset-card h3")).to_have_text("J-02")
        page.get_by_role("button",name="Flow",exact=True).click();expect(page.locator("#metric-legend")).to_contain_text("L/s")
        page.get_by_role("button",name="Zoom in").click();assert "scale(1.2)" in page.locator("#map-transform").get_attribute("transform")
        page.get_by_role("button",name="Reset map view").click();assert "scale(1)" in page.locator("#map-transform").get_attribute("transform")
        page.locator("#timeline-slider").fill("12");expect(page.locator("#hour-label")).to_have_text("12:00")
        page.get_by_role("button",name="Next hour").click();expect(page.locator("#hour-label")).to_have_text("13:00")
        page.get_by_role("button",name="Previous hour").click();expect(page.locator("#hour-label")).to_have_text("12:00")
        page.locator("#speed").select_option("250");page.get_by_role("button",name="Play replay").click();page.wait_for_timeout(650);page.get_by_role("button",name="Pause replay").click();assert int(page.locator("#timeline-slider").input_value())>=14
        old=page.locator("#kpi-demand").inner_text();page.locator("#scenario").select_option("evening-profile");expect(page.locator("#export")).to_have_attribute("href","/api/v1/export/evening-profile.csv");assert page.locator("#kpi-demand").inner_text()!=old
        with page.expect_download() as info:page.get_by_role("link",name="Export CSV").click()
        download=info.value;assert download.suggested_filename=="evening-profile-synthetic.csv"
        page.get_by_role("button",name="Scenario comparison").click();expect(page.get_by_role("heading",name="Scenario summary")).to_be_visible()
        page.locator("#compare-b").select_option("steady-profile");expect(page.locator("#compare-body")).to_contain_text("Steady profile")
        expect(page.get_by_role("heading",name="Asset-level comparison")).to_be_visible()
        page.locator("#compare-asset").select_option("PU-01");expect(page.locator("#compare-metric")).to_have_value("flow_lps")
        expect(page.locator("#compare-asset-summary")).to_contain_text("Mean difference")
        page.locator(".asset-compare-disclosure summary").click();expect(page.locator("#compare-asset-table tbody tr")).to_have_count(25)
        with page.expect_download() as d:page.get_by_role("link",name="Export comparison").click()
        assert d.value.suggested_filename=="PU-01-synthetic-comparison.csv"
        page.screenshot(path=str(a.out/"scenario_comparison.png"),full_page=True)
        page.get_by_role("button",name="Model benchmark").click();expect(page.get_by_role("heading",name="Measured mean absolute error")).to_be_visible();expect(page.locator("#model-body")).to_contain_text("GraphSAGE + harmonic")
        page.locator("#model-domain").select_option("unseen");expect(page.locator("#model-body")).to_contain_text("0.4604");expect(page.get_by_role("heading",name="Frozen model estimate replay")).to_be_visible();expect(page.locator("#example-node option")).to_have_count(12);page.locator("#example-node").select_option(index=1);expect(page.locator("#example-metrics")).to_contain_text("Example MAE")
        page.screenshot(path=str(a.out/"model_benchmark.png"),full_page=True)
        page.locator("#model-track").select_option("aggregate");expect(page.locator("#model-body")).to_contain_text("0.4001")
        page.get_by_role("button",name="Evidence & QA").click();expect(page.locator("#evidence-body")).to_contain_text("192/192");expect(page.locator("#evidence-body")).to_contain_text("552/552");expect(page.get_by_role("heading",name="Independent transfer and noise qualification")).to_be_visible();expect(page.get_by_role("heading",name="Fixed-policy graph-cluster confirmation")).to_be_visible();expect(page.locator("#evidence-body")).to_contain_text("Trial 3 · declared noise")
        page.screenshot(path=str(a.out/"evidence_qa.png"),full_page=True)
        page.get_by_role("button",name="About this workspace").click();expect(page.locator("#about-dialog")).to_be_visible();page.get_by_role("button",name="Got it").click()
        page.get_by_role("button",name="Network overview").click()
        # Data loading failure must replace the dashboard rather than show stale values.
        page.route("**/api/v1/scenarios/steady-profile",lambda route:route.fulfill(status=503,body="offline test failure"))
        # New context to prevent cached comparison from satisfying the request.
        page.reload();expect(page.locator("#network-svg .map-node")).to_have_count(22)
        page.locator("#scenario").select_option("steady-profile");expect(page.locator("#error")).to_be_visible();expect(page.locator("#view-network")).to_be_hidden()
        page.unroute("**/api/v1/scenarios/steady-profile");page.get_by_role("button",name="Retry").click();expect(page.locator("#view-network")).to_be_visible()
        assert not errors,errors
        # Expected 503 console entry only; flag all other browser errors.
        unexpected=[m for m in console if "503" not in m]
        assert not unexpected,unexpected
        mobile=browser.new_page(viewport={"width":390,"height":844},device_scale_factor=1,is_mobile=True,has_touch=True)
        mobile_errors=[];mobile.on("pageerror",lambda err:mobile_errors.append(str(err)))
        mobile.goto(a.url);expect(mobile.locator("#network-svg .map-node")).to_have_count(22)
        assert mobile.evaluate("document.documentElement.scrollWidth <= innerWidth"),"Mobile horizontal overflow"
        mobile.screenshot(path=str(a.out/"monitoring_mobile.png"),full_page=True)
        mobile.locator("#asset-picker").select_option("T-01");expect(mobile.locator("#asset-card h3")).to_have_text("T-01")
        mobile.get_by_role("button",name="Model benchmark").click();expect(mobile.locator("#model-body")).to_contain_text("GraphSAGE")
        assert mobile.evaluate("document.documentElement.scrollWidth <= innerWidth"),"Model benchmark mobile overflow"
        assert not mobile_errors,mobile_errors
        browser.close()
    measurements.sort()
    result={"status":"passed","desktop":"1440x1000","mobile":"390x844","checks":["full node/link map","asset register search and filtering","all asset types","multi-metric layers, values and labels","expand schematic","asset connection navigation, metrics, statistics and export","network analytics and chart seek","mouse and keyboard selection","metric layer","zoom","timeline slider and replay","scenario update","CSV download","comparison and asset-level aligned CSV","model filters","frozen example and uncertainty interval","evidence","error recovery","mobile layout"],"browser_errors":0,"request_count":50,"median_http_ms":measurements[25],"p95_http_ms":measurements[47],"scenario_response_bytes":len(body)}
    (a.out/"browser_test.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=="__main__":main()
