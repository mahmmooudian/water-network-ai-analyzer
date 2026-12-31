"""Actual workbench renderer stress test with fabricated UI-only fixtures.
No hydraulic solver data, actual network, telemetry or controls.
"""
import argparse,csv,json,math,os,sys,tempfile,time
from pathlib import Path
from statistics import median
from playwright.sync_api import sync_playwright,expect
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from water_network_ai.webapp.api import PACKAGE,load_store

def fixture(n):
    cols=math.ceil(math.sqrt(n*1.65));rows=math.ceil(n/cols)
    nodes=[{"id":f"J-{i+1:04d}","kind":"junction","name":f"Fabricated display asset {i+1}","x":30+840*(i%cols)/max(1,cols-1),"y":22+465*(i//cols)/max(1,rows-1),"elevation_m":0.} for i in range(n)]
    # A deterministic artificial display mesh; not a hydraulic diagram or field topology.
    edge_pairs=[(i,i+1) for i in range(n-1)]+[(i,i+cols) for i in range(0,n-cols,2)]
    links=[{"id":f"P-{i+1:04d}","kind":"pipe","name":f"Fabricated display link {i+1}","source":nodes[a]["id"],"target":nodes[b]["id"]} for i,(a,b) in enumerate(edge_pairs)]
    times=list(range(25))
    pressure=[[round(40+4*math.sin(i*.09+t*.23),3) for i in range(n)] for t in times]
    return {"id":"day-profile","title":"Fabricated UI scale fixture","description":"No simulation or hydraulic truth; browser workload only","times_h":times,"nodes":nodes,"links":links,
            "pressure_m":pressure,"head_m":pressure,"demand_lps":[[1.]*n for t in times],"flow_lps":[[1.]*len(links) for t in times],"link_status":[[1]*len(links) for t in times],
            "evidence_status":"UNVERIFIED_SIMULATION","simulator":"Fabricated display workload (no solver)","scope":"UI load fixture, not hydraulic evidence","quality":{"complete":True,"converged":False,"warnings":0,"snapshot_count":25,"finite_values":25*(3*n+2*len(links))},"units":{"pressure":"m","head":"m","demand":"L/s","flow":"L/s","time":"h"}}

def build(path,n):
    store=load_store();f=fixture(n);data={"/api/v1/catalog":store.catalog.model_dump(),"/api/v1/research":store.research.model_dump(),"/api/v1/scenarios/day-profile":f}
    data["/api/v1/catalog"]["scenarios"][0].update(nodes=n,links=len(f["links"]),title="Fabricated UI scale fixture")
    html=(PACKAGE/"static/index.html").read_text().replace('<link rel="stylesheet" href="/static/app.css">','<style>'+(PACKAGE/"static/app.css").read_text()+'</style>').replace('<script src="/static/app.js" defer></script>','')
    payload="window.WATER_PREVIEW="+json.dumps(data,separators=(",",":"),allow_nan=False).replace("<","\\u003c")+";"
    html=html.replace("</body>","<script>"+payload+(PACKAGE/"static/app.js").read_text()+"</script></body>")
    path.write_text(html);return f

def quantile(xs,p):
    return sorted(xs)[math.ceil(p*len(xs))-1]

def main():
    a=argparse.ArgumentParser();a.add_argument("--out",required=True,type=Path);opts=a.parse_args();opts.out.mkdir(parents=True,exist_ok=True)
    results=[]
    with tempfile.TemporaryDirectory(prefix="ui-scale-") as temp,sync_playwright() as p:
        browser=p.chromium.launch(headless=True,executable_path=os.environ.get("CHROMIUM_BIN") or None,args=["--no-sandbox","--disable-dev-shm-usage","--disable-gpu"])
        for n in (100,500,1000):
            f=build(Path(temp)/f"scale-{n}.html",n);links=len(f["links"]);total=n+links
            page=browser.new_page(viewport={"width":1440,"height":1000},accept_downloads=True);errors=[];requests=[]
            page.on("pageerror",lambda e:errors.append(str(e)));page.on("request",lambda r:requests.append(r.url) if r.url.startswith(("http:","https:")) else None)
            start=time.perf_counter();page.goto((Path(temp)/f"scale-{n}.html").as_uri());expect(page.locator("#network-svg .map-node")).to_have_count(n,timeout=60000);startup=(time.perf_counter()-start)*1000
            expect(page.locator("#network-svg .map-edge")).to_have_count(links);expect(page.locator("#kpi-assets")).to_have_text(str(total));expect(page.locator("#map-asset-count")).to_contain_text(str(total));expect(page.locator("#kpi-integrity")).to_have_text("Incomplete");expect(page.locator("#inspector-source")).to_contain_text("Fabricated display workload")
            # Test the full renderer, not a stripped mock. Suppress labels for a dense plan via normal user control.
            page.locator("#map-labels").uncheck();page.locator("#asset-register summary").click()
            expect(page.locator("#register-body tbody tr")).to_have_count(100)
            page.locator("#register-next").click();expect(page.locator("#register-page-label")).to_contain_text("101–")
            page.locator("#register-search").fill(f"J-{n:04d}");expect(page.locator("#register-body tbody tr")).to_have_count(1)
            page.get_by_role("button",name=f"Inspect J-{n:04d}").click();expect(page.locator("#asset-card h3")).to_have_text(f"J-{n:04d}")
            page.locator("#register-search").fill("");expect(page.locator("#register-body tbody tr")).to_have_count(100)
            # Time full replay steps with register open and live pagination, after browser animation frames.
            values=page.evaluate("""async()=>{const times=[];const slider=document.querySelector("#timeline-slider");for(let i=1;i<=13;i++){
               const start=performance.now();slider.value=String(i);slider.dispatchEvent(new Event("input",{bubbles:true}));await new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)));if(i>1)times.push(performance.now()-start)
             }return times}""")
            expect(page.locator("#hour-label")).to_have_text("13:00")
            page.locator("#theme-select").select_option("dark");expect(page.locator("html")).to_have_attribute("data-theme","dark")
            page.locator("#asset-register summary").click();page.evaluate("window.scrollTo(0,0)")
            if n==1000:page.screenshot(path=str(opts.out/"ui_scale_1000.png"),full_page=False)
            with page.expect_download(timeout=60000) as info:page.get_by_role("link",name="Export CSV").click()
            path=Path(temp)/"download.csv";info.value.save_as(path)
            with path.open(newline="") as file:count=sum(1 for _ in csv.reader(file))-1
            assert count==25*total,(count,total)
            assert not errors,errors;assert not requests,requests
            results.append(dict(nodes=n,links=links,assets=total,snapshots=25,startup_ms=startup,replay_median_ms=median(values),replay_p95_ms=quantile(values,.95),repetitions=len(values),csv_rows=count,register_page_size=100,browser_errors=0,http_requests=0))
            page.close()
        browser.close()
    result={"status":"passed","scope":"Actual Workbench renderer stress fixtures, fabricated UI values, no hydraulic/field truth","desktop":"1440x1000","samples":results,"measurements":"Wall-clock navigation to map then replay input through two animation frames with paginated register open; CPU Chromium; no production throughput guarantee."}
    (opts.out/"ui_scale_test.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=="__main__":main()
