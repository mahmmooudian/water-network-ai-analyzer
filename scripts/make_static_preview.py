"""Build a single-file standalone preview from the same validated app assets."""
import argparse
import json
from pathlib import Path
from water_network_ai.webapp.api import PACKAGE,load_store
ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output",type=Path,default=ROOT/"preview/Water_Network_AI_Monitoring_Preview.html")
OUT=parser.parse_args().output
store=load_store()
data={"/api/v1/catalog":store.catalog.model_dump(),"/api/v1/research":store.research.model_dump()}
for k,v in store.scenarios.items():data["/api/v1/scenarios/"+k]=v.model_dump()
html=(PACKAGE/"static/index.html").read_text().replace('<link rel="stylesheet" href="/static/app.css">','<style>'+(PACKAGE/"static/app.css").read_text()+'</style>')
# Escape '<' in embedded JSON so no embedded text can terminate a script tag.
code="window.WATER_PREVIEW="+json.dumps(data,allow_nan=False,separators=(",",":")).replace("<","\\u003c")+";"
js=(PACKAGE/"static/app.js").read_text()
html=html.replace('<script src="/static/app.js" defer></script>','')
html=html.replace("</body>","<script>"+code+js+"</script></body>")
OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(html);print(OUT,OUT.stat().st_size)
