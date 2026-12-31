"""Append only recorded hardening evidence; do not mutate simulation replay."""
import json,hashlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from water_network_ai.benchmark.hardening_evidence import summarize
from water_network_ai.benchmark.rc3_evidence import summarize as confirmatory
data=ROOT/"water_network_ai/webapp/data"
path=data/"research.json";research=json.loads(path.read_text())
research["hardening"]=summarize(ROOT)
research["confirmatory"]=confirmatory(ROOT)
path.write_text(json.dumps(research,allow_nan=False,separators=(",",":"),sort_keys=True)+"\n")
manifest=data/"manifest.json";m=json.loads(manifest.read_text());m["files"]["research.json"]={"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"bytes":path.stat().st_size};manifest.write_text(json.dumps(m,allow_nan=False,separators=(",",":"),sort_keys=True)+"\n")
