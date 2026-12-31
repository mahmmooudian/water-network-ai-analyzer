from pathlib import Path
import argparse,json
from .fetch import fetch_sources
from .prepare import prepare
from .evaluate import compare

def main():
    p=argparse.ArgumentParser(description="Public aggregate pressure benchmark (offline research)")
    p.add_argument("action",choices=["fetch","prepare","evaluate"])
    p.add_argument("--protocol",type=Path,default=Path("protocol/phase2.json"))
    p.add_argument("--sources",type=Path,default=Path("protocol/phase2_sources.json"))
    p.add_argument("--raw",type=Path,default=Path("data/benchmark_raw"))
    p.add_argument("--prepared",type=Path,default=Path("benchmarks/phase2"))
    p.add_argument("--results",type=Path,default=Path("results/phase2"))
    a=p.parse_args()
    if a.action=="fetch":fetch_sources(a.sources,a.raw);return
    if a.action=="prepare":result=prepare(a.raw,a.prepared,a.protocol,a.sources)
    else:result=compare(a.prepared,a.protocol,a.results)
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
