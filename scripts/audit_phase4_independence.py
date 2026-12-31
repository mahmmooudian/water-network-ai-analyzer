"""Audit independent generated test scenarios before evaluating the fresh suite."""
from pathlib import Path
from water_network_ai.benchmark.phase4 import make_case,case_fingerprint
from water_network_ai.benchmark.manifests import read_json,write_json
ROOT=Path(__file__).resolve().parents[1]
def check(name):
    p=read_json(ROOT/"protocol"/name)
    cases=[make_case(f,i,p) for f in p["case_families"] for i in range(p["cases_per_family"])]
    config={case_fingerprint(c) for c in cases}
    seeds={p["seed"]+1000*j+i for j in range(len(p["case_families"])) for i in range(p["cases_per_family"])}
    return config,seeds
a,sa=check("phase4_remediated.json");b,sb=check("phase4_fresh.json");c,sc=check("phase4_fresh_overlap.json")
result={"original_unique_configurations":len(a),"fresh_unique_configurations":len(b),"fresh_seed_intersection":len(sa&sb),"fresh_config_intersection":len(a&b),"adjacent_seed_trial_intersection":len(sa&sc),"adjacent_config_trial_intersection":len(a&c),"note":"Adjacent-seed trial excluded from independent confirmation. Audit was performed before corrected fresh solver evaluation."}
assert len(a)==len(b)==48 and not (a&b) and not (sa&sb)
write_json(ROOT/"results/phase4/independence_audit.json",result);print(result)
