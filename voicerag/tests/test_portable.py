"""Prove a report written on one host resolves on the other."""
import json, sys, tempfile, pathlib
sys.path.insert(0, ".")
from src.schema_utils import resolve_files, load_report

PASS=FAIL=0
def chk(c,l,d=""):
    global PASS,FAIL
    if c: PASS+=1; print(f"  ok   {l}")
    else: FAIL+=1; print(f"  FAIL {l}  {d}")

tmp = pathlib.Path(tempfile.mkdtemp())
root = tmp / "workspace" / "carbine" / "anurag" / "voicerag_data"
hub = root / "hf_cache" / "hub" / "datasets--ai4bharat--MSMARCO-XI" / "snapshots" / "abc" / "validation"
hub.mkdir(parents=True)
for n in ("hinval.parquet", "tamval.parquet"):
    (hub / n).write_text("x")

# a report written on kls-headnode: absolute paths under /home/dgx-i-carbine
headnode = "/home/dgx-i-carbine/carbine/anurag/voicerag_data"
rep_abs = {"files": [f"{headnode}/hf_cache/hub/datasets--ai4bharat--MSMARCO-XI/snapshots/abc/validation/{n}"
                     for n in ("hinval.parquet","tamval.parquet")]}

print("[report from the OTHER host]")
found, missing = resolve_files(rep_abs, root)
chk(len(found) == 2, "both files rebased onto the current root", (len(found), missing))
chk(all(p.exists() for p in found), "resolved paths actually exist")

print("\n[relative paths (what new runs write)]")
rep_rel = {"files": ["hf_cache/hub/datasets--ai4bharat--MSMARCO-XI/snapshots/abc/validation/hinval.parquet"]}
found, missing = resolve_files(rep_rel, root)
chk(len(found) == 1 and not missing, "relative form resolves", (found, missing))

print("\n[genuinely missing files are reported, not hidden]")
rep_bad = {"files": ["/nowhere/hf_cache/nope.parquet"]}
found, missing = resolve_files(rep_bad, root)
chk(found == [] and len(missing) == 1, "unresolvable reported", (found, missing))

print("\n[load_report fails loudly when nothing resolves]")
(root / "data").mkdir(parents=True)
(root / "data" / "schema_report.json").write_text(json.dumps(rep_bad))
try:
    load_report(root); chk(False, "should have raised")
except SystemExit as e:
    chk("None of the" in str(e), "clear message naming the cause")
    chk("02_inspect_schema" in str(e), "tells you how to fix it")

print("\n[load_report succeeds on a cross-host report]")
(root / "data" / "schema_report.json").write_text(json.dumps(rep_abs))
rep = load_report(root)
chk(len(rep["files"]) == 2, "rebased and returned", rep["files"])
chk(all(pathlib.Path(f).exists() for f in rep["files"]), "all usable")

import shutil; shutil.rmtree(tmp)
print(f"\n{'='*52}\n  {PASS} passed, {FAIL} failed\n{'='*52}")
sys.exit(1 if FAIL else 0)
