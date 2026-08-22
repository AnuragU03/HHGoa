import sys, hashlib, collections
sys.path.insert(0,".")
from src.golden_set import split_of, canonical_id, SPLIT_WEIGHTS
from src.pseudo_docs import canonical_id as cid_pseudo

PASS=FAIL=0
def chk(c,l,d=""):
    global PASS,FAIL
    if c: PASS+=1; print(f"  ok   {l}")
    else: FAIL+=1; print(f"  FAIL {l}  {d}")

print("[canonical_id must match pseudo_docs exactly]")
for qid,i in [(1,0),("12345",3),(999999,9)]:
    chk(canonical_id(qid,i)==cid_pseudo(qid,i), f"({qid},{i}) agrees")

print("\n[split assignment is deterministic and language-independent]")
qids=[str(i) for i in range(20000)]
s1=[split_of(q) for q in qids]; s2=[split_of(q) for q in qids]
chk(s1==s2, "deterministic across calls")
c=collections.Counter(s1); n=len(qids)
for name,w in SPLIT_WEIGHTS:
    frac=c[name]/n
    chk(abs(frac-w)<0.02, f"{name} ~{w:.0%} (got {frac:.1%})")

print("\n[same query -> same split regardless of language]")
# simulate the same query_id appearing in 14 language files
qid="778638"
splits={lang: split_of(qid) for lang in "as bn gu hi kn ml mr ne or pa sa ta te ur".split()}
chk(len(set(splits.values()))==1, "one split for all 14 languages", splits)

print("\n[no query_id can land in two splits]")
leak=sum(1 for q in qids if len({split_of(q) for _ in range(5)})>1)
chk(leak==0, "zero leakage over 20k ids")



# ---- two-pass common-query selection ----
print("\n[select_files splits train/validation correctly]")
from src.golden_set import select_files
files = [
    "/x/train/asmtrain.parquet", "/x/train/hintrain.parquet",
    "/x/validation/asmval.parquet", "/x/validation/telval.parquet",
]
v = select_files(files, "validation")
t = select_files(files, "train")
chk(len(v) == 2 and all("val" in f for f in v), "validation -> 2 files", v)
chk(len(t) == 2 and all("train" in f for f in t), "train -> 2 files", t)
chk(len(select_files(files, "all")) == 4, "all -> 4 files")

print("\n[deterministic subsample of the shared id set]")
import hashlib as _h
shared = {str(i) for i in range(50_000)}
def sub(s, limit):
    return set(sorted(s, key=lambda q: _h.blake2b(str(q).encode(), digest_size=8).hexdigest())[:limit])
a, b = sub(shared, 8000), sub(shared, 8000)
chk(a == b, "same sample on re-run (no seed needed)")
chk(len(a) == 8000, "exact size", len(a))
# the subsample must still split ~40/20/40
import collections as _c
cc = _c.Counter(split_of(q) for q in a)
chk(abs(cc["calib"]/8000 - .40) < .03, f"calib ~40% in subsample ({cc['calib']/8000:.1%})")
chk(abs(cc["test"]/8000 - .40) < .03, f"test  ~40% in subsample ({cc['test']/8000:.1%})")

print(f"\n{'='*52}\n  {PASS} passed, {FAIL} failed\n{'='*52}")

sys.exit(1 if FAIL else 0)
