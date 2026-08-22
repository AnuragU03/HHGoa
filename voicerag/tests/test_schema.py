"""Test against the EXACT MSMARCO-XI layout confirmed from the real file."""
import sys, json, tempfile, pathlib
sys.path.insert(0, ".")
from src.schema_utils import iter_passages, norm_lang, detect_layout

PASS=FAIL=0
def chk(c,l,d=""):
    global PASS,FAIL
    if c: PASS+=1; print(f"  ok   {l}")
    else: FAIL+=1; print(f"  FAIL {l}  {d}")

# ---- the real structure ----
row = {
    "English_passages":    ["The Mars orbiter reached Mars in 2006.",
                            "It carries six science instruments.",
                            "The craft studies the surface."],
    "Translated_passages": ["मंगल ऑर्बिटर 2006 में मंगल पर पहुंचा।",
                            "यह छह वैज्ञानिक उपकरण ले जाता है।",
                            "यह यान सतह का अध्ययन करता है।"],
    "is_selected":         [0, 1, 0],
}
print("[layout detection]")
chk(detect_layout(row)=="struct_of_lists", "struct_of_lists detected", detect_layout(row))

print("\n[iter_passages — struct of parallel lists]")
got = list(iter_passages(row, "Translated_passages", "English_passages", "is_selected", None))
chk(len(got)==3, "yields 3 passages", len(got))
chk(got[0][0]==0 and got[2][0]==2, "indices 0..2", [g[0] for g in got])
chk(got[1][3]==1, "is_selected aligned positionally", [g[3] for g in got])
chk("मंगल" in got[0][1], "text = translated", got[0][1][:30])
chk("Mars" in got[0][2], "text_en = English", got[0][2][:30])
chk(all(g[4] is None for g in got), "url None (dataset has no url)")

print("\n[ragged lists don't crash]")
ragged = {"Translated_passages":["a","b","c"], "English_passages":["x"], "is_selected":[1]}
g = list(iter_passages(ragged,"Translated_passages","English_passages","is_selected",None))
chk(len(g)==3 and g[1][2] is None and g[2][3]==0, "short lists pad with None/0", g)

print("\n[layout B still works]")
lob = [{"passage_text":"hello world","Eng_passage_text":"hello world","is_selected":1}]
g = list(iter_passages(lob,"passage_text","Eng_passage_text","is_selected",None))
chk(len(g)==1 and g[0][3]==1, "list_of_structs unchanged", g)

print("\n[language normalisation — every code in the real file]")
real = {"asm_Beng":"as","ben_Beng":"bn","guj_Gujr":"gu","hin_Deva":"hi","kan_Knda":"kn",
        "mal_Mlym":"ml","mar_Deva":"mr","npi_Deva":"ne","ory_Orya":"or","pan_Guru":"pa",
        "san_Deva":"sa","tam_Taml":"ta","tel_Telu":"te","urd_Arab":"ur"}
bad=[(k,norm_lang(k),v) for k,v in real.items() if norm_lang(k)!=v]
chk(not bad, f"all 14 codes map correctly", bad)

print("\n[schema resolver picks the right fields]")
import importlib.util
spec=importlib.util.spec_from_file_location("insp","scripts/02_inspect_schema.py")
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
pm=m.resolve_exact(m.PASSAGE_CANDIDATES, set(row))
chk(pm["text"]=="Translated_passages", "text -> Translated_passages", pm["text"])
chk(pm["text_en"]=="English_passages", "text_en -> English_passages", pm["text_en"])
chk(pm["is_selected"]=="is_selected", "is_selected ok")
chk(pm["url"] is None, "url correctly absent")

print("\n[sample_values handles List(String)]")
vals=m.sample_values([row],"Translated_passages")
chk(len(vals)==3, "flattens the list", len(vals))
t,e,st=m.heuristic_text_fields([row], set(row), set())
chk("English_passages" in st and st["English_passages"]["mean_words"]>0, "stats computed", st.get("English_passages"))

print(f"\n{'='*56}\n  {PASS} passed, {FAIL} failed\n{'='*56}")
sys.exit(1 if FAIL else 0)
