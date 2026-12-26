#!/usr/bin/env python3
"""
Dataset-only QA demonstration; this does not exercise the runtime query layer.
Simulates the three problem scenarios:
 1. Generic ingredient query -> balanced retrieval (2 Nepali + 2 Indian)
 2. Synonym overlap           -> besar/haldi/turmeric all match
 3. Nepali-specific cue       -> bias to Nepali cuisine
"""
import json, re
from collections import Counter

REC = [json.loads(l) for l in open("datasets/prepared/normalized_recipes.jsonl", encoding="utf-8")]

# ---- load synonym lookup ----
SYN = json.load(open("datasets/ingredient_synonyms.json", encoding="utf-8"))
LOOKUP = {}
for e in SYN["entries"]:
    for v in e["variants"]:
        LOOKUP[v.strip().lower()] = e["canonical"]

def norm_q(ings):
    return [LOOKUP.get(i.strip().lower(), i.strip().lower()) for i in ings if i.strip()]

def has_all(rec, q_ings):
    return set(q_ings).issubset(set(rec["normalized_ingredients"]))

print("="*70)
print("SCENARIO 1: Generic ingredient query 'potato, tomato, onion'")
print("Balanced retrieval: top 2 Nepali + top 2 Indian")
print("="*70)
q = norm_q(["potato", "tomato", "onion"])
indian = [r for r in REC if r["cuisine"]=="indian" and has_all(r, q)]
nepali = [r for r in REC if r["cuisine"]=="nepali" and has_all(r, q)]
print(f"Query canonicals: {q}")
print(f"Indian matches (all 3): {len(indian)} -> top 2:")
for r in indian[:2]:
    print(f"   - {r['name']} [{r['region']}] norm={r['normalized_ingredients']}")
print(f"Nepali matches (all 3): {len(nepali)} -> top 2:")
for r in nepali[:2]:
    print(f"   - {r['name']} [{r['region']}] norm={r['normalized_ingredients']}")
print(f"=> Returned {min(2,len(indian))+min(2,len(nepali))} dishes, balanced across cuisines.\n")

print("="*70)
print("SCENARIO 2: Synonym overlap 'turmeric' / 'besar' / 'haldi' / 'हल्दी'")
print("="*70)
for token in ["turmeric", "haldi", "besar", "हल्दी", "adrak", "lasun", "jimbu", "timur"]:
    canon = LOOKUP.get(token, token)
    hits = [r for r in REC if canon in r["normalized_ingredients"]]
    cuis = Counter(r["cuisine"] for r in hits)
    print(f"  {token!r:12} -> canonical {canon!r:16} | {len(hits):4d} dishes | {dict(cuis)}")

print("\n" + "="*70)
print("SCENARIO 3: Nepali-specific cue 'jimbu' / 'timur' -> Nepali bias")
print("="*70)
for token in ["jimbu", "timur"]:
    canon = LOOKUP[token]
    nep = [r for r in REC if r["cuisine"]=="nepali" and canon in r["normalized_ingredients"]]
    ind = [r for r in REC if r["cuisine"]=="indian" and canon in r["normalized_ingredients"]]
    print(f"  {token}: Nepali dishes={len(nep)}, Indian dishes={len(ind)}")
    for r in nep[:3]:
        print(f"     Nepali: {r['name']} [{r['region']}]")

print("\n" + "="*70)
print("QUALITY FLAGS SUMMARY")
print("="*70)
from collections import Counter
issues = Counter()
for r in REC:
    for i in r["quality_issues"]:
        issues[i]+=1
print(dict(issues))
print("\nSample foreign-tagged (excludable):")
for r in REC:
    if r["cuisine"]=="foreign":
        print(f"   - {r['name']} [{r['region']}]")
        break
print("\nSample Nepali record (instructions_en = description):")
for r in REC:
    if r["cuisine"]=="nepali" and r["name"].lower()=="dal":
        print(json.dumps(r, ensure_ascii=False, indent=1)[:900])
        break

print("\nDataset demo complete (production retrieval is not tested here).")
