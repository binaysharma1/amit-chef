#!/usr/bin/env python3
"""Deeper dive: duplicates, non-Indian cuisines, Nepali ingredient patterns."""
import csv
import re
from collections import Counter, defaultdict

INDIAN = "datasets/IndianFoodDatasetCSV.csv"
NEPALI = "datasets/nepali_food_500_dishes.csv"


def parse_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


indian = parse_csv(INDIAN)
nepali = parse_csv(NEPALI)

print("=" * 70)
print("NEPALI DUPLICATES (full detail)")
print("=" * 70)
by_name = defaultdict(list)
for r in nepali:
    by_name[r["Item Name"].strip().lower()].append(r)
dupes = {k: v for k, v in by_name.items() if len(v) > 1}
for name, rows in sorted(dupes.items())[:20]:
    print(f"\n'{name}' x{len(rows)}:")
    for r in rows:
        print(f"   id={r['ID']} cat={r['Category']!r} origin={r['Origin/Context']!r} ing={r['Primary Ingredients']!r} desc={r['Description'][:60]!r}")

print("\n" + "=" * 70)
print("NON-INDIAN CUISINES IN INDIAN CSV (data quality issue)")
print("=" * 70)
c = Counter(r["Cuisine"].strip() for r in indian)
non_indian = {k: v for k, v in c.items() if k.lower() not in ("indian",)}
total_indian_label = c.get("Indian", 0) + c.get("North Indian Recipes", 0) + c.get("South Indian Recipes", 0)
print(f"Rows labeled exactly 'Indian': {c.get('Indian', 0)}")
print(f"Rows labeled regional Indian (North/South/Punjabi/etc.): ~regional")
print(f"\nNon-Indian / foreign cuisine labels ({len(non_indian)}):")
for k, v in sorted(non_indian.items(), key=lambda x: -x[1]):
    print(f"  {k!r}: {v}")
non_indian_rows = sum(non_indian.values())
print(f"\nTotal rows with non-Indian cuisine label: {non_indian_rows} ({100*non_indian_rows/len(indian):.1f}%)")

print("\n" + "=" * 70)
print("INDIA REGIONAL CUISINE LABELS (keep these as 'indian' cuisine)")
print("=" * 70)
indianish = [k for k in c if k.lower() not in ("indian",) and k not in non_indian]
# Actually separate: anything that sounds Indian regional
regional_keywords = ["indian", "north indian", "south indian", "punjabi", "bengali", "maharashtrian", "kerala", "tamil nadu", "karnataka",
                     "rajasthani", "goan", "andhra", "gujarati", "chettinad", "hyderabadi", "kashmiri", "assamese", "odisha", "konkani",
                     "malwani", "parsi", "northeast", "sikkim", "ladakhi"]
regional = {}
foreign = {}
for k, v in c.items():
    kl = k.lower()
    is_regional = any(kw in kl for kw in regional_keywords) or kl == "indian"
    (regional if is_regional else foreign)[k] = v
print(f"Regional/Indian labels: {len(regional)}, rows: {sum(regional.values())}")
print(f"Foreign labels: {len(foreign)}, rows: {sum(foreign.values())}")

print("\n" + "=" * 70)
print("NEPALI INGREDIENT FULL LIST (unique, sorted by freq)")
print("=" * 70)
all_ings = []
for r in nepali:
    all_ings.extend([p.strip() for p in r["Primary Ingredients"].split(",") if p.strip()])
for k, v in Counter(all_ings).most_common():
    print(f"  {v:3d}  {k}")

print("\n" + "=" * 70)
print("HINDI/DEVANAGARI INGREDIENT TOKENS IN INDIAN CSV (mixed language issue)")
print("=" * 70)
hindi_ings = [i for i in set(
    p.strip() for r in indian for p in r["Ingredients"].split(",") if p.strip()
) if re.search(r"[\u0900-\u097f]", i)]
import re
for k in sorted(hindi_ings)[:60]:
    print(f"  {k}")

print("\n" + "=" * 70)
print("INDIC RECIPE NAMES (non-English script) sample")
print("=" * 70)
indic_names = [r["RecipeName"] for r in indian if re.search(r"[\u0900-\u097f]", r["RecipeName"])]
print(f"Count: {len(indic_names)}")
for n in indic_names[:15]:
    print(f"  {n}")
