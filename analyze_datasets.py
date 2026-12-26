#!/usr/bin/env python3
"""
Analyze the Indian + Nepali recipe datasets:
- row counts, missing values, duplicates
- cuisine/course/diet distributions
- ingredient naming patterns & normalization candidates
- Nepali categories/origins
- edge cases for RAG readiness
"""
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
print("BASIC COUNTS")
print("=" * 70)
print(f"Indian rows (data): {len(indian)}")
print(f"Nepali rows (data): {len(nepali)}")
print(f"Ratio Indian:Nepali = {len(indian)/len(nepali):.1f}:1")

print("\nIndian columns:", list(indian[0].keys()))
print("Nepali columns:", list(nepali[0].keys()))

print("\n" + "=" * 70)
print("MISSING / EMPTY VALUES (Indian)")
print("=" * 70)
for col in indian[0].keys():
    empty = sum(1 for r in indian if not r.get(col, "").strip())
    if empty:
        print(f"  {col}: {empty} empty ({100*empty/len(indian):.1f}%)")

print("\n" + "=" * 70)
print("MISSING / EMPTY VALUES (Nepali)")
print("=" * 70)
for col in nepali[0].keys():
    empty = sum(1 for r in nepali if not r.get(col, "").strip())
    if empty:
        print(f"  {col}: {empty} empty ({100*empty/len(nepali):.1f}%)")

print("\n" + "=" * 70)
print("DUPLICATES")
print("=" * 70)
indian_names = [r["RecipeName"].strip().lower() for r in indian]
indian_dupes = [n for n, c in Counter(indian_names).items() if c > 1]
print(f"Indian duplicate RecipeNames: {len(indian_dupes)}")
if indian_dupes:
    print("  sample:", indian_dupes[:10])

nepali_names = [r["Item Name"].strip().lower() for r in nepali]
nepali_dupes = [n for n, c in Counter(nepali_names).items() if c > 1]
print(f"Nepali duplicate Item Names: {len(nepali_dupes)}")
if nepali_dupes:
    print("  sample:", nepali_dupes[:10])

print("\n" + "=" * 70)
print("INDIAN CATEGORY DISTRIBUTIONS")
print("=" * 70)
for col in ["Cuisine", "Course", "Diet"]:
    c = Counter(r.get(col, "").strip() for r in indian)
    print(f"\n-- {col} ({len(c)} distinct) --")
    for k, v in c.most_common(20):
        print(f"  {k!r}: {v}")

print("\n" + "=" * 70)
print("NEPALI CATEGORY / ORIGIN DISTRIBUTIONS")
print("=" * 70)
for col in ["Category", "Origin/Context"]:
    c = Counter(r.get(col, "").strip() for r in nepali)
    print(f"\n-- {col} ({len(c)} distinct) --")
    for k, v in c.most_common(25):
        print(f"  {k!r}: {v}")

print("\n" + "=" * 70)
print("INGREDIENT ANALYSIS (Indian)")
print("=" * 70)
# Split Indian ingredients on comma (careful: ingredients contain commas inside parens sometimes, but CSV already splits fields)
all_indian_ings = []
for r in indian:
    raw = r.get("Ingredients", "")
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    all_indian_ings.extend(parts)
print(f"Total Indian ingredient tokens (split by comma): {len(all_indian_ings)}")
print(f"Unique Indian ingredient tokens: {len(set(all_indian_ings))}")

print("\nTop 40 Indian ingredient tokens:")
for k, v in Counter(all_indian_ings).most_common(40):
    print(f"  {v:5d}  {k}")

print("\n" + "=" * 70)
print("INGREDIENT ANALYSIS (Nepali)")
print("=" * 70)
all_nepali_ings = []
for r in nepali:
    raw = r.get("Primary Ingredients", "")
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    all_nepali_ings.extend(parts)
print(f"Total Nepali ingredient tokens: {len(all_nepali_ings)}")
print(f"Unique Nepali ingredient tokens: {len(set(all_nepali_ings))}")
print("\nTop 40 Nepali ingredient tokens:")
for k, v in Counter(all_nepali_ings).most_common(40):
    print(f"  {v:5d}  {k}")

print("\n" + "=" * 70)
print("SAMPLE ROWS")
print("=" * 70)
print("\n--- Indian sample ---")
for r in indian[:3]:
    print(r["RecipeName"], "|", r["Cuisine"], "|", r["Course"], "|", r["Diet"])
    print("  ING:", r["Ingredients"][:160])
print("\n--- Nepali sample ---")
for r in nepali[:5]:
    print(r["Item Name"], "|", r["Category"], "|", r["Origin/Context"])
    print("  ING:", r["Primary Ingredients"])
    print("  DESC:", r["Description"][:120])
