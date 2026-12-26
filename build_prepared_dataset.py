#!/usr/bin/env python3
"""
Build the unified, normalized RAG dataset for the Nepali + Indian AI Chef.

Reads:
  datasets/IndianFoodDatasetCSV.csv   (6,871 dishes)
  datasets/nepali_food_500_dishes.csv (500 dishes)
  datasets/ingredient_synonyms.json   (synonym dictionary)

Writes:
  datasets/prepared/normalized_recipes.jsonl   (one JSON per recipe, RAG-ready)
  datasets/prepared/build_stats.json           (counts + quality report)

Key transformations:
  * cuisine metadata column (indian / nepali / foreign)  <- for balanced retrieval
  * normalized_ingredients array on every row            <- synonym-collapsed
  * raw_ingredients_list preserved                       <- for reference
  * quality_issues flags                                 <- empty ingredients, dup names, foreign cuisine
  * region / course / diet / times preserved
"""
import csv
import json
import re
from collections import Counter, defaultdict

INDIAN_CSV = "datasets/IndianFoodDatasetCSV.csv"
NEPALI_CSV = "datasets/nepali_food_500_dishes.csv"
SYNONYMS_JSON = "datasets/ingredient_synonyms.json"
OUT_DIR = "datasets/prepared"

# ---------------------------------------------------------------------------
# 1. Load synonym dictionary -> flat lookup (variant.lower() -> canonical)
# ---------------------------------------------------------------------------
with open(SYNONYMS_JSON, encoding="utf-8") as f:
    SYN = json.load(f)

LOOKUP = {}
for entry in SYN["entries"]:
    canon = entry["canonical"]
    for v in entry["variants"]:
        LOOKUP[v.strip().lower()] = canon

# ---------------------------------------------------------------------------
# 2. Cuisine classification rules
# ---------------------------------------------------------------------------
INDIAN_KEYWORDS = [
    "indian", "north indian", "south indian", "punjabi", "bengali",
    "maharashtrian", "kerala", "tamil nadu", "karnataka", "rajasthani",
    "goan", "andhra", "gujarati", "chettinad", "kashmiri", "assamese",
    "odisha", "konkani", "malwani", "parsi", "northeast", "sikkim", "ladakhi",
    "hyderabadi", "awadhi", "mughlai", "mangalorean", "sindhi", "bihari",
    "himachal", "uttarakhand", "uttar pradesh", "haryana", "jharkhand",
    "coorg", "coastal karnataka", "north karnataka", "south karnataka",
    "lucknowi", "malabar", "malvani", "udupi", "north east india", "pahari",
    "garhwali", "kumaon", "telangana", "rayalaseema", "konkan",
]


def classify_cuisine(label):
    """Return (cuisine, confidence_reason). cuisine in {indian, nepali, foreign}."""
    if not label:
        return "foreign", "empty-label"
    lab = label.strip().lower().replace("\ufeff", "")
    if lab == "nepalese":
        return "nepali", "nepalese-label-in-indian-csv"
    if "indo chinese" in lab:
        return "indian", "indo-chinese-is-indian-fusion"
    for kw in INDIAN_KEYWORDS:
        if kw in lab:
            return "indian", f"regional-indian:{kw}"
    return "foreign", "foreign-cuisine"


# ---------------------------------------------------------------------------
# 3. Ingredient normalization
# ---------------------------------------------------------------------------
FRACTIONS = {"¼": "1/4", "½": "1/2", "¾": "3/4", "⅓": "1/3", "⅔": "2/3"}
UNIT_TOKENS = {
    "teaspoon", "teaspoons", "tsp", "tablespoon", "tablespoons", "tbsp",
    "cup", "cups", "c", "inch", "inches", "sprig", "sprigs", "pinch", "pinches",
    "piece", "pieces", "clove", "cloves", "pod", "pods", "stick", "sticks",
    "number", "numbers", "nos", "bunch", "bunches", "stalk", "stalks",
    "g", "kg", "kilogram", "kilograms", "ml", "milliliter",
    "milliliters", "liter", "liters", "l", "oz", "ounce", "ounces", "lb",
    "pound", "pounds", "medium", "large", "small", "whole", "few", "some",
}
QTY_LEAD = re.compile(r"^[\d\s]+(?:½|¼|¾|⅓|⅔)?[\d\s]*(?:\-|\d)*\s*")
PREP_TRAIL = [
    "finely chopped", "thinly sliced", "finely sliced", "chopped", "sliced",
    "grated", "deseeded", "de-seeded", "deseed", "de seed", "boiled", "raw",
    "dried", "fresh", "minced", "crushed", "cubed", "paste", "cooked",
    "roasted", "fried", "soaked", "softened", "melted",
]
SUFFIX_JUNK = [" - to taste", " – to taste", "to taste", " - as required",
               " – as required", "as required", "as needed", " - or to taste",
               " - per taste"]


def strip_fractions(s):
    for k, v in FRACTIONS.items():
        s = s.replace(k, v)
    return s


def strip_leading_quantity(tokens):
    """Pop leading quantity + unit tokens."""
    i = 0
    while i < len(tokens):
        t = tokens[i]
        tl = t.lower().strip(".,")
        # numeric / fraction / range token
        if re.match(r"^[\d\s\-/¼½¾⅓⅔]+$", tl) or tl in ("to", "or", "a", "an", "and"):
            i += 1
            continue
        # unit token -> pop it too
        if tl in UNIT_TOKENS:
            i += 1
            continue
        break
    return tokens[i:]


def normalize_ingredient(raw):
    """
    Turn one raw ingredient string into canonical normalized name(s).
    Returns (canonicals_list, core_name, any_matched_bool, hints).
    A single raw segment can yield multiple canonicals (e.g. "Potato & Timur"
    -> ["potato", "timur"]) so Nepali "&" / "/" compounds are fully captured.
    """
    if not raw or not raw.strip():
        return [], "", False, []
    s = raw.strip().lower()
    s = strip_fractions(s)
    s = s.replace("\u00a0", " ").replace("\u2013", "-").replace("\u2014", "-")
    # extract parenthetical hints (e.g. (Haldi), (Jeera)) before removing them
    hints = re.findall(r"\(([^)]*)\)", s)
    s = re.sub(r"\([^)]*\)", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    # normalize compound separators (& / -) into spaces, then take the part
    # before a dash (dash usually introduces a prep note like "deseeded")
    s = s.replace("&", " ").replace("/", " ")
    # split on dash separators, keep the ingredient name (first segment)
    first = re.split(r"\s*[-–]\s*", s, maxsplit=1)[0].strip()
    tokens = first.split()
    tokens = strip_leading_quantity(tokens)
    core = " ".join(tokens).strip()
    # strip trailing English prep words
    for prep in PREP_TRAIL:
        if core.endswith(prep):
            core = core[: -len(prep)].strip()
    core = re.sub(r"\s+", " ", core).strip(" -,").strip()

    canonicals = []
    if core:
        # 1) full-core direct lookup
        if core in LOOKUP:
            canonicals = [LOOKUP[core]]
        else:
            # 2) collect canonicals for every token that is in the lookup
            seen = set()
            for tok in core.split():
                if tok in LOOKUP and LOOKUP[tok] not in seen:
                    canonicals.append(LOOKUP[tok])
                    seen.add(LOOKUP[tok])
            # 3) contains-match with longest-variant preference on the full core
            if not canonicals:
                best = None
                best_len = -1
                core_spaced = " " + core + " "
                for v, c in LOOKUP.items():
                    vw = (v or "").strip()
                    if not vw or len(vw) <= best_len:
                        continue
                    vs = " " + vw + " "
                    if vs in core_spaced or core_spaced in vs:
                        best = c
                        best_len = len(vw)
                if best:
                    canonicals = [best]
    any_matched = len(canonicals) > 0
    if not canonicals and core:
        canonicals = [core]  # fallback: keep cleaned core as-is
    return canonicals, core, any_matched, hints


def normalize_ingredient_list(raw_string):
    """Normalize a full comma-separated ingredient string."""
    if not raw_string:
        return [], [], [], []
    parts = [p.strip() for p in raw_string.split(",") if p.strip()]
    normals, cores, matched_flags = [], [], []
    all_hints = []
    for p in parts:
        canons, core, matched, hints = normalize_ingredient(p)
        normals.extend(canons)
        cores.append(core)
        matched_flags.append(matched)
        all_hints.extend(hints)
    # deduplicate canonicals preserving order
    seen = set()
    deduped = []
    for c in normals:
        if c and c not in seen:
            seen.add(c)
            deduped.append(c)
    return deduped, cores, matched_flags, all_hints


# ---------------------------------------------------------------------------
# 4. Text cleaning helpers
# ---------------------------------------------------------------------------
def clean_text(s):
    if s is None:
        return None
    s = str(s)
    s = s.replace("\u00a0", " ").replace("\ufeff", "")
    s = re.sub(r"\s+", " ", s).strip()
    return s or None


def to_int(v):
    if v is None:
        return None
    v = str(v).strip()
    if v == "":
        return None
    try:
        return int(float(v))
    except ValueError:
        m = re.search(r"\d+", v)
        return int(m.group()) if m else None


# ---------------------------------------------------------------------------
# 5. Parse + build records
# ---------------------------------------------------------------------------
def parse_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def build_indian_record(idx, r):
    issues = []
    name = clean_text(r.get("RecipeName")) or ""
    raw_ings = clean_text(r.get("Ingredients"))
    if not raw_ings:
        issues.append("empty_ingredients")
    normals, cores, matched_flags, hints = normalize_ingredient_list(raw_ings or "")
    matched_count = sum(1 for m in matched_flags if m)
    total_count = len([c for c in cores if c])
    match_rate = (matched_count / total_count) if total_count else 0.0
    if match_rate < 0.5 and total_count > 0:
        issues.append("low_ingredient_match_rate")
    cuisine, reason = classify_cuisine(clean_text(r.get("Cuisine")))
    if cuisine == "foreign":
        issues.append("foreign_cuisine_label")
    # detect Devanagari/Hindi script name -> mixed language
    script = "mixed" if re.search(r"[\u0900-\u097f]", name or "") else "en"
    rec = {
        "id": f"ind_{idx+1:05d}",
        "source": "indian_csv",
        "source_row": idx + 1,
        "cuisine": cuisine,
        "region": clean_text(r.get("Cuisine")),
        "name": name,
        "name_en": clean_text(r.get("TranslatedRecipeName")) or name,
        "script": script,
        "course": clean_text(r.get("Course")),
        "diet": clean_text(r.get("Diet")),
        "category": clean_text(r.get("Course")),
        "prep_time_mins": to_int(r.get("PrepTimeInMins")),
        "cook_time_mins": to_int(r.get("CookTimeInMins")),
        "total_time_mins": to_int(r.get("TotalTimeInMins")),
        "servings": to_int(r.get("Servings")),
        "raw_ingredients": raw_ings,
        "raw_ingredients_list": cores,
        "normalized_ingredients": normals,
        "normalized_ingredient_match_rate": round(match_rate, 3),
        "instructions": clean_text(r.get("Instructions")),
        "instructions_en": clean_text(r.get("TranslatedInstructions")) or clean_text(r.get("Instructions")),
        "url": clean_text(r.get("URL")),
        "language": script,
        "quality_issues": issues,
        "cuisine_classification_reason": reason,
    }
    return rec


def build_nepali_record(idx, r):
    issues = []
    name = clean_text(r.get("Item Name")) or ""
    raw_ings = clean_text(r.get("Primary Ingredients"))
    normals, cores, matched_flags, hints = normalize_ingredient_list(raw_ings or "")
    matched_count = sum(1 for m in matched_flags if m)
    total_count = len([c for c in cores if c])
    match_rate = (matched_count / total_count) if total_count else 0.0
    # Nepali ingredients are intentionally generic -> expect low match rate; flag only if 0 matched
    if total_count > 0 and matched_count == 0:
        issues.append("no_ingredient_match_generic_nepali_ingredients")
    desc = clean_text(r.get("Description"))
    rec = {
        "id": f"nep_{idx+1:05d}",
        "source": "nepali_csv",
        "source_row": idx + 1,
        "original_id": clean_text(r.get("ID")),
        "cuisine": "nepali",
        "region": clean_text(r.get("Origin/Context")),
        "name": name,
        "name_en": name,
        "script": "en",
        "course": clean_text(r.get("Category")),
        "diet": None,
        "category": clean_text(r.get("Category")),
        "prep_time_mins": None,
        "cook_time_mins": None,
        "total_time_mins": None,
        "servings": None,
        "raw_ingredients": raw_ings,
        "raw_ingredients_list": cores,
        "normalized_ingredients": normals,
        "normalized_ingredient_match_rate": round(match_rate, 3),
        "instructions": None,
        "instructions_en": desc,  # nepali CSV has no instructions; use description as text for embedding
        "description": desc,
        "url": None,
        "language": "en",
        "quality_issues": issues,
        "cuisine_classification_reason": "nepali-csv",
    }
    return rec


def main():
    import os
    os.makedirs(OUT_DIR, exist_ok=True)

    indian = parse_csv(INDIAN_CSV)
    nepali = parse_csv(NEPALI_CSV)

    records = []
    stats = {"indian": 0, "nepali": 0, "foreign": 0,
             "issues": Counter(), "cuisine_reasons": Counter(),
             "match_rates": [], "unmatched_canonicals": Counter()}

    for idx, r in enumerate(indian):
        rec = build_indian_record(idx, r)
        records.append(rec)
        stats["cuisine_reasons"][rec["cuisine_classification_reason"]] += 1
        stats[rec["cuisine"]] += 1
        for iss in rec["quality_issues"]:
            stats["issues"][iss] += 1
        stats["match_rates"].append(rec["normalized_ingredient_match_rate"])

    for idx, r in enumerate(nepali):
        rec = build_nepali_record(idx, r)
        records.append(rec)
        stats["nepali"] += 1
        for iss in rec["quality_issues"]:
            stats["issues"][iss] += 1
        stats["match_rates"].append(rec["normalized_ingredient_match_rate"])

    # duplicate name detection (within nepali, and across all)
    name_counter = Counter(r["name"].strip().lower() for r in records)
    dupe_names = {n for n, c in name_counter.items() if c > 1}
    for rec in records:
        if rec["name"].strip().lower() in dupe_names:
            rec["quality_issues"].append("duplicate_name")
            stats["issues"]["duplicate_name"] += 1

    # sort: indian first then nepali, stable by source row
    records.sort(key=lambda r: (0 if r["source"] == "indian_csv" else 1, r["source_row"]))
    for i, rec in enumerate(records):
        rec["sequence"] = i + 1

    out_path = os.path.join(OUT_DIR, "normalized_recipes.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # stats summary
    import statistics
    stats_json = {
        "total_records": len(records),
        "cuisine_counts": {"indian": stats["indian"], "nepali": stats["nepali"], "foreign": stats["foreign"]},
        "indian_source_rows": len(indian),
        "nepali_source_rows": len(nepali),
        "imbalance_ratio_indian_to_nepali": round(stats["indian"] / stats["nepali"], 2) if stats["nepali"] else None,
        "quality_issues": dict(stats["issues"]),
        "cuisine_classification_reasons": dict(stats["cuisine_reasons"]),
        "avg_ingredient_match_rate": round(statistics.mean(stats["match_rates"]), 3) if stats["match_rates"] else 0,
        "records_with_empty_normalized_ingredients": sum(
            1 for r in records if not r["normalized_ingredients"]
        ),
        "duplicate_name_groups": len(dupe_names),
        "synonym_entries": len(SYN["entries"]),
        "synonym_lookup_variants": len(LOOKUP),
    }
    with open(os.path.join(OUT_DIR, "build_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats_json, f, indent=2, ensure_ascii=False)

    print("BUILD COMPLETE")
    print(json.dumps(stats_json, indent=2, ensure_ascii=False))
    print(f"\nWrote {out_path} ({len(records)} records)")


if __name__ == "__main__":
    main()
