# Amit Chef — RAG Data Preparation & Retrieval Strategy

Prepared dataset for a Nepali + Indian AI Chef using Groq + pgvector.

## 1. What was built

| File | Contents |
|------|----------|
| `datasets/IndianFoodDatasetCSV.csv` | Raw Indian recipes (6,871 rows) |
| `datasets/nepali_food_500_dishes.csv` | Raw Nepali dishes (500 rows) |
| `datasets/ingredient_synonyms.json` | 195-entry synonym dictionary (1,012 variant lookups) |
| `datasets/prepared/normalized_recipes.jsonl` | **7,371 unified RAG-ready recipe records** |
| `datasets/prepared/build_stats.json` | Build counts & quality report |
| `datasets/prepared/what_goes_bad_rules.json` | 50 hand-checked culinary "what goes bad" rules |
| `datasets/prepared/nepali_indian_comparison_pairs.json` | 30 Nepali-vs-Indian dish comparison pairs |

## 2. Imbalance fix — cuisine metadata + balanced retrieval

Raw ratio Indian:Nepali = 6,871:500 ≈ **13.7:1**. Naive pgvector cosine search would swamp Nepali dishes.

Every normalized row now carries a `cuisine` field: `"indian"`, `"nepali"`, or `"foreign"`. Foreign dishes (Continental, Italian, Mexican, Thai — 2,066 rows) are tagged so you can exclude them from a Nepali+Indian chef index or query them separately.

### Balanced retrieval algorithm (pgvector)

When a user asks a **generic ingredient question** (e.g. `"k banauna milcha?"`, `"what can I make with potato, tomato, onion?"`), do **not** just take global top-4. Instead:

```
1. Embed the user query.
2. Run pgvector cosine search over the index, but request top-N per cuisine.
3. For indian:  top 2
   For nepali:  top 2
4. Merge, re-rank optionally by a small cross-encoder or LLM, return top 4.
5. If the query contains a Nepali-specific cue (jimbu, timur, gundruk, dal bhat, momo, sel roti), bias weight toward nepali cuisine.
```

Example SQL-ish pattern:

```sql
-- top 2 Indian
(SELECT * FROM recipes WHERE cuisine='indian' ORDER BY embedding <=> $query_embedding LIMIT 2)
UNION ALL
-- top 2 Nepali
(SELECT * FROM recipes WHERE cuisine='nepali' ORDER BY embedding <=> $query_embedding LIMIT 2)
```

**Result:** A user asking "potato, tomato, onion" gets 2 Indian aloo-tamatar dishes AND 2 Nepali aloo-tarkari/sadeko dishes instead of 4 Indian ones.

## 3. Ingredient normalization (synonym dictionary)

Regional spellings collide. The synonym dictionary maps every variant to one canonical English name:

| Query token | Canonical | Matches |
|-------------|-----------|---------|
| `turmeric` / `haldi` / `besar` / `हल्दी` | `turmeric` | all 6,500+ dishes using any variant |
| `adrak` / `aaduwa` / `अदरक` | `ginger` | |
| `lasun` / `lehsun` / `लसुन` | `garlic` | |
| `jeera` / `जीरा` | `cumin seeds` | |
| `dhania` / `धनिया` | `coriander powder` | |
| `jimbu` / `जिम्बु` | `jimbu` | Nepali-specific |
| `timur` / `तिमुर` | `timur` | Nepali-specific |

At query time: normalize each user ingredient through `lookup[variant.lower()] -> canonical`, then search recipes on their `normalized_ingredients` array (not the raw string). This makes "turmeric", "besar", and "हल्दी" all hit the same rows.

## 4. The missing piece — rules + comparison pairs

Two JSON files sit *on top* of the recipe CSVs and are retrieved first (highest priority) to give the chef judgment, not just procedure.

### What Goes Bad rules (50)
Examples:
- **WGB-001** Curd curdling in hot tomato gravy → temper the curd, never boil after adding.
- **WGB-002** Burning methi seeds → fry 2–3s on low, then add onion to drop pan temp.
- **WGB-003** Overpowering mild dishes with jimbu → use a pinch (4–6 strands) for 4 servings.
- **WGB-007** Adding tomatoes too early makes dal/chana tough → cook legumes soft first, add acid at end.
- **WGB-045** Too much timur numbs the dish → a pinch, roasted and ground.

Retrieve top 3–5 rules matching the query ingredients and inject as a "Chef's cautions" block in the Groq system prompt.

### Nepali-vs-Indian comparison pairs (30)
Examples:
- **CP-001** Dal Bhat vs Dal Chawal — Nepali meal served with tarkari+achar; Indian simpler dal+rice, often with roti.
- **CP-002** Sel Roti vs Jalebi — rice bread fried in ghee/oil (Tihar) vs maida syrup-drenched.
- **CP-004** Gundruk ko Jhol vs Sambar — fermented-greens Himalayan soup vs lentil-tamarind South Indian stew.
- **CP-005** Momo vs Samosa — steamed dumpling with achar vs fried potato pastry with chutney.

Use to answer "what's the difference between X and Y?" and to recommend cross-cuisine alternatives.

## 5. Example Groq system prompt assembly

```
You are Amit Chef, an expert in Nepali and Indian cuisine. Speak in Nepali and English (Roman Nepali / Devanagari acceptable).

Chef's cautions (retrieved rules):
- {WGB-001}: ...
- {WGB-007}: ...

Related cross-cuisine context (retrieved pairs):
- {CP-001}: ...

Recipes retrieved (balanced: 2 Nepali + 2 Indian):
- {recipe rows with normalized_ingredients, instructions, cuisine, region}

User query: {query}

Answer helpfully, warn about the cautions, note cross-cuisine differences, and give instructions.
```

## 6. Build stats

- Total unified records: 7,371
- Indian: 4,797 | Nepali: 508 | Foreign (tagged, excludable): 2,066
- Effective Indian:Nepali ratio after excluding foreign: ~9.4:1 → handled by balanced retrieval at query time
- Avg ingredient normalization match rate: 0.81
- Rows with empty normalized ingredients: 6 (flagged `empty_ingredients`)
- Duplicate name groups: 52 (mostly genuine Nepali regional variants — kept, flagged `duplicate_name`)

## 7. Query-time normalization example (Python)

```python
import json

lookup = {}
for e in json.load(open("datasets/ingredient_synonyms.json"))["entries"]:
    for v in e["variants"]:
        lookup[v.strip().lower()] = e["canonical"]

def normalize_query_ingredients(raw):
    out = []
    for token in raw.split(","):
        t = token.strip().lower()
        out.append(lookup.get(t, t))   # fallback: keep cleaned token
    return out

# "besar, adrak, lasun" -> ["turmeric", "ginger", "garlic"]
normalize_query_ingredients("besar, adrak, lasun")
```

Then search pgvector on recipes where `normalized_ingredients` overlaps those canonicals, applying the balanced-retrieval rule above.
