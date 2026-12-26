import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException
from fastapi.security import HTTPBasicCredentials

import ingest_pgvector
import main
import query_layer


class QueryLayerRegressionTests(unittest.TestCase):
    def test_extracts_known_ingredients_inside_natural_language(self):
        ingredients = query_layer.extract_ingredients_from_query(
            "What can I make with potato tomato onion and jimbu?"
        )
        self.assertTrue({"potato", "tomato", "onion", "jimbu"}.issubset(set(ingredients)))
        plural_ingredients = query_layer.extract_ingredients_from_query(
            "eggs, potatoes, onions, tomatoes"
        )
        self.assertTrue({"egg", "potato", "onion", "tomato"}.issubset(set(plural_ingredients)))

    def test_term_replacement_does_not_match_inside_larger_words(self):
        self.assertEqual(
            query_layer.normalize_query_text("dalchini and dal"),
            "dalchini and lentils",
        )
        ingredients = query_layer.extract_ingredients_from_query("dalchini vs dal")
        self.assertTrue({"cinnamon", "lentils"}.issubset(set(ingredients)))

    def test_dish_names_are_not_treated_as_required_ingredients(self):
        self.assertEqual(query_layer.extract_ingredients_from_query("momo"), [])
        self.assertEqual(query_layer.extract_ingredients_from_query("मोमो"), [])
        self.assertEqual(
            query_layer.extract_ingredients_from_query("sel roti with potato"),
            ["potato"],
        )

    def test_balanced_retrieval_filters_by_cuisine_and_ingredient(self):
        captured = []

        class Cursor:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def execute(self, sql, params):
                captured.append((sql, params))

            def fetchall(self):
                return []

        class Connection:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def cursor(self):
                return Cursor()

        with patch.object(query_layer, "get_conn", return_value=Connection()):
            query_layer.retrieve_balanced(
                [0.0] * query_layer.EMBED_DIM,
                is_generic=True,
                cuisine_hint="none",
                ingredients=["potato"],
            )
            self.assertEqual(len(captured), 2)
            for sql, params in captured:
                self.assertIn("normalized_ingredients && %s::text[]", sql)
                self.assertIn("WHERE cuisine = %s", sql)
                self.assertEqual(params[2], ["potato"])
                self.assertIn(params[1], ("nepali", "indian"))

            captured.clear()
            query_layer.retrieve_balanced(
                [0.0] * query_layer.EMBED_DIM,
                is_generic=False,
                cuisine_hint="nepali",
                ingredients=query_layer.extract_ingredients_from_query("momo"),
            )
            self.assertEqual(len(captured), 1)
            self.assertNotIn("normalized_ingredients && %s::text[]", captured[0][0])

    def test_pantry_retrieval_ranks_matches_and_reports_missing_ingredients(self):
        captured = []
        rows = [{
            "id": "recipe-1",
            "name": "Aloo Tamatar",
            "name_en": "Potato Tomato Curry",
            "cuisine": "indian",
            "region": "North Indian",
            "course": "Dinner",
            "prep_time_mins": 10,
            "cook_time_mins": 20,
            "total_time_mins": 30,
            "normalized_ingredients": ["potato", "tomato", "onion", "salt"],
        }]

        class Cursor:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def execute(self, sql, params):
                captured.append((sql, params))

            def fetchall(self):
                return rows

        class Connection:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def cursor(self):
                return Cursor()

        with patch.object(query_layer, "get_conn", return_value=Connection()):
            suggestions = query_layer.retrieve_pantry_recipes(
                ["potato", "tomato"],
                meal_type="dinner",
            )
            self.assertIn("normalized_ingredients && %s::text[]", captured[0][0])
            self.assertIn("course ILIKE ANY(%s::text[])", captured[0][0])
            self.assertEqual(captured[0][1][0:2], (["potato", "tomato"], ["potato", "tomato"]))

            captured.clear()
            query_layer.retrieve_pantry_recipes(
                ["potato", "tomato"],
                meal_type="any",
                use_only=True,
            )
            self.assertIn("normalized_ingredients <@ %s::text[]", captured[0][0])
            self.assertNotIn("course ILIKE ANY", captured[0][0])

        self.assertEqual(suggestions[0]["matched_ingredients"], ["potato", "tomato"])
        self.assertEqual(suggestions[0]["missing_ingredients"], ["onion", "salt"])
        self.assertEqual(suggestions[0]["match_ratio"], 0.5)


class ApiRegressionTests(unittest.IsolatedAsyncioTestCase):
    def test_chat_endpoints_require_shared_authentication(self):
        protected_paths = {
            "/", "/chat", "/chat/{session_id}", "/sessions", "/chat/title",
            "/pantry/suggest",
        }
        routes = {route.path: route for route in main.app.routes if hasattr(route, "dependant")}
        for path in protected_paths:
            with self.subTest(path=path):
                calls = [dep.call for dep in routes[path].dependant.dependencies]
                self.assertIn(main.require_auth, calls)

    def test_auth_rejects_wrong_password(self):
        with patch.object(main, "APP_USERNAME", "test-user"), patch.object(
            main, "APP_PASSWORD", "a-long-test-password"
        ):
            with self.assertRaises(HTTPException) as caught:
                main.require_auth(
                    HTTPBasicCredentials(username="test-user", password="wrong")
                )
        self.assertEqual(caught.exception.status_code, 401)

    async def test_session_list_uses_one_bounded_database_query(self):
        calls = []

        async def fake_execute(sql, params=(), fetch=False, fetchone=False, commit=False):
            calls.append(sql)
            return [{
                "session_id": "session-1",
                "content": "First question",
                "msg_count": 2,
                "last_active": "2026-12-26T00:00:00+00:00",
            }]

        with patch.object(main, "db_execute_async", side_effect=fake_execute):
            result = await main.list_sessions()

        self.assertEqual(len(calls), 1)
        self.assertIn("LIMIT 20", calls[0])
        self.assertEqual(result[0]["msg_count"], 2)

    async def test_pantry_endpoint_normalizes_ingredients_and_returns_suggestions(self):
        suggestions = [{
            "id": "recipe-1",
            "name": "Aloo Tamatar",
            "name_en": "Potato Tomato Curry",
            "cuisine": "indian",
            "region": "North Indian",
            "course": "Dinner",
            "prep_time_mins": 10,
            "cook_time_mins": 20,
            "total_time_mins": 30,
            "ingredient_count": 4,
            "match_count": 2,
            "match_ratio": 0.5,
            "matched_ingredients": ["potato", "tomato"],
            "missing_ingredients": ["onion", "salt"],
        }]
        with patch("query_layer.retrieve_pantry_recipes", return_value=suggestions) as retrieve:
            result = await main.suggest_pantry_recipes(
                main.PantryRequest(
                    ingredients="potatoes and tomatoes",
                    meal_type="dinner",
                    use_only=True,
                )
            )

        retrieve.assert_called_once_with(
            ["potato", "tomato"],
            meal_type="dinner",
            use_only=True,
        )
        self.assertEqual(result.ingredients, ["potato", "tomato"])
        self.assertEqual(result.suggestions[0].missing_ingredients, ["onion", "salt"])

    async def test_pantry_endpoint_rejects_unrecognized_ingredients(self):
        with self.assertRaises(HTTPException) as caught:
            await main.suggest_pantry_recipes(
                main.PantryRequest(ingredients="xyzzy")
            )
        self.assertEqual(caught.exception.status_code, 422)


class IngestRegressionTests(unittest.TestCase):
    def test_fingerprint_counts_only_supported_cuisines_and_changes_with_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            recipes = root / "recipes.jsonl"
            rules = root / "rules.json"
            pairs = root / "pairs.json"
            recipes.write_text(
                "\n".join(
                    json.dumps({"cuisine": cuisine})
                    for cuisine in ("nepali", "indian", "foreign")
                ),
                encoding="utf-8",
            )
            rules.write_text(json.dumps({"rules": [{"id": "r1"}]}), encoding="utf-8")
            pairs.write_text(json.dumps({"pairs": [{"id": "p1"}]}), encoding="utf-8")

            with (
                patch.object(ingest_pgvector, "RECIPES_JSONL", str(recipes)),
                patch.object(ingest_pgvector, "RULES_JSON", str(rules)),
                patch.object(ingest_pgvector, "PAIRS_JSON", str(pairs)),
            ):
                fingerprint, recipe_count, note_count = ingest_pgvector.dataset_fingerprint_and_counts()
                self.assertEqual((recipe_count, note_count), (2, 2))
                recipes.write_text(recipes.read_text(encoding="utf-8") + "\n", encoding="utf-8")
                changed_fingerprint, _, _ = ingest_pgvector.dataset_fingerprint_and_counts()

        self.assertNotEqual(fingerprint, changed_fingerprint)


if __name__ == "__main__":
    unittest.main()
