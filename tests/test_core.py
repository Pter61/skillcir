import json
import unittest

import numpy as np

from skillcir import Gallery, QueryFeatures, retrieve


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.gallery = Gallery(["with-object", "without-object", "other"], [[1, 0], [0.8, 0.6], [-1, 0]])

    def test_negative_skill_changes_ranking_and_sign_is_applied_once(self):
        query = QueryFeatures(target=[1, 0], remove=[1, -1])
        baseline = retrieve(self.gallery, query)
        composed = retrieve(self.gallery, query, ["EntityNeg"])
        self.assertEqual(baseline.rankings[0].id, "with-object")
        self.assertEqual(composed.rankings[0].id, "without-object")
        by_id = {item.id: item for item in composed.rankings}
        self.assertAlmostEqual(by_id["with-object"].contributions["EntityNeg"], -1 / np.sqrt(2))
        self.assertAlmostEqual(by_id["without-object"].score, 0.8 - 0.2 / np.sqrt(2))

    def test_trace_is_exact_sum_and_json_serializable(self):
        query = QueryFeatures([1, 0], instruction=[0, 1], reference=[1, 1], remove=[-1, 0])
        result = retrieve(self.gallery, query, ["RefSkill", "EntityNeg", "TextSkill", "InstSkill"])
        self.assertEqual(result.active_skills, ("TextSkill", "RefSkill", "EntityNeg", "InstSkill"))
        for item in result.rankings:
            self.assertEqual(item.score, sum(item.contributions.values()))
        self.assertEqual(json.loads(json.dumps(result.to_dict()))["rankings"][0]["id"], result.rankings[0].id)

    def test_positive_skills_use_their_distinct_query_fields(self):
        gallery = Gallery(["x", "y"], [[1, 0], [0, 1]])
        query = QueryFeatures([1, 0], instruction=[0, 1], reference=[1, 1])
        result = retrieve(gallery, query, ["InstSkill", "RefSkill"])
        by_id = {item.id: item for item in result.rankings}
        self.assertEqual(by_id["x"].contributions["TextSkill"], 1.0)
        self.assertEqual(by_id["y"].contributions["TextSkill"], 0.0)
        self.assertEqual(by_id["x"].contributions["InstSkill"], 0.0)
        self.assertEqual(by_id["y"].contributions["InstSkill"], 1.0)
        for item in result.rankings:
            self.assertAlmostEqual(item.contributions["RefSkill"], 1 / np.sqrt(2))
            self.assertAlmostEqual(item.score, 1 + 1 / np.sqrt(2))

    def test_inactive_inputs_do_not_change_results(self):
        simple = retrieve(self.gallery, QueryFeatures([1, 0])).to_dict()
        extra = retrieve(self.gallery, QueryFeatures([1, 0], instruction=[-1, 0], reference=[0, -1], remove=[1, 0])).to_dict()
        self.assertEqual(simple, extra)
        self.assertEqual(simple["active_skills"], ["TextSkill"])

    def test_normalizes_without_mutating_callers(self):
        source = np.array([[2.0, 0.0], [0.0, 3.0]])
        target = np.array([10.0, 0.0])
        gallery = Gallery(["a", "b"], source)
        query = QueryFeatures(target)
        np.testing.assert_array_equal(source, [[2, 0], [0, 3]])
        np.testing.assert_array_equal(target, [10, 0])
        np.testing.assert_allclose(np.linalg.norm(gallery.features, axis=1), [1, 1])
        self.assertFalse(gallery.features.flags.writeable)
        self.assertFalse(query.target.flags.writeable)
        self.assertEqual(retrieve(gallery, query).rankings[0].score, 1.0)

    def test_normalization_handles_finite_extreme_scales(self):
        gallery = Gallery(["large", "tiny"], [[1e308, 1e308], [1e-300, 1e-300]])
        result = retrieve(gallery, QueryFeatures([1, 1]))
        self.assertAlmostEqual(result.rankings[0].score, 1.0)
        self.assertAlmostEqual(result.rankings[1].score, 1.0)

    def test_stable_ties_and_top_k_larger_than_gallery(self):
        gallery = Gallery(["z", "a", "m"], [[1, 1], [1, 1], [1, 1]])
        result = retrieve(gallery, QueryFeatures([1, 0]), top_k=99)
        self.assertEqual([item.id for item in result.rankings], ["z", "a", "m"])

    def test_exclusions_and_empty_ranking(self):
        query = QueryFeatures([1, 0])
        result = retrieve(self.gallery, query, exclude_ids=["with-object"], top_k=1)
        self.assertEqual([item.id for item in result.rankings], ["without-object"])
        self.assertEqual(retrieve(self.gallery, query, exclude_ids=self.gallery.ids).to_dict()["rankings"], [])
        with self.assertRaisesRegex(ValueError, "absent"):
            retrieve(self.gallery, query, exclude_ids=["typo"])

    def test_missing_unknown_duplicate_skills_and_invalid_k(self):
        query = QueryFeatures([1, 0])
        for name in ("InstSkill", "RefSkill", "EntityNeg"):
            with self.subTest(skill=name), self.assertRaisesRegex(ValueError, "requires"):
                retrieve(self.gallery, query, [name])
        for selection in (["UnknownSkill"], ["TextSkill", "TextSkill"], "TextSkill"):
            with self.subTest(selection=selection), self.assertRaises(ValueError):
                retrieve(self.gallery, query, selection)
        for value in (0, -1, 1.5, True):
            with self.subTest(k=value), self.assertRaises(ValueError):
                retrieve(self.gallery, query, top_k=value)

    def test_invalid_features_ids_and_dimensions(self):
        for features in ([[0, 0]], [[np.nan, 1]], [[np.inf, 1]], [[]], [1, 2]):
            with self.subTest(features=features), self.assertRaises(ValueError):
                Gallery(["a"], features)
        for ids, features in (([], []), (["a", "a"], [[1, 0], [1, 0]]), (["a"], [[1, 0], [0, 1]]), ([""], [[1, 0]])):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                Gallery(ids, features)
        for vector in ([0, 0], [np.nan, 1], [np.inf, 1], [], [[1, 0]]):
            with self.subTest(vector=vector), self.assertRaises(ValueError):
                QueryFeatures(vector)
        with self.assertRaisesRegex(ValueError, "dimension"):
            QueryFeatures([1, 0], reference=[1, 0, 0])
        with self.assertRaisesRegex(ValueError, "dimension"):
            retrieve(self.gallery, QueryFeatures([1, 0, 0]))


if __name__ == "__main__":
    unittest.main()
