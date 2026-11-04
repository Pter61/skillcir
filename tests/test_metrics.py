import unittest

from skillcir import (
    average_precision_at_k,
    mean_average_precision_at_k,
    mean_recall_at_k,
    recall_at_k,
)


class MetricTests(unittest.TestCase):
    def test_hand_computed_multiple_relevant(self):
        ranked = ["a", "x", "b", "y", "c"]
        truth = {"a", "b", "c"}
        self.assertAlmostEqual(recall_at_k(ranked, truth, 3), 2 / 3)
        self.assertAlmostEqual(average_precision_at_k(ranked, truth, 3), (1 + 2 / 3) / 3)
        self.assertAlmostEqual(average_precision_at_k(ranked, truth, 5), (1 + 2 / 3 + 3 / 5) / 3)

    def test_truncation_denominator_and_missing_returned_items(self):
        self.assertEqual(average_precision_at_k(["a", "b", "x"], {"a", "b", "c"}, 2), 1.0)
        self.assertEqual(recall_at_k(["a", "b", "x"], {"a", "b", "c"}, 2), 2 / 3)
        self.assertEqual(average_precision_at_k(["a"], {"a", "b", "c"}, 2), 0.5)
        self.assertEqual(average_precision_at_k([], {"a"}, 5), 0.0)

    def test_single_target_and_batch_means(self):
        rankings = [["x", "a"], ["b", "x"]]
        truths = [{"a"}, {"b"}]
        self.assertEqual(mean_recall_at_k(rankings, truths, 1), 0.5)
        self.assertEqual(mean_recall_at_k(rankings, truths, 2), 1.0)
        self.assertEqual(mean_average_precision_at_k(rankings, truths, 2), 0.75)

    def test_rejects_duplicate_ranking_even_after_cutoff(self):
        for metric in (recall_at_k, average_precision_at_k):
            with self.subTest(metric=metric.__name__), self.assertRaisesRegex(ValueError, "duplicate"):
                metric(["a", "x", "a"], {"a"}, 1)

    def test_rejects_empty_ground_truth_and_bad_inputs(self):
        for metric in (recall_at_k, average_precision_at_k):
            with self.subTest(metric=metric.__name__):
                for truth in (set(), "a", [""]):
                    with self.assertRaises(ValueError):
                        metric(["a"], truth, 1)
                for k in (0, -1, 1.5, True):
                    with self.assertRaises(ValueError):
                        metric(["a"], {"a"}, k)
        for metric in (mean_recall_at_k, mean_average_precision_at_k):
            with self.subTest(metric=metric.__name__):
                for rankings, truths in (([], []), ([["a"]], []), ([["a"]], [{"a"}, {"b"}])):
                    with self.assertRaises(ValueError):
                        metric(rankings, truths, 1)


if __name__ == "__main__":
    unittest.main()
