"""Panel-specific offline tests. These do not initialize or run the solver."""

import unittest
import tempfile
import json
from hashlib import sha256
from pathlib import Path
from tools.verify3653 import SEED, compare_summary, score_window, strata, summarize_panel
from evaluation.aggregate import MAIN, REPEAT, POOL, macro
from orpga.evaluate import METRICS


def example(wid, cohort, condition, scene, weight, f1):
    return dict(
        {metric: None for metric in METRICS},
        window_id=wid,
        cohort=cohort,
        dataset="CMU_House_Hotel",
        condition=condition,
        views="3",
        scene_or_video=scene,
        frozen_within_source_weight=weight,
        F1=f1,
    )


class FullPanelTests(unittest.TestCase):
    def test_separate_cohorts_and_supplement_pool(self):
        a = example("main", MAIN, "Clutter-6", "house", "1", 0.5)
        b = example("one", REPEAT, "Clutter-6", "house", "1", 0.0)
        c = example("two", REPEAT, "Missing-40%", "hotel", "1", 1.0)
        groups = strata([a, b, c])
        self.assertEqual(len(groups), 4)

        def members(cohort, condition):
            return set(groups[cohort, "CMU_House_Hotel", condition, "3"])

        self.assertEqual(members(MAIN, "Clutter-6"), {"main"})
        self.assertEqual(members(REPEAT, "Clutter-6"), {"one"})
        self.assertEqual(members(REPEAT, POOL), {"one", "two"})

    def test_fractional_weights_and_undefined_are_preserved(self):
        rows = [
            example(*r)
            for r in [
                ("a", MAIN, "Natural", "A", "1/4", 0.0),
                ("b", MAIN, "Natural", "A", "1/2", 1.0),
                ("c", MAIN, "Natural", "A", "1/4", None),
                ("d", MAIN, "Natural", "B", "1", 1.0),
            ]
        ]
        for r in rows:
            r["dataset"] = "TAP_Vid_DAVIS"
        block = next(iter(strata(rows).values()))
        ids = [i for i, r in block.items() if "F1" in r["ORPGA"].scores]
        self.assertEqual(set(ids), {"a", "b", "d"})
        score, sources = macro(block, ids, "ORPGA", "F1")
        self.assertEqual(sources, ["A", "B"])
        self.assertAlmostEqual(score, 5 / 6)
        self.assertEqual(macro(block, [], "ORPGA", "CGR"), (None, []))


    def test_summarize_without_targets_or_traces(self):
        with tempfile.TemporaryDirectory() as tmp:
            panel = Path(tmp)
            runs = panel / "runs"
            meta = example("sample", MAIN, "Original", "house", "1", 1.0)
            for key in METRICS:
                del meta[key]
            (panel / "observations").mkdir()
            (panel / "evaluation_only").mkdir()
            (runs / "sample").mkdir(parents=True)
            payload = json.dumps({"points": [[[0, 1]], [[2, 3]], [[3, 4]]]}).encode()
            reference = json.dumps({"labels": [[0], [0], [0]]}).encode()
            (panel / "observations/sample.json").write_bytes(payload)
            (panel / "evaluation_only/sample.json").write_bytes(reference)
            meta.update(input_hash=sha256(payload).hexdigest(),
                        evaluation_hash=sha256(reference).hexdigest(), seed=SEED)
            prediction = dict(status="VALID", seed=SEED, completed_initial_states=6,
                              input_sha256=meta["input_hash"], partition_legal=True,
                              groups=[[[0, 0], [1, 0], [2, 0]]])
            result = runs / "sample/prediction.json"
            result.write_text(json.dumps(prediction), encoding="utf-8")
            row, verification = score_window((panel, runs, meta, None, None))
            self.assertIsNone(verification)
            self.assertEqual(row["F1"], 1)
            self.assertEqual(row["TP"], 3)
            self.assertEqual(len(summarize_panel([row])), len(METRICS))
            prediction["completed_initial_states"] = 5
            result.write_text(json.dumps(prediction), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "incomplete"):
                score_window((panel, runs, meta, None, None))

    def test_optional_summary_comparison(self):
        rows = [example("one", MAIN, "Original", "house", "1", 0.5)]
        records = summarize_panel(rows)
        expected = [{k: str(v) if v is not None else "" for k, v in row.items()}
                    for row in records]
        self.assertTrue(all(r["exact"] for r in compare_summary(rows, expected)))
        f1 = next(r for r in expected if r["metric"] == "F1")
        f1["score"] = "0.5000000000000001"
        self.assertEqual(sum(not r["exact"] for r in compare_summary(rows, expected)), 1)
        with self.assertRaisesRegex(ValueError, "Repeated"):
            compare_summary(rows, expected + [f1])
        with self.assertRaises(KeyError):
            compare_summary(rows, expected[:-1])


if __name__ == "__main__":
    unittest.main()
