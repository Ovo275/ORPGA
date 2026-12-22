"""Offline tests for the window metrics, evaluation domains and aggregation."""
import contextlib
import csv
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from orpga.evaluate import aggregate, main, METRICS, partition_sha256, score


class IdentityMetrics(unittest.TestCase):
    def test_negative_label_is_clutter_and_mask_excludes_observations(self):
        # The masked member contributes no scored edges. The clutter node
        # creates a false match and prevents exact group recovery.
        groups = [[[0, 0], [1, 0], [2, 0], [3, 0]]]
        ref = {"labels": [[0], [0], [-1], [5]],
               "ignore_mask": [[False], [False], [False], [True]]}
        row = score(groups, [1] * 4, ref)
        self.assertEqual((row["TP"], row["FP"], row["FN"]), (1, 2, 0))
        self.assertEqual((row["raw_edges"], row["ignored_edges"]), (6, 3))
        self.assertEqual(row["F1"], 0.5)
        self.assertEqual(row["WOR"], 1.0)
        self.assertEqual(row["CGR"], 0.0)
        self.assertEqual(row["Coverage"], 1.0)

    def test_singletons_are_a_valid_empty_prediction(self):
        row = score([[[0, 0]], [[1, 0]]], [1, 1], {"labels": [[3], [3]]})
        self.assertIsNone(row["P"])
        for key in ("F1", "R", "WOR", "Coverage", "CGR"):
            self.assertEqual(row[key], 0.0)
        self.assertTrue(row["empty_output"])

    def test_no_identity_edges(self):
        row = score([[[0, 0], [1, 0]]], [1, 1], {"labels": [[1], [2]]})
        for key in ("F1", "P", "R", "CGR"):
            self.assertIsNone(row[key])
        self.assertEqual(row["FP"], 1)
        self.assertEqual(row["WOR"], 1.0)

    def test_partition_must_account_for_all_observations(self):
        for bad in (
            [[[0, 0]]],
            [[[0, 0]], [[0, 0]], [[1, 0]]],
            [[[0, 0]], [[1, 1]]],
            [[[0, 0], [1, 0]], []],
            [[[0, 0], [1, 0.0]]],
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                score(bad, [1, 1], {"labels": [[1], [1]]})
        with self.assertRaises(ValueError):
            score([[[0, 0], [0, 1], [1, 0]]], [2, 1], {"labels": [[1, 2], [1]]})

    def test_digest_keeps_groups_but_discards_order(self):
        a = [[[0, 0], [1, 1]], [[1, 0]]]
        b = [[[1, 0]], [[1, 1], [0, 0]]]
        self.assertEqual(partition_sha256(a), partition_sha256(b))
        self.assertNotEqual(partition_sha256(a), partition_sha256([a[0]]))


class GeometricMetrics(unittest.TestCase):
    @staticmethod
    def pair(i, j, matches, ignored=False):
        return {"views": [i, j], "source_count": 1, "target_count": 1,
                "ignored_source_indices": [0] if ignored else [],
                "ignored_target_indices": [], "threshold_pixels": 3.0,
                "pairs": [[0, 0]] if matches else []}

    def test_pair_local_mask_and_no_transitive_closure(self):
        blocks = [self.pair(0, 1, False, True), self.pair(0, 2, True), self.pair(1, 2, False)]
        groups = [[[0, 0], [1, 0], [2, 0]]]
        row = score(groups, [1] * 3, {"pair_reference": blocks})
        self.assertEqual((row["TP"], row["FP"], row["ignored_edges"]), (1, 1, 1))
        self.assertAlmostEqual(row["WOR"], 2 / 3)
        self.assertEqual(row["Coverage"], 1)
        self.assertIsNone(row["CGR"])
        old_form = {"3": {f"{b['views'][0]}_{b['views'][1]}": b for b in blocks}}
        self.assertEqual(row, score(groups, [1] * 3, {"pair_references": old_form}))

    def test_no_truth_but_measured_error(self):
        block = self.pair(0, 1, False)
        row = score([[[0, 0], [1, 0]]], [1, 1], {"pair_reference": [block]})
        self.assertEqual(row["P"], 0)
        self.assertIsNone(row["R"])
        self.assertIsNone(row["F1"])

    def test_only_ambiguous_edges(self):
        block = self.pair(0, 1, False, True)
        row = score([[[0, 0], [1, 0]]], [1, 1], {"pair_reference": [block]})
        self.assertFalse(row["empty_output"])
        self.assertTrue(row["empty_after_exclusion"])
        self.assertEqual(row["WOR"], 0)
        self.assertEqual(row["Coverage"], 0)
        self.assertIsNone(row["P"])

    def test_partial_pair_list_cannot_silently_drop_views(self):
        with self.assertRaises(ValueError):
            score([[[0, 0], [1, 0], [2, 0]]], [1] * 3,
                  {"pair_reference": [self.pair(0, 1, True)]})


class Hierarchy(unittest.TestCase):
    def test_source_condition_view_dataset_weights(self):
        def row(ds, views, cond, source, value):
            return {"dataset": ds, "views": views, "condition": cond,
                    "scene_or_video": source, "empty_output": value == 0,
                    **{metric: value for metric in METRICS},
                    "CGR": None if ds == "B" else value}
        # Dataset A: two sources average to .5, two conditions to .75,
        # and two view tiers to .375. Dataset B has no CGR reference.
        records = [row("A", 3, "clean", "x", 1)] * 3 + [
            row("A", 3, "clean", "y", 0),
            row("A", 3, "missing", "x", 1),
            row("A", 4, "clean", "x", 0),
            row("B", 6, "clean", "z", 1),
        ]
        result = aggregate(records)["overall"][0]
        self.assertEqual(result["F1"], 0.6875)
        self.assertEqual(result["CGR"], 0.375)
        self.assertEqual(result["CGR_defined_windows"], 6)
        self.assertEqual(result["empty_windows"], 2)


class CommandLine(unittest.TestCase):
    def test_mismatch_and_wrong_input_have_different_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("observations", "evaluation_only", "runs/w"):
                (root / name).mkdir(parents=True)
            def save(path, doc):
                data = json.dumps(doc).encode()
                (root / path).write_bytes(data)
                return hashlib.sha256(data).hexdigest()
            obs = save("observations/w.json", {"points": [[[1, 2]], [[3, 4]]]})
            ref = save("evaluation_only/w.json", {"labels": [[1], [1]]})
            pred = {"status": "VALID", "seed": 2026111831, "input_sha256": obs,
                    "groups": [[[0, 0], [1, 0]]]}
            save("runs/w/prediction.json", pred)
            meta = {"window_id": "w", "dataset": "A", "views": 2, "condition": "clean",
                    "scene_or_video": "x", "input_hash": obs, "evaluation_hash": ref}
            expected = {"window_id": "w", "partition_sha256": "incorrect",
                        "TP": 1, "FP": 0, "FN": 0, "P": 1, "R": 1,
                        "F1": 1, "WOR": 0, "CGR": 1, "Coverage": 1}
            for name, row in (("panel.csv", meta), ("expected.csv", expected)):
                with (root / name).open("w", encoding="utf-8", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                    writer.writerow(row)
            args = ["--panel", tmp, "--runs", str(root / "runs"), "--out", str(root / "out"),
                    "--expected", str(root / "expected.csv")]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(args), 1)
            result = json.loads((root / "out/summary.json").read_bytes())
            self.assertEqual(result["matching_metrics"], 1)
            self.assertEqual(result["matching_partitions"], 0)
            save("observations/w.json", {"points": [[[5, 6]], [[3, 4]]]})
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as failure:
                main(args)
            self.assertEqual(failure.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
