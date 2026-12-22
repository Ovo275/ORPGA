import unittest
from fractions import Fraction

from evaluation.aggregate import (
    CMU, MAIN, METHODS, METRICS, Observation, display_tables, macro, parse, pct, summarize
)


def window(source, weight, value):
    return {m: Observation(source, Fraction(weight), True, True, {"F1": value}) for m in METHODS}


class TableTests(unittest.TestCase):
    def test_retain_then_normalize(self):
        block = {
            "a": window("s", 1, 0.0),
            "b": window("s", 3, 1.0),
            "c": window("t", 7, 0.0),
            "d": window("s", 6, 0.0),
        }
        block["d"]["TMM"] = Observation("s", Fraction(6), True, False, {})
        result = summarize({(MAIN, CMU, "Original", "3"): block})
        get = lambda scope: next(
            r for r in result[scope] if r["method"] == "ORPGA" and r["metric"] == "F1"
        )
        self.assertEqual(get("common")["N"], 3)
        self.assertAlmostEqual(get("common")["score"], 0.375)
        self.assertAlmostEqual(get("full")["score"], 0.15)
        self.assertEqual(result["denominators"][0]["common_valid"], 3)

    def test_undefined_is_metric_specific(self):
        good = window("s", 1, 0.0)
        for run in good.values():
            run.scores["P"] = 0.0
        del good["FMGM"].scores["P"]
        result = summarize({(MAIN, CMU, "Original", "3"): {"x": good}})
        count = result["denominators"][0]
        self.assertEqual((count["common_valid"], count["P_N"], count["F1_N"]), (1, 0, 1))
        self.assertEqual(macro({"x": good}, set(), "FMGM", "P"), (None, []))

    def test_definition_flag(self):
        row = dict(source_id="s", frozen_within_source_weight="1/4", applicable="true",
                   run_status="VALID", prediction_valid="true")
        for metric in METRICS:
            row[metric], row[metric + "_defined"] = "", "false"
        row["R"] = "0"
        with self.assertRaises(ValueError):
            parse(row)
        row["R_defined"] = "1"
        self.assertEqual(parse(row).scores, {"R": 0})

    def test_tie_on_display(self):
        block = window("s", 1, 0.0)
        for i, run in enumerate(block.values()):
            run.scores.update(F1=0.9 - i * 0.00001 if i < 2 else 0.2,
                              WOR=0.4 if i else 0.01)
        result = summarize({(MAIN, CMU, "Original", "3"): {"x": block}})
        items = dict(display_tables(result["common"]))["table_A1"]
        self.assertIn("3v_F1", items[0]["bold"])
        self.assertIn("3v_F1", items[1]["bold"])
        self.assertIn("3v_F1", items[2]["underline"])
        self.assertIn("3v_WOR", items[0]["bold"])
        self.assertEqual(pct(789/800), "98.63")


if __name__ == "__main__":
    unittest.main()
