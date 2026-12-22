"""Unit tests for the study configuration, panel hierarchy and plot inputs."""

from pathlib import Path
import tempfile
import unittest

from experiments import controlled as study
from experiments.plot_sensitivity import read_sweeps


class ControlledStudy(unittest.TestCase):
    def test_shared_rows(self):
        self.assertEqual(len(study.variants("ablation")), 4)
        self.assertEqual(len(study.variants("components")), 8)
        self.assertEqual(len(study.variants("sensitivity")), 13)
        settings = study.variants("all")
        self.assertEqual(len(settings), 21)
        self.assertEqual(len(set(settings.values())), 21)
        self.assertEqual(study.CORE["full"], study.COMPONENTS["full"])
        self.assertEqual(study.CORE["initial"], study.COMPONENTS["initial"])
        series = list(study.sensitivity())
        self.assertEqual(len(series), 14)
        self.assertEqual([a for _, _, a, _ in series].count("full"), 2)
        self.assertEqual(series[0][2], "no_structure")

    def test_switches(self):
        codes = ["011111", "101111", "110111", "111000", "111011", "111100", "111110", "111111"]
        for setting, expected in zip(study.COMPONENTS.values(), codes, strict=True):
            switches = study.component_switches(setting)
            self.assertEqual("".join(str(x) for x in switches.values()), expected)
        self.assertEqual(study.CORE["base_refine"], ("gaussian", 0., 0., "full"))
        self.assertEqual(study.COMPONENTS["gaussian"], ("gaussian", .5, .15, "full"))

    def test_panel_allocation(self):
        rows = [
            dict(dataset=d, condition=c, views=v, scene_or_video="source")
            for (d, c), counts in study.QUOTAS.items()
            for v, n in zip((3, 4, 6), counts)
            for _ in range(n)
        ]
        study.check_panel(rows)
        self.assertEqual(len(rows), 800)
        self.assertEqual(sum(r["dataset"] in study.DATASETS[:2] for r in rows), 443)
        with self.assertRaises(ValueError):
            study.check_panel(rows[:-1])

    def test_sweep_default_and_empty_outputs(self):
        rows = [
            dict(parameter=p, value=v, F1=.5, WOR=.1, Coverage=.7, empty=0)
            for p, v, _, _ in study.sensitivity()
        ]
        rows[-1].update(F1=0., WOR=0., Coverage=0., empty=800)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "table_a5.csv"
            study.write_table(path, rows)
            self.assertEqual(read_sweeps(path)["kappa"][1.0][-1], 800)
            rows[-1]["empty"] = 801
            study.write_table(path, rows)
            with self.assertRaises(ValueError):
                read_sweeps(path)
            rows[-1]["empty"] = 800
            rows[3]["F1"] = .8
            study.write_table(path, rows)
            with self.assertRaises(ValueError):
                read_sweeps(path)


if __name__ == "__main__":
    unittest.main()
