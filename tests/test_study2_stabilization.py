"""Read-only checks for the locked Study 2 protocol."""
import ast
import math
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "study2_stabilization.py"


class Study2ReadmeTests(unittest.TestCase):
    readme = (SCRIPT.parents[1] / "README.md").read_text(encoding="utf-8-sig")

    def test_protocol(self):
        for phase in ("diagnose", "train-val", "final-test"):
            self.assertIn(f"python scripts/study2_stabilization.py --phase {phase} --device cuda", self.readme)
        self.assertIn("cb58709953b6b2ce96ce4d76ee88611faaa5ba89c1fa7b0c8725df563e3433b9", self.readme)

    def test_results(self):
        section = self.readme.split("## Study 2:")[1].split("## Reproducing")[0]
        for value in ("70.09", "70.55", "69.27", "67.11", "-0.14", "0.01",
                      "BN recalibration", "0.287 ± 0.006"):
            self.assertIn(value, section)

    def test_replay_and_packaging(self):
        replay, checklist = self.readme.split("## Reproducing one main comparison on CPU")[1].split("## Submission packaging checklist")
        self.assertIn("±1.0 pp", replay)
        self.assertIn("- [ ] `scripts/study2_stabilization.py`", checklist)


class Study2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = SCRIPT.read_text(encoding="utf-8-sig")
        cls.tree = ast.parse(cls.source)
        cls.module = {"__file__": str(SCRIPT), "__name__": "study2"}
        exec(compile(cls.tree, str(SCRIPT), "exec"), cls.module)

    def test_source(self):
        self.assertTrue(SCRIPT.is_file())
        self.assertIsInstance(self.tree, ast.Module)

    def test_intervals(self):
        for n, critical in ((3, 4.302652729911275), (5, 2.7764451051977987)):
            result = self.module["paired_stats"](range(n))
            mean = (n-1)/2
            margin = critical * math.sqrt((n+1)/12)
            self.assertAlmostEqual(result["t_crit"], critical, places=9)
            self.assertAlmostEqual(result["ci95_low"], mean-margin, places=9)
            self.assertAlmostEqual(result["ci95_high"], mean+margin, places=9)

    def test_protocol(self):
        m = self.module
        self.assertEqual(m["SEEDS"], (0, 1, 2, 3, 4))
        self.assertTrue(m["drop_last"])
        self.assertEqual(m["UPDATES"], 1560)
        self.assertEqual(m["SETTINGS"], {"resnet": {"temperature": 2, "alpha": .25},
                                         "clip": {"temperature": 4, "alpha": .25}})
        self.assertIn("CosineAnnealingLR", self.source)
        self.assertIn("model.block[4].weight.data.zero_()", self.source)
        self.assertIn("model.use_skip and model.zero_init_residual", self.source)

    def test_test_split_isolation(self):
        functions = {n.name: ast.unparse(n) for n in self.tree.body if isinstance(n, ast.FunctionDef)}
        for token in ("test_batch", "cifar-10-python.tar.gz", "tarfile.open", "pickle.load"):
            self.assertEqual([name for name, code in functions.items() if token in code], ["final_test"])
        self.assertIn("test_list = []", functions["inputs"])
        for phase in ("diagnose", "train_val"):
            self.assertNotIn("final_test", functions[phase])

    def test_output_names(self):
        paths = [n for n in ast.walk(self.tree) if isinstance(n, ast.BinOp)
                 and isinstance(n.op, ast.Div) and isinstance(n.left, ast.Name)
                 and n.left.id in ("REPORTS", "FIGURES")]
        self.assertEqual(len(paths), 6)
        for path in paths:
            name = ast.unparse(path.right).strip("f'\"")
            if name == "experiment_summary.json":
                self.assertIn("read(REPORTS /", self.source)
            else:
                self.assertTrue(name.startswith("study2_"), name)

    def test_paired_interaction(self):
        stats = self.module["paired_stats"]
        data = {a: {"hard": stats([60, 61, 62]), "resnet": stats(values), "clip": stats([61, 62, 63])}
                for a, values in (("plain", [61, 63, 65]), ("skip", [64, 63, 64]))}
        result = self.module["comparison"](data)["interaction_pp"]["skip"]["resnet"]
        self.assertEqual(list(result["values_by_seed"].values()), [3, 0, -1])
