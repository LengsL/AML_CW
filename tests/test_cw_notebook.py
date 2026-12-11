import ast
import json
import unittest
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "COMP4132.ipynb"


class CourseworkNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        cls.sources = {
            index: "".join(cell["source"])
            for index, cell in enumerate(notebook["cells"])
            if cell["cell_type"] == "code"
        }
        cls.trees = {
            index: ast.parse(source, filename=f"{NOTEBOOK.name} cell {index}")
            for index, source in cls.sources.items()
        }

    def test_notebook_json_and_code_cells_parse(self):
        self.assertTrue(self.trees)

    def test_final_test_uses_defined_archive_hash_helper(self):
        functions = {
            node.name: node
            for tree in self.trees.values()
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
        }
        self.assertIn("file_sha256", functions)
        self.assertTrue(any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "file_sha256"
            and any(
                isinstance(arg, ast.Name) and arg.id == "archive_path"
                for arg in node.args
            )
            for node in ast.walk(functions["evaluate_final_test"])
        ))
        for source in self.sources.values():
            self.assertNotIn("sha256_file", source)

    def test_figure_export_validates_coursework_root(self):
        for source in self.sources.values():
            self.assertNotIn("cifar10_distillation.ipynb", source)
        export_blocks = [
            node
            for tree in self.trees.values()
            for node in ast.walk(tree)
            if isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "EXPORT_FIGURES"
        ]
        self.assertEqual(len(export_blocks), 1)
        block = ast.unparse(export_blocks[0])
        self.assertIn("requirement.txt", block)
        self.assertIn("notebooks", block)
        self.assertIn(".is_file()", block)
        self.assertIn(".is_dir()", block)
        self.assertIn(".glob('*.ipynb')", block)
        self.assertIn("raise RuntimeError", block)

    def test_cuda_precision_with_modern_and_legacy_backends(self):
        tree = next(
            self.trees[index] for index, source in self.sources.items()
            if '"matmul_fp32_precision"' in source
        )
        blocks = [
            node for node in tree.body
            if isinstance(node, ast.If)
            and ast.unparse(node.test) == "DEVICE.type == 'cuda'"
        ]
        self.assertEqual(len(blocks), 2)
        self.assertIn("hasattr(", ast.unparse(blocks[0]))
        self.assertIn("getattr(", ast.unparse(blocks[1]))
        code = compile(ast.Module(body=blocks, type_ignores=[]), "<cuda blocks>", "exec")
        for modern in (True, False):
            with self.subTest(modern=modern):
                if modern:
                    matmul = SimpleNamespace(fp32_precision="tf32")
                    conv = SimpleNamespace(fp32_precision="tf32")
                    cudnn = SimpleNamespace(fp32_precision="tf32", conv=conv)
                    backends = SimpleNamespace(fp32_precision="tf32")
                else:
                    matmul = SimpleNamespace(allow_tf32=True)
                    cudnn = SimpleNamespace(allow_tf32=True)
                    backends = SimpleNamespace()
                backends.cuda = SimpleNamespace(matmul=matmul)
                backends.cudnn = cudnn
                cuda = SimpleNamespace(
                    mem_get_info=lambda device: (1, 2),
                    get_device_name=lambda device: "Stub GPU",
                )
                namespace = {
                    "DEVICE": SimpleNamespace(type="cuda"),
                    "torch": SimpleNamespace(backends=backends, cuda=cuda),
                    "print": lambda *args: None,
                }
                exec(code, namespace)
                if modern:
                    for backend in (backends, matmul, cudnn, conv):
                        self.assertEqual(backend.fp32_precision, "ieee")
                else:
                    self.assertIs(matmul.allow_tf32, False)
                    self.assertIs(cudnn.allow_tf32, False)
                self.assertEqual(namespace["gpu"]["matmul_fp32_precision"], "ieee")
                self.assertEqual(namespace["gpu"]["convolution_fp32_precision"], "ieee")

    def test_readme_references_existing_notebook(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("notebooks/COMP4132.ipynb", readme)
        self.assertTrue(NOTEBOOK.is_file())
        self.assertNotIn("cifar10_distillation.ipynb", readme)

    def test_gitignore_contains_python_and_notebook_caches(self):
        entries = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        self.assertIn(".ipynb_checkpoints/", entries)
        self.assertIn("__pycache__/", entries)


    def test_cache_default_and_cpu_thread_override(self):
        assignments = {target.id: node for tree in self.trees.values()
                       for node in tree.body if isinstance(node, ast.Assign)
                       for target in node.targets if isinstance(target, ast.Name)}
        self.assertIn(assignments["USE_DISK_CACHE"], self.trees[1].body)
        self.assertIn(assignments["NUM_THREADS"], self.trees[3].body)
        thread_call = next(node for node in self.trees[3].body
                           if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                           and ast.unparse(node.value.func) == "torch.set_num_threads")
        code = compile(ast.Module(
            body=[assignments["USE_DISK_CACHE"], assignments["NUM_THREADS"], thread_call],
            type_ignores=[],
        ), "<startup configuration>", "exec")
        for env, cache, threads in (({}, False, 4),
                                    ({"AML_USE_CACHE": "1", "AML_NUM_THREADS": "2"}, True, 2),
                                    ({"AML_NUM_THREADS": "0"}, False, 1)):
            with self.subTest(env=env):
                calls = []
                namespace = {
                    "os": SimpleNamespace(environ=env),
                    "torch": SimpleNamespace(get_num_threads=lambda: 12, set_num_threads=calls.append),
                }
                exec(code, namespace)
                self.assertIs(namespace["USE_DISK_CACHE"], cache)
                self.assertEqual(calls, [threads])

    def test_evaluate_and_epoch_history_include_validation_metrics(self):
        functions = {node.name: node for node in self.trees[26].body
                     if isinstance(node, ast.FunctionDef)}
        evaluate = functions["evaluate"]
        self.assertIn("torch.inference_mode()", [ast.unparse(node) for node in evaluate.decorator_list])
        result = next(node.value for node in evaluate.body if isinstance(node, ast.Return))
        self.assertEqual({key.value for key in result.keys}, {"correct", "total", "accuracy", "loss"})
        self.assertIn("F.cross_entropy(logits, y, reduction='sum')", ast.unparse(evaluate))

        train_run = functions["train_run"]
        epoch_loop = next(node for node in train_run.body if isinstance(node, ast.For))
        self.assertEqual(ast.unparse(epoch_loop.target), "(epoch, rows)")
        epoch_source = ast.unparse(epoch_loop)
        self.assertLess(epoch_source.index("elapsed ="), epoch_source.index("evaluate(model, val_images, val_targets)"))
        self.assertIn("'val_loss': validation['loss']", epoch_source)
        self.assertIn("'val_accuracy': validation['accuracy']", epoch_source)

    def test_full_analysis_references_all_figures_and_reports(self):
        names = {node.value for node in ast.walk(self.trees[31])
                 if isinstance(node, ast.Constant) and isinstance(node.value, str)}
        self.assertTrue({
            "test_accuracy.png", "test_paired_gains.png", "test_architecture_effect.png",
            "validation_clip_diagnostic.png", "tuning_heatmap.png", "learning_curves.png",
            "teacher_diagnostics.png", "experiment_summary.json", "report_tables.md",
        }.issubset(names))

    def test_tuning_summary_flows_into_report_and_figures(self):
        tuning = [node for node in ast.walk(self.trees[28]) if isinstance(node, ast.Assign)
                  and any(isinstance(target, ast.Name) and target.id == "tuning_summary"
                          for target in node.targets)]
        self.assertEqual(len(tuning), 1)
        self.assertIn("tuning_stage['tuning_summary']", ast.unparse(tuning[0]))
        for function in ("build_report_markdown", "show_figures"):
            calls = [node for node in ast.walk(self.trees[31]) if isinstance(node, ast.Call)
                     and isinstance(node.func, ast.Name) and node.func.id == function]
            self.assertEqual(len(calls), 1)
            self.assertIn("tuning_summary", [ast.unparse(arg) for arg in calls[0].args])

    def assert_diagnostic_scope(self, text):
        for phrase in (
            "What this diagnostic can tell us", "true-class logits", "tied top-1 maxima",
            "per-row logit multisets", "softmax entropy", "T in {1, 2, 4, 8}",
            "semantically aligned secondary-class probabilities", "entropy regularization",
            "What this diagnostic cannot tell us", "internal layer representations",
            "feature-retention mechanism", "only on common validation",
            "official test isolation", "ResNet-18 or deeper architectures",
        ):
            self.assertIn(phrase, text)

    def test_markdown_documents_hypothesis_fairness_and_diagnostic_scope(self):
        cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
        for index, phrases in {
            17: ("Pre-registered hypothesis", "40,618 parameters", "10,324,480 conv/linear MACs",
                 "8,192 elementwise residual additions", "less than 0.08%", "gradient flow",
                 "low-level feature reuse", "KD minus Hard", "non-zero Skip gain minus Plain gain",
                 "Reconsideration criteria", "near-zero interaction", "inconsistent signs across seeds",
                 "general optimization", "fails to reduce", "secondary-class correspondence"),
            21: ("raw pre-softmax logits", "ResNet-18 linear probe",
                 "exp(logit_scale) * cosine_similarity", "eight-configuration validation tuning budget",
                 "T in {1, 2, 4, 8}", "alpha in {0.25, 0.5}", "temperature softmax",
                 "T^2", "(T*, alpha*)", "held fixed across Plain and Skip CNNs"),
        }.items():
            self.assertEqual(cells[index]["cell_type"], "markdown")
            for phrase in phrases:
                self.assertIn(phrase, "".join(cells[index]["source"]))
        self.assertEqual(cells[23]["cell_type"], "markdown")
        self.assert_diagnostic_scope("".join(cells[23]["source"]))

    def test_teacher_logit_stats_are_computed_reported_and_cache_versioned(self):
        function = next(node for node in self.trees[16].body
                        if isinstance(node, ast.FunctionDef) and node.name == "summarize_logits")
        metrics = next(node.value for node in function.body if isinstance(node, ast.Return))
        self.assertEqual({key.value for key in metrics.keys}, {
            "mean", "std", "min", "max", "mean_row_std", "mean_top1_top2_margin",
        })
        self.assertTrue(all(isinstance(value, ast.Call) and ast.unparse(value.func) == "float"
                            for value in metrics.values))
        for expression in ("scores.astype(np.float64)", "scores.std(axis=1).mean()",
                           "np.partition(scores, -2, axis=1)",
                           "(top_two[:, 1] - top_two[:, 0]).mean()"):
            self.assertIn(expression, ast.unparse(function))
        self.assertIn("'logit_stats': {split: summarize_logits(logits[split]) for split in SCORED_SPLITS}",
                      ast.unparse(self.trees[16]))
        display_summary = self.sources[16].split("display(split_metadata)", 1)[1]
        self.assertIn('"logit_stats"', display_summary)
        self.assertIn("SCORED_SPLITS = ('student', 'val')", ast.unparse(self.trees[5]))
        self.assertIn("teacher_cache_key = json_digest({'schema': 2,", ast.unparse(self.trees[5]))

    def test_report_includes_hypothesis_teacher_score_scale_and_diagnostic_scope(self):
        function = next(node for node in self.trees[31].body
                        if isinstance(node, ast.FunctionDef) and node.name == "build_report_markdown")
        literals = "\n".join(node.value for node in ast.walk(function)
                             if isinstance(node, ast.Constant) and isinstance(node.value, str))
        for phrase in (
            "## Hypothesis and falsification criteria", "Pre-registered hypothesis",
            "Reconsideration criteria", "Teacher pre-softmax score scale", "Mean", "Overall SD",
            "Mean row SD", "Top1-Top2 margin", "[Min, Max]", "T^2",
            "CLIP secondary-class permutation",
        ):
            self.assertIn(phrase, literals)
        self.assert_diagnostic_scope(literals)
        self.assertIn("teacher_reports[name]['logit_stats']['student']", ast.unparse(function))

    def test_teacher_diagnostics_figure_plots_both_student_score_scale_metrics(self):
        function = next(node for node in self.trees[31].body
                        if isinstance(node, ast.FunctionDef) and node.name == "show_figures")
        panel = ast.unparse(function).split("fig, (accuracy_ax, scale_ax, entropy_ax)", 1)[1]
        panel = panel.split("finish(fig, 'teacher_diagnostics.png')", 1)[0]
        self.assertIn("plt.subplots(1, 3, figsize=(12.4, 4.1)", panel)
        self.assertIn("scale = report['logit_stats']['student']", panel)
        self.assertIn("scale_ax.bar(np.arange(2) + offset, "
                      "[scale['mean_row_std'], scale['mean_top1_top2_margin']]", panel)
        self.assertIn("scale_ax.bar_label(scale_bars", panel)


class CourseworkReadmeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.readme = (ROOT / "README.md").read_text(encoding="utf-8")
        cls.report = json.loads(
            (ROOT / "reports" / "experiment_summary.json").read_text(encoding="utf-8")
        )

    def test_readme_records_published_provenance_hashes(self):
        teachers = self.report["teacher_reports"]
        splits = self.report["splits"]
        hashes = {
            "experiment_sha256": self.report["experiment_sha256"],
            "cifar-10-python.tar.gz": (
                "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce"
            ),
            "IMAGENET1K_V1": teachers["resnet18_linear"]["checkpoint"]["sha256"],
            "OpenAI CLIP ViT-B/32": teachers["clip_zeroshot"]["checkpoint"]["sha256"],
            "image_and_target_sha256": splits["image_and_target_sha256"],
        }
        for split in ("pool", "student", "val"):
            hashes[f"`{split}`"] = splits["splits"][split]["sha256"]
        for label, digest in hashes.items():
            with self.subTest(artifact=label):
                self.assertTrue(any(
                    label in line and f"`{digest}`" in line
                    for line in self.readme.splitlines()
                ), f"Missing published hash for {label}")

    def test_readme_records_experiment_seeds(self):
        seeds = {
            "SPLIT_SEED": self.report["splits"]["split_seed"],
            "STUDENT_SEED": self.report["splits"]["student_seed"],
            "HEAD_SEED": self.report["teacher_reports"]["resnet18_linear"]["probe"]["seed"],
            "CHECK_SEED": 42,
            "TUNING_SEED": 13,
            "MAIN_SEEDS": (0, 1, 2),
            "ORDER_SEED_OFFSET": 10000,
            "DIAGNOSTIC_SEED": 31415,
        }
        for name, value in seeds.items():
            with self.subTest(seed=name):
                self.assertIn(f"{name}={value}", self.readme.splitlines())

    def test_readme_lists_each_main_accuracy_by_split_and_seed(self):
        methods = {"hard": "Hard only", "resnet": "ResNet-18", "clip": "CLIP ViT-B/32"}
        for key, heading in (
            ("validation_comparison", "Common validation (5,000 images)"),
            ("test_comparison", "Official test (10,000 images)"),
        ):
            marker = f"#### {heading}\n"
            self.assertIn(marker, self.readme)
            section = self.readme.split(marker, 1)[1].split("\n###", 1)[0]
            for arch, runs in self.report[key]["accuracy_percent"].items():
                for method, values in runs.items():
                    with self.subTest(split=key, architecture=arch, supervision=method):
                        by_seed = values["values_by_seed"]
                        accuracies = [f"{by_seed[str(seed)]:.2f}" for seed in range(3)]
                        expected = [f"{arch.title()} CNN", methods[method], *accuracies]
                        self.assertIn("| " + " | ".join(expected) + " |", section)

    def test_readme_documents_cpu_replay_and_cache_recreation(self):
        for phrase in (
            "AML_CPU_REPLAY=1", "62.22%", "68.14%", "+5.92 pp", "1,580 updates",
            "Teammate verification sign-off", "Recreate caches", "AML_USE_CACHE=0",
            "AML_USE_CACHE=1", "AML_CACHE_DIR", "~/.cache/comp4132/run_cache/",
        ):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, self.readme)

    def test_readme_excludes_dataset_checkpoints_and_local_files_from_zip(self):
        self.assertIn("## Submission packaging checklist", self.readme)
        checklist = self.readme.split("## Submission packaging checklist", 1)[1]
        self.assertIn("Check that the archive excludes", checklist)
        exclusions = checklist.split("Check that the archive excludes", 1)[1]
        for phrase in (
            "CIFAR-10 tarball and extracted batches", "Public checkpoints",
            "`.pt`", "`.pth`", "`.cache/`", "`.git/`", "`12.11.md`",
        ):
            with self.subTest(exclusion=phrase):
                self.assertIn(phrase, exclusions)
