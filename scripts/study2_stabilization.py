"""Study 2. Runtime ML dependencies are loaded only by the CLI."""
import argparse
import copy
import hashlib
import itertools
import json
import math
import os
import statistics
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE_ROOT = Path(os.environ.get("AML_CACHE_DIR", Path.home() / ".cache" / "comp4132"))
FULL = CACHE_ROOT / "run_cache" / "full"
CACHE = FULL.parent / "study2"
REPORTS = ROOT / "reports"
FIGURES = ROOT / "figures"
DIAG = REPORTS / "study2_v1_diagnostics.json"
VAL = REPORTS / "study2_validation_summary.json"
SEEDS = (0, 1, 2, 3, 4)
ARCHITECTURES = ("plain", "skip", "skip_zero_init")
SUPERVISION = ("hard", "resnet", "clip")
SETTINGS = {"resnet": {"temperature": 2, "alpha": 0.25}, "clip": {"temperature": 4, "alpha": 0.25}}
TEACHERS = {"resnet": "resnet18_linear", "clip": "clip_zeroshot"}
SPLIT_SEED, STUDENT_SEED = 0, 2026
VAL_SIZE, STUDENT_SIZE = 5000, 10000
ORDER_SEED_OFFSET, BATCH_SIZE, EPOCHS = 10000, 128, 20
drop_last = True
UPDATES = EPOCHS * (STUDENT_SIZE // BATCH_SIZE)
CRITICAL = {2: 12.706204736432095, 3: 4.302652729911275, 4: 3.182446305284263, 5: 2.7764451051977987}


def paired_stats(values):
    by_seed = {str(i): float(x) for i, x in enumerate(values)}
    n = len(by_seed)
    mean = statistics.mean(by_seed.values())
    sd = statistics.stdev(by_seed.values())
    se = sd / math.sqrt(n)
    t = CRITICAL[n]
    return dict(n=n, mean=mean, sample_std=sd, se=se, t_crit=t,
                ci95_low=mean-t*se, ci95_high=mean+t*se, values_by_seed=by_seed)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value, binary=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        if binary:
            torch.save(value, stream)
        else:
            stream.write(json.dumps(value, indent=2, allow_nan=False).encode())
    os.replace(stream.name, path)


def state_hash(state):
    h = hashlib.sha256()
    for key, tensor in state.items():
        h.update(key.encode())
        h.update(tensor.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def setup(device):
    global torch, np, F, nn, DEVICE, StudentCNN
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import numpy as np
    import torch
    from torch import nn
    from torch.nn import functional as F
    DEVICE = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    torch.use_deterministic_algorithms(True)
    cudnn = torch.backends.cudnn
    cudnn.deterministic, cudnn.benchmark = True, False
    if hasattr(torch.backends, "fp32_precision"):
        torch.backends.fp32_precision = "ieee"
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        cudnn.conv.fp32_precision = "ieee"
    else:
        torch.backends.cuda.matmul.allow_tf32 = cudnn.allow_tf32 = False

    class StudentCNN(nn.Module):
        def __init__(self, use_skip, zero_init_residual=False):
            super().__init__()
            self.use_skip = use_skip
            self.zero_init_residual = zero_init_residual
            self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1, bias=False),
                                      nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2))
            self.block = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1, bias=False),
                                       nn.BatchNorm2d(32), nn.ReLU(),
                                       nn.Conv2d(32, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32))
            self.head = nn.Sequential(nn.Conv2d(32, 64, 3, padding=1, bias=False),
                                      nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
                                      nn.AvgPool2d(4, stride=4), nn.Flatten(), nn.Linear(256, 10))

        def forward(self, images):
            features = self.stem(images)
            block = self.block(features)
            return self.head(F.relu(block + features if self.use_skip else block))

    initial = StudentCNN(False).state_dict()
    for arch in ARCHITECTURES:
        model = initialize(arch, initial).eval()
        macs = []
        def count(layer, inputs, output):
            macs.append(output.numel() * layer.weight[0].numel())
        for layer in model.modules():
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                layer.register_forward_hook(count)
        with torch.no_grad():
            model(torch.zeros(1, 3, 32, 32, device=DEVICE))
        check(sum(p.numel() for p in model.parameters()) == 40618 and sum(macs) == 10324480, arch)


def initialize(arch, initial):
    model = StudentCNN(arch != "plain", arch == "skip_zero_init")
    model.load_state_dict(initial)
    if model.use_skip and model.zero_init_residual:
        model.block[4].weight.data.zero_()
    for key, tensor in model.state_dict().items():
        expected = torch.zeros_like(tensor) if model.zero_init_residual and key == "block.4.weight" else initial[key]
        check(torch.equal(tensor, expected), key)
    return model.to(DEVICE)


def inputs(v1):
    from torchvision.datasets import CIFAR10
    class CIFAR10Training(CIFAR10):
        test_list = []

    raw = CIFAR10Training(str(CACHE_ROOT / "data"), train=True, download=False)
    targets = np.asarray(raw.targets, dtype="<i8")
    h = hashlib.sha256(raw.data.tobytes())
    h.update(targets.tobytes())
    check(h.hexdigest() == v1["splits"]["image_and_target_sha256"], "Training data mismatch")
    ids = np.random.default_rng(SPLIT_SEED).permutation(len(targets))
    pool = ids[VAL_SIZE:]
    positions = np.random.default_rng(STUDENT_SEED).permutation(len(pool))
    splits = dict(pool=np.sort(pool), student=np.sort(pool[positions[:STUDENT_SIZE]]),
                  val=np.sort(ids[:VAL_SIZE]))
    for name, indices in splits.items():
        check(hashlib.sha256(indices.tobytes()).hexdigest() == v1["splits"]["splits"][name]["sha256"], name)
    matches = []
    for path in FULL.glob("teachers_*.npz"):
        meta = path.with_suffix(".json")
        if not meta.is_file():
            continue
        info = read(meta)
        reports = info["teacher_reports"]
        if info["reports_sha256"] != digest(reports) or path.stem != "teachers_" + info["cache_key"]:
            continue
        if any(reports[n]["logits_sha256"] != v1["teacher_reports"][n]["logits_sha256"]
               for n in TEACHERS.values()):
            continue
        scores = {}
        with np.load(path, allow_pickle=False) as archive:
            for method, name in TEACHERS.items():
                for split, size in (("student", STUDENT_SIZE), ("val", VAL_SIZE)):
                    array = archive[f"{name}_{split}"]
                    check(array.shape == (size, 10) and array.dtype == np.float32
                          and np.isfinite(array).all() and hashlib.sha256(array.tobytes()).hexdigest()
                          == reports[name]["logits_sha256"][split], f"Invalid logits {name} {split}")
                    scores[method, split] = torch.from_numpy(array).to(DEVICE)
        matches.append(scores)
    check(len(matches) == 1, "Expected one verified teacher cache")
    def data(indices):
        images = torch.from_numpy(raw.data[indices]).permute(0, 3, 1, 2).contiguous()
        return images.to(DEVICE, torch.float32).div_(255), torch.from_numpy(targets[indices]).to(DEVICE)
    return data(splits["student"]), data(splits["val"]), matches[0], splits["student"]


def difference(a, b):
    return paired_stats(x-y for x, y in zip(a["values_by_seed"].values(), b["values_by_seed"].values()))


def comparison(accuracy):
    gains = {a: {m: difference(methods[m], methods["hard"]) for m in TEACHERS}
             for a, methods in accuracy.items()}
    interactions = {a: {m: difference(gains[a][m], gains["plain"][m]) for m in TEACHERS}
                    for a in gains if a != "plain"}
    result = dict(accuracy_percent=accuracy, paired_gain_pp=gains, interaction_pp=interactions)
    if "skip_zero_init" in accuracy:
        result["zero_minus_skip_baseline_pp"] = difference(accuracy["skip_zero_init"]["hard"],
                                                           accuracy["skip"]["hard"])
    return result


def summarize(rows):
    metrics = {}
    for arch in dict.fromkeys(r["arch"] for r in rows):
        metrics[arch] = {}
        for method in SUPERVISION:
            runs = sorted((r for r in rows if r["arch"] == arch and r["method"] == method),
                          key=lambda r: r["seed"])
            check([r["seed"] for r in runs] == list(range(len(runs))), "Missing seeds")
            metrics[arch][method] = {key: paired_stats(r["metrics"][key] for r in runs)
                                     for key in runs[0]["metrics"]}
    result = comparison({a: {m: v["accuracy"] for m, v in methods.items()} for a, methods in metrics.items()})
    result.update(metrics=metrics, runs=rows)
    return result


def evaluate(model, data, scores=None, method=None):
    images, targets = data
    model.eval()
    signals = {}
    hooks = []
    if scores is not None:
        def capture(name):
            def hook(layer, args, output):
                signals.setdefault(name, []).append(output.detach())
            return hook
        hooks = [model.stem.register_forward_hook(capture("features")),
                 model.block.register_forward_hook(capture("block_out"))]
    with torch.no_grad():
        logits = torch.cat([model(batch) for batch in images.split(BATCH_SIZE)])
    for hook in hooks:
        hook.remove()
    result = dict(accuracy=100 * int((logits.argmax(1) == targets).sum()) / len(targets),
                  loss=F.cross_entropy(logits, targets).item())
    if scores is None:
        return result
    features, block = (torch.cat(signals[name]) for name in ("features", "block_out"))
    post = F.relu(block + features if model.use_skip else block)
    for name, tensor in (("features", features), ("block_out", block), ("post_relu", post)):
        result[name+"_mean"] = tensor.mean().item()
        result[name+"_rms"] = tensor.square().mean().sqrt().item()
        if name != "block_out":
            result[name+"_sparsity"] = (tensor == 0).float().mean().item()
    result["rms_ratio"] = result["block_out_rms"] / result["features_rms"]
    for teacher in TEACHERS:
        z = scores[teacher, "val"]
        result[f"agreement_with_{teacher}_pct"] = 100 * (z.argmax(1) == logits.argmax(1)).float().mean().item()
        if method in ("hard", teacher):
            result[f"kl_from_teacher_T1_{teacher}"] = F.kl_div(
                logits.log_softmax(1), z.softmax(1), reduction="batchmean").item()
    return result


def crashes(v1):
    result = {}
    for seed in map(str, SEEDS[:3]):
        jumps, losses = {}, {}
        for arch, methods in v1["learning_curves"].items():
            for method, curve in methods.items():
                name = f"{arch}/{method}"
                acc = [r["validation_accuracy_percent"]["values_by_seed"][seed] for r in curve]
                loss = [r["training_loss"]["values_by_seed"][seed] for r in curve]
                jumps[name] = [acc[i]-acc[i-1] for i in range(9, 20)]
                worst = min(range(9, 20), key=lambda i: acc[i]-acc[i-1])
                losses[name] = dict(monotonic=all(b <= a for a, b in zip(loss, loss[1:])),
                                    worst_epoch=worst+1, val_jump_pp=acc[worst]-acc[worst-1],
                                    loss_change=loss[worst]-loss[worst-1], spike=loss[worst]>loss[worst-1])
        result[seed] = dict(jumps_pp=jumps, loss_checks=losses, correlations={
            f"{a} vs {b}": statistics.correlation(jumps[a], jumps[b])
            if statistics.stdev(jumps[a]) and statistics.stdev(jumps[b]) else None
            for a, b in itertools.combinations(jumps, 2)})
    return result


def diagnose(v1):
    fit, val, scores, _ = inputs(v1)
    expected = [(a, m, s, SETTINGS.get(m, {}).get("temperature"), SETTINGS.get(m, {}).get("alpha", 0.0))
                for a, s, m in itertools.product(ARCHITECTURES[:2], SEEDS[:3], SUPERVISION)]
    candidates = []
    for path in FULL.glob("stage_main_*.pt"):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        states = payload["main_states"]
        if set(states) != set(expected) or path.stem != "stage_main_" + payload["cache_key"]:
            continue
        runs = payload["main_runs"]
        if len(runs) == 18 and all(state_hash(states[spec]) == row["checkpoint_sha256"]
                                   for spec, row in zip(states, runs)):
            candidates.append(states)
    check(len(candidates) == 1, "Expected one verified V1 main stage")
    before, after = [], []
    for (arch, method, seed, _, _), state in candidates[0].items():
        model = StudentCNN(arch == "skip")
        model.load_state_dict(state)
        model.to(DEVICE).eval().requires_grad_(False)
        row = dict(arch=arch, method=method, seed=seed, checkpoint_sha256=state_hash(state))
        metrics = evaluate(model, val, scores, method)
        saved = v1["validation_comparison"]["accuracy_percent"][arch][method]["values_by_seed"][str(seed)]
        check(math.isclose(metrics["accuracy"], saved, abs_tol=1e-9), str(row))
        before.append(dict(row, metrics=metrics))
        calibrated = copy.deepcopy(model)
        for layer in calibrated.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.reset_running_stats()
                layer.momentum = None
                layer.train()
        with torch.no_grad():
            for batch in fit[0].split(BATCH_SIZE):
                calibrated(batch)
        calibrated.eval()
        check(all(torch.equal(a, b) for a, b in zip(model.parameters(), calibrated.parameters())), str(row))
        after.append(dict(row, metrics=evaluate(calibrated, val, scores, method)))
    save(DIAG, dict(v1_sha256=digest(v1), before=summarize(before), after=summarize(after),
                    crash_checks=crashes(v1)))


def plan(seed, ids):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        initial = StudentCNN(False).state_dict()
    generator = torch.Generator().manual_seed(ORDER_SEED_OFFSET + seed)
    count = STUDENT_SIZE // BATCH_SIZE * BATCH_SIZE
    order = torch.stack([torch.randperm(STUDENT_SIZE, generator=generator)[:count] for _ in range(EPOCHS)])
    return initial, order, hashlib.sha256(ids[order.numpy()].tobytes()).hexdigest()


def train_run(arch, method, seed, fit, val, scores, ids, schedule):
    initial, order, expected = schedule
    model = initialize(arch, initial)
    initial_hash = state_hash(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20, eta_min=1e-5)
    consumed = hashlib.sha256()
    history, updates = [], 0
    for epoch, indices in enumerate(order, 1):
        model.train()
        start = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        losses = []
        for batch in indices.split(BATCH_SIZE):
            consumed.update(ids[batch.numpy()].tobytes())
            index = batch.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            logits = model(fit[0][index])
            loss = F.cross_entropy(logits, fit[1][index])
            if method != "hard":
                t = SETTINGS[method]["temperature"]
                alpha = SETTINGS[method]["alpha"]
                soft = F.kl_div((logits/t).log_softmax(1), (scores[method, "student"][index]/t).softmax(1),
                                reduction="batchmean")
                loss = (1-alpha)*loss + alpha*t**2*soft
            loss.backward()
            optimizer.step()
            updates += 1
            losses.append(loss.item())
        scheduler.step()
        seconds = time.perf_counter()-start
        validation = evaluate(model, val)
        history.append(dict(epoch=epoch, lr=lr, train_loss=statistics.mean(losses), train_seconds=seconds,
                            val_loss=validation["loss"], val_accuracy=validation["accuracy"]))
    check(updates == UPDATES and consumed.hexdigest() == expected, "Schedule mismatch")
    state = {k: v.cpu() for k, v in model.state_dict().items()}
    row = dict(arch=arch, method=method, seed=seed, updates=updates, order_sha256=consumed.hexdigest(),
               initial_sha256=initial_hash, checkpoint_sha256=state_hash(state), history=history,
               sensitivity_best_val=max(r["val_accuracy"] for r in history),
               metrics=evaluate(model, val, scores, method))
    return row, state


def stages(v1, training=False):
    fit, val, scores, ids = inputs(v1)
    config = dict(seeds=SEEDS, architectures=ARCHITECTURES, supervision=SUPERVISION, settings=SETTINGS,
                  epochs=EPOCHS, batch_size=BATCH_SIZE, drop_last=drop_last, updates=UPDATES,
                  order_offset=ORDER_SEED_OFFSET, optimizer="AdamW", lr=1e-3, weight_decay=1e-4,
                  scheduler="CosineAnnealingLR", eta_min=1e-5, endpoint=20, splits=v1["splits"]["splits"],
                  logits={k: v["logits_sha256"] for k, v in v1["teacher_reports"].items()})
    key = digest(config)
    schedules = {s: plan(s, ids) for s in SEEDS}
    rows, states = [], []
    for arch in ARCHITECTURES:
        path = CACHE / f"study2_stage_{arch}_{key}.pt"
        specs = list(itertools.product(SUPERVISION, SEEDS))
        if path.exists():
            stage = torch.load(path, map_location="cpu", weights_only=True)
        else:
            check(training, f"Missing {path}")
            runs = [train_run(arch, m, s, fit, val, scores, ids, schedules[s]) for m, s in specs]
            stage = dict(key=key, runs=runs, rows_sha256=digest([r for r, _ in runs]))
            save(path, stage, binary=True)
        runs = stage["runs"]
        check(stage["key"] == key and len(runs) == 15 and stage["rows_sha256"] == digest(
            [r for r, _ in runs]), str(path))
        for (method, seed), (row, state) in zip(specs, runs):
            initial, _, order_hash = schedules[seed]
            check((row["arch"], row["method"], row["seed"]) == (arch, method, seed)
                  and row["updates"] == UPDATES and row["order_sha256"] == order_hash
                  and row["initial_sha256"] == state_hash(initialize(arch, initial).state_dict())
                  and row["checkpoint_sha256"] == state_hash(state)
                  and [r["epoch"] for r in row["history"]] == list(range(1, 21))
                  and row["metrics"]["accuracy"] == row["history"][-1]["val_accuracy"], str(path))
            rows.append(row)
            states.append(state)
    summary = summarize(rows)
    summary["config"] = config
    summary["study2_protocol_sha256"] = digest(dict(config=config, rows=rows))
    return summary, states


def train_val(v1):
    save(VAL, stages(v1, training=True)[0])


def final_test(v1):
    import pickle
    import tarfile
    diagnostics, validation = read(DIAG), read(VAL)
    check(diagnostics["v1_sha256"] == digest(v1) and len(diagnostics["after"]["runs"]) == 18, "Diagnostics")
    verified, states = stages(v1)
    check(digest(verified) == digest(validation), "Study 2 protocol mismatch")
    output = REPORTS / "study2_summary.json"
    if output.exists():
        summary = read(output)
        check(summary["study2_protocol_sha256"] == verified["study2_protocol_sha256"], "Existing test results")
    else:
        archive = CACHE_ROOT / "data" / "cifar-10-python.tar.gz"
        with archive.open("rb") as stream:
            check(hashlib.file_digest(stream, "sha256").hexdigest() ==
                  "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce", "Archive hash")
        with tempfile.TemporaryDirectory() as directory, tarfile.open(archive) as tar:
            path = Path(directory) / "test_batch"
            path.write_bytes(tar.extractfile("cifar-10-batches-py/test_batch").read())
            with path.open("rb") as stream:
                raw = pickle.load(stream, encoding="latin1")
        images = torch.from_numpy(raw["data"]).reshape(10000, 3, 32, 32).to(DEVICE, torch.float32).div_(255)
        targets = torch.tensor(raw["labels"], device=DEVICE)
        check(targets.shape == (10000,), "Test labels")
        rows = []
        for row, state in zip(verified["runs"], states):
            model = StudentCNN(row["arch"] != "plain")
            model.load_state_dict(state)
            rows.append(dict(arch=row["arch"], method=row["method"], seed=row["seed"],
                             metrics=evaluate(model.to(DEVICE), (images, targets))))
        summary = dict(diagnostics=diagnostics, validation=validation, test=summarize(rows),
                       study2_protocol_sha256=verified["study2_protocol_sha256"])
        save(output, summary)
    publish(v1, summary)


def publish(v1, summary):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    old = comparison({a: {m: paired_stats(r["values_by_seed"].values()) for m, r in methods.items()}
                      for a, methods in v1["test_comparison"]["accuracy_percent"].items()})
    test, val = summary["test"], summary["validation"]
    before, after = (summary["diagnostics"][k] for k in ("before", "after"))
    names = dict(plain="Plain", skip="Skip", skip_zero_init="Zero-init", hard="Hard",
                 resnet="ResNet", clip="CLIP")
    colors = ("#0072B2", "#D55E00", "#009E73")
    markers = ("o", "s", "^")
    styles = ("-", "--", ":")
    lines = ["# Study 2", "", "*V1 test results motivated the frozen Study 2 stabilization protocol; "
             "teacher hyperparameters were not re-tuned and Study 2 was evaluated on the official test "
             "set in a single confirmatory pass.*", "", "Final epoch 20. Mean ± sample SD [95% t-CI]. "
             "V1 uses three seeds and Study 2 uses five.", ""]
    def fmt(s):
        return f'{s["mean"]:.2f} ± {s["sample_std"]:.2f} [{s["ci95_low"]:.2f}, {s["ci95_high"]:.2f}]'

    def table(title, header, rows):
        lines.extend([f"## {title}", "", "| " + " | ".join(header) + " |",
                      "| " + " | ".join(["---"] * len(header)) + " |"])
        lines.extend("| " + " | ".join(row) + " |" for row in rows)
        lines.append("")

    for key, label in (("accuracy_percent", "Test accuracy (%)"), ("paired_gain_pp", "KD gains (pp)"),
                       ("interaction_pp", "Architecture gain minus Plain gain (pp)")):
        table(label, ["Architecture", "Supervision", "V1", "Study 2"],
              ([names[a], names[m], fmt(old[key][a][m]) if a in old[key] else "—", fmt(s)]
               for a, methods in test[key].items() for m, s in methods.items()))
    table("Frozen V1 validation accuracy (%)", ["Architecture", "Supervision", "Before BN", "After BN"],
          ([names[a], names[m], fmt(before["accuracy_percent"][a][m]), fmt(after["accuracy_percent"][a][m])]
           for a, m in itertools.product(ARCHITECTURES[:2], SUPERVISION)))
    table("Validation branch signals and teacher fidelity",
          ["Study", "Architecture", "Supervision", "RMS ratio", "ReLU zeros (%)", "ResNet agreement (%)",
           "CLIP agreement (%)", "KL at T=1 (nats)"],
          ([label, names[a], names[m], f'{r["rms_ratio"]["mean"]:.3f}',
            f'{100*r["post_relu_sparsity"]["mean"]:.2f}',
            f'{r["agreement_with_resnet_pct"]["mean"]:.2f}', f'{r["agreement_with_clip_pct"]["mean"]:.2f}',
            ", ".join(f'{names[t]} {r["kl_from_teacher_T1_"+t]["mean"]:.3f}'
                      for t in TEACHERS if m in ("hard", t))]
           for label, data in (("V1 before", before), ("V1 after", after), ("Study 2", val))
           for a, methods in data["metrics"].items() for m, r in methods.items()))
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .18, "axes.axisbelow": True})
    def figure(height):
        return plt.subplots(1, 2, figsize=(11.8, height), layout="constrained")

    def finish(fig, filename, caption):
        FIGURES.mkdir(exist_ok=True)
        fig.savefig(FIGURES / f"study2_{filename}.png", dpi=220)
        plt.close(fig)
        lines.extend([f"**{filename.replace('_', ' ').title()}**", "", caption, ""])

    def dots(ax, x, stat, color, label=None):
        mean = stat["mean"]
        values = list(stat["values_by_seed"].values())
        ax.scatter(x + np.linspace(-.07, .07, len(values)), values, color=color, alpha=.55, s=15)
        ax.errorbar(x, mean, yerr=stat["ci95_high"]-mean, fmt="D", color=color,
                    markersize=4, capsize=3, label=label)

    fig, (left, right) = figure(4.4)
    groups = list(itertools.product(ARCHITECTURES[:2], SUPERVISION))
    for i, (a, m) in enumerate(groups):
        for j, data in enumerate((before, after)):
            dots(left, i + .28*j, data["accuracy_percent"][a][m], colors[j],
                 ("Before", "After")[j] if i == 0 else None)
    left.set_xticks(np.arange(6)+.14, [f"{names[a]}\n{names[m]}" for a, m in groups])
    left.set_ylabel("Validation accuracy (%)")
    left.legend()
    sd = [", ".join(f'{data["interaction_pp"]["skip"][m]["sample_std"]:.2f}' for m in TEACHERS)
          for data in (before, after)]
    left.set_title(f"V1 BN recalibration · interaction SD (pp)\nResNet, CLIP   {sd[0]} → {sd[1]}")
    for i, a in enumerate(ARCHITECTURES):
        for j, m in enumerate(SUPERVISION):
            r = val["metrics"][a][m]
            right.scatter(r["rms_ratio"]["mean"], 100*r["post_relu_sparsity"]["mean"],
                          color=colors[i], marker=markers[j], s=55)
    right.set(xlabel="Block RMS / feature RMS", ylabel="Post-ReLU zeros (%)", title="Study 2 validation signals")
    handles = [Line2D([], [], color=colors[i], label=names[a]) for i, a in enumerate(ARCHITECTURES)]
    handles += [Line2D([], [], color="black", marker=markers[j], linestyle="", label=names[m])
                for j, m in enumerate(SUPERVISION)]
    right.legend(handles=handles, ncol=2, loc="best")
    finish(fig, "v1_causal_diagnostics", "Frozen V1 weights with original and recalibrated BN buffers. "
           "Diamonds show means with 95% t-CIs. The right panel shows Study 2 architecture and supervision means.")
    fig, (left, right) = figure(4.5)
    for ax, key, arches in ((left, "accuracy_percent", ARCHITECTURES),
                            (right, "interaction_pp", ARCHITECTURES[1:])):
        groups = list(itertools.product(arches, SUPERVISION if ax is left else TEACHERS))
        for i, (a, m) in enumerate(groups):
            for j, data in enumerate((old, test)):
                if a in data[key]:
                    dots(ax, i+.3*j, data[key][a][m], colors[j], ("V1", "Study 2")[j] if i == 0 else None)
        ax.set_xticks(np.arange(len(groups))+.15, [f"{names[a]}\n{names[m]}" for a, m in groups],
                      rotation=35 if ax is left else 0, ha="right" if ax is left else "center")
        ax.legend()
    left.set_ylabel("Official test accuracy (%)")
    right.set_ylabel("KD gain minus Plain gain (pp)")
    right.axhline(0, color="grey", linestyle="--")
    finish(fig, "variance_comparison", "Official test seed values and means with 95% t-CIs. "
           "Interactions subtract the paired Plain KD gain from each residual architecture's gain.")
    fig, (left, right) = figure(4.4)
    epochs = np.arange(1, 21)
    for i, a in enumerate(ARCHITECTURES):
        for j, m in enumerate(SUPERVISION):
            history = np.array([[e["val_accuracy"] for e in r["history"]] for r in val["runs"]
                                if r["arch"] == a and r["method"] == m])
            mean, sd = history.mean(0), history.std(0, ddof=1)
            left.plot(epochs, mean, color=colors[i], linestyle=styles[j])
            left.fill_between(epochs, mean-sd, mean+sd, color=colors[i], alpha=.06)
            if m in TEACHERS:
                x = val["metrics"][a][m][f"agreement_with_{m}_pct"]["mean"]
                right.scatter(x, test["accuracy_percent"][a][m]["mean"], color=colors[i],
                              marker=markers[j], s=60)
    left.set(xlabel="Epoch", ylabel="Validation accuracy (%)")
    left.legend(handles=handles[:3]+[Line2D([], [], color="black", linestyle=styles[j], label=names[m])
                                    for j, m in enumerate(SUPERVISION)], ncol=2)
    right.set(xlabel="Validation agreement with assigned teacher (%)", ylabel="Official test accuracy (%)")
    right.legend(handles=handles[:3]+handles[4:], ncol=2)
    finish(fig, "learning_curves_and_fidelity", "Validation means and sample SD across five seeds. "
           "Each fidelity point pairs mean validation agreement with mean final test accuracy.")
    (REPORTS / "study2_report_tables.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    phases = {"diagnose": diagnose, "train-val": train_val, "final-test": final_test}
    parser.add_argument("--phase", choices=phases, required=True)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    v1 = read(REPORTS / "experiment_summary.json")
    check(v1["tuning_summary"]["chosen"] == SETTINGS, "V1 settings mismatch")
    setup(args.device)
    phases[args.phase](v1)


if __name__ == "__main__":
    main()
