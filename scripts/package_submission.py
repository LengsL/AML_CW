"""Build and verify the lean coursework code submission archive."""
import argparse
import json
from pathlib import Path
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
# Strictly code, README, dependencies, CPU verification record, and minimal
# runtime inputs required by study2_stabilization.py / cited in the report.
FILES = """notebooks/COMP4132.ipynb
scripts/study2_stabilization.py
verification/COMP4132_CPU_replay_executed.ipynb
README.md
requirement.txt
reports/experiment_summary.json
reports/report_tables.md""".splitlines()
FORBIDDEN = """cifar-10 .pt .pth .ckpt .safetensors _logits.npy _logits.npz
.cache __pycache__ .ipynb_checkpoints .git/ 12.11.md 12.25.md comp4132_coursework.pdf
issuesheet presentation_plan_8slides.md individual_report_fact_pack.md group_report_draft.md
.html .pptx""".split()


def validate_archive_members(members: list[str]):
    for member in members:
        name = member.lower().replace("\\", "/")
        if (":" in name or any(part in ("", ".", "..") for part in name.rstrip("/").split("/"))
                or any(pattern in name for pattern in FORBIDDEN)):
            raise ValueError(f"Forbidden archive path: {member}")


def build_submission(group_id, out):
    if not group_id or any(c in group_id for c in '/\\:*?"<>|'):
        raise ValueError("Expected a single folder name")
    members = [f"{group_id}/{p}" for p in sorted(FILES)]
    validate_archive_members(members)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        archive = Path(temp) / "submission.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
            for member in members:
                z.writestr(member, (ROOT / member.partition("/")[2]).read_bytes())
        archive.replace(out)


def verify(out, group_id):
    with tempfile.TemporaryDirectory() as temp:
        with zipfile.ZipFile(out) as z:
            members = z.namelist()
            validate_archive_members(members)
            z.extractall(temp)
        print(f"{len(members)} files, {out.stat().st_size / 1e6:.2f} MB", flush=True)
        root = Path(temp) / group_id
        for rel in FILES:
            if not (root / rel).is_file():
                raise ValueError(f"Missing expected file in archive: {rel}")
        # Verify runtime JSON needed by scripts/study2_stabilization.py parses cleanly
        summary = json.loads((root / "reports/experiment_summary.json").read_text(encoding="utf-8"))
        if "experiment_sha256" not in summary:
            raise ValueError("Invalid reports/experiment_summary.json")
        print("Lean code archive verified (runnable files intact, zero weights/datasets/tests).", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--group-id", default="Group_11")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    output = args.out or ROOT / "dist" / f"{args.group_id}.zip"
    build_submission(args.group_id, output)
    if args.verify:
        verify(output, args.group_id)
