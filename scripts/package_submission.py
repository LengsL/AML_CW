"""Build and verify the coursework submission."""
import argparse
import hashlib
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FILES = """.gitignore
notebooks/COMP4132.ipynb
verification/COMP4132_CPU_replay_executed.ipynb
scripts/study2_stabilization.py
README.md
requirement.txt
reports/experiment_summary.json
reports/report_tables.md
reports/study2_summary.json
reports/study2_report_tables.md
reports/study2_v1_diagnostics.json
reports/study2_validation_summary.json
tests/test_cw_notebook.py
tests/test_study2_stabilization.py
tests/test_packaging.py""".splitlines()
FORBIDDEN = """cifar-10 .pt .pth .ckpt .safetensors _logits.npy _logits.npz
.cache __pycache__ .ipynb_checkpoints .git/ 12.11.md 12.25.md comp4132_coursework.pdf
presentation_plan_8slides.md individual_report_fact_pack.md group_report_draft.md .html .pptx""".split()


def validate_archive_members(members: list[str]):
    for member in members:
        name = member.lower().replace("\\", "/")
        if (":" in name or any(part in ("", ".", "..") for part in name.rstrip("/").split("/"))
                or any(pattern in name for pattern in FORBIDDEN)):
            raise ValueError(f"Forbidden archive path: {member}")


def build_submission(group_id, out):
    if not group_id or any(c in group_id for c in '/\\:*?"<>|'):
        raise ValueError("Expected a single folder name")
    paths = FILES + [p.relative_to(ROOT).as_posix() for p in (ROOT / "figures").glob("*.png")]
    pdf = "reports/COMP4132_Group_Report.pdf"
    if (ROOT / pdf).is_file():
        paths.append(pdf)
    members = [f"{group_id}/{p}" for p in sorted(paths)]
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
        pdf_rel = "reports/COMP4132_Group_Report.pdf"
        if (ROOT / pdf_rel).is_file():
            standalone_sha = hashlib.sha256((ROOT / pdf_rel).read_bytes()).hexdigest()
            embedded_sha = hashlib.sha256((Path(temp) / group_id / pdf_rel).read_bytes()).hexdigest()
            if standalone_sha != embedded_sha:
                raise ValueError(f"PDF hash mismatch: {standalone_sha} != {embedded_sha}")
            print(f"PDF SHA-256 verified identical (standalone == ZIP): {standalone_sha[:16]}...", flush=True)
        subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
                       cwd=Path(temp) / group_id, check=True,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--group-id", default="COMP4132_Group")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    output = args.out or ROOT / "dist" / f"{args.group_id}.zip"
    build_submission(args.group_id, output)
    if args.verify:
        verify(output, args.group_id)
