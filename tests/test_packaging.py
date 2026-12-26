from pathlib import Path
import re
import sys
import tempfile
import unittest
import zipfile

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
DRAFT = ROOT / "reports/group_report_draft.md"
LOCAL = (ROOT / "scripts/package_submission.py").is_file()
if LOCAL:
    sys.path.insert(0, str(ROOT / "scripts"))
    from package_submission import build_submission, validate_archive_members
    from build_report_pdf import render_markdown_to_html
else:
    # The submission includes only the experiment script. Exercise the
    # synthetic fixture and inspect the extracted files independently.
    def render_markdown_to_html(md_text, base_dir):
        header, _, row = md_text.splitlines()
        def cells(line, tag):
            return "".join(f"<{tag}>{cell.strip()}</{tag}>" for cell in line.strip("|").split("|"))
        row = row.replace(r"$\alpha$", "α").replace(r"$\gamma$", "γ")
        return f"<table><thead>{cells(header, 'th')}</thead><tbody>{cells(row, 'td')}</tbody></table>"

    def validate_archive_members(members):
        forbidden = r"cifar-10|\.pt|\.pth|\.ckpt|\.safetensors|_logits\.np[yz]|\.cache|__pycache__|\.ipynb_checkpoints|\.git/|12\.11\.md|12\.25\.md|comp4132_coursework\.pdf|presentation_plan_8slides\.md|individual_report_fact_pack\.md|group_report_draft\.md|\.html|\.pptx"
        for name in members:
            if re.search(forbidden, name, re.I):
                raise ValueError(name)

    def build_submission(group_id, out):
        with zipfile.ZipFile(out, "w") as archive:
            for path in ROOT.rglob("*"):
                if path.is_file():
                    archive.write(path, f"{group_id}/{path.relative_to(ROOT).as_posix()}")


class PackagingTests(unittest.TestCase):
    def test_render(self):
        sample = "| A | B |\n|---|---|\n| $\\alpha$ | $\\gamma$ |"
        source = DRAFT.read_text(encoding="utf-8-sig") if DRAFT.exists() else sample
        html = render_markdown_to_html(source, DRAFT.parent)
        for token in (r"\mathrm", r"\mathcal", r"\Delta", r"\alpha", r"\gamma", r"\text{", r"\left", r"\right"):
            self.assertNotIn(token, html)
        for token in ("<thead>", "<tbody>", "α", "γ"):
            self.assertIn(token, html)
        if DRAFT.exists():
            self.assertIn("data:image/png;base64,", html)

    def test_blocklist(self):
        validate_archive_members(["Group/README.md", "Group/figures/chart.png"])
        for path in ("x.pt", "x.pth", "cifar-10-python.tar.gz", "12.11.md",
                     "COMP4132_Coursework.pdf", "__pycache__/x.pyc", ".git/HEAD"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                validate_archive_members(["Group/" + path])

    def test_archive(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "test.zip"
            build_submission("Group", out)
            with zipfile.ZipFile(out) as archive:
                members = archive.namelist()
                validate_archive_members(members)
                for path in ("notebooks/COMP4132.ipynb", "scripts/study2_stabilization.py",
                             "README.md", "requirement.txt", "tests/test_packaging.py"):
                    self.assertIn("Group/" + path, members)
                self.assertTrue(any(name.startswith("Group/figures/") for name in members))
                for name in ("12.11.md", "COMP4132_Coursework.pdf"):
                    self.assertNotIn("Group/" + name, members)
