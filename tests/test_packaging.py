from pathlib import Path
import re
import sys
import tempfile
import unittest
import zipfile

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
REPORT_PDF = ROOT / "reports/COMP4132_Group_Report.pdf"
LOCAL = (ROOT / "scripts/package_submission.py").is_file()
if LOCAL:
    sys.path.insert(0, str(ROOT / "scripts"))
    from package_submission import build_submission, validate_archive_members
else:
    def validate_archive_members(members):
        forbidden = r"cifar-10|\.pt|\.pth|\.ckpt|\.safetensors|_logits\.np[yz]|\.cache|__pycache__|\.ipynb_checkpoints|\.git/|12\.11\.md|12\.25\.md|comp4132_coursework\.pdf|issuesheet|presentation_plan_8slides\.md|individual_report_fact_pack\.md|group_report_draft\.md|\.html|\.pptx"
        for name in members:
            if re.search(forbidden, name, re.I):
                raise ValueError(name)

    def build_submission(group_id, out):
        with zipfile.ZipFile(out, "w") as archive:
            for path in ROOT.rglob("*"):
                if path.is_file():
                    archive.write(path, f"{group_id}/{path.relative_to(ROOT).as_posix()}")


class PackagingTests(unittest.TestCase):
    def test_final_report_pdf_present_and_valid(self):
        self.assertTrue(REPORT_PDF.is_file(), "Missing reports/COMP4132_Group_Report.pdf")
        raw = REPORT_PDF.read_bytes()
        self.assertTrue(raw.startswith(b"%PDF-"), "Group report is not a valid PDF file")
        self.assertGreater(len(raw), 100_000, "Group report PDF appears unexpectedly small")

    def test_blocklist(self):
        validate_archive_members(["Group/README.md", "Group/notebooks/COMP4132.ipynb"])
        for path in ("x.pt", "x.pth", "cifar-10-python.tar.gz", "12.11.md",
                     "COMP4132_Coursework.pdf", "COMP4132 IssueSheet.pdf",
                     "__pycache__/x.pyc", ".git/HEAD"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                validate_archive_members(["Group/" + path])

    def test_archive(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "test.zip"
            build_submission("Group", out)
            with zipfile.ZipFile(out) as archive:
                members = archive.namelist()
                validate_archive_members(members)
                for path in ("notebooks/COMP4132.ipynb",
                             "scripts/study2_stabilization.py",
                             "verification/COMP4132_CPU_replay_executed.ipynb",
                             "README.md", "requirement.txt",
                             "reports/experiment_summary.json",
                             "reports/report_tables.md"):
                    self.assertIn("Group/" + path, members)
                for excluded in ("tests/test_packaging.py", "reports/study2_summary.json",
                                 "12.11.md", "COMP4132_Coursework.pdf"):
                    self.assertNotIn("Group/" + excluded, members)
