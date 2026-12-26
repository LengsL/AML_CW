"""Offline Markdown report renderer."""
import argparse
import base64
from html import escape
from pathlib import Path
import re
import subprocess
import tempfile

SYMBOLS = dict(alpha="α", gamma="γ", Delta="Δ", **{"in":"∈"}, to="→",
               pm="±", le="≤", leq="≤", left="", right="", exp="exp",
               lvert="|", rvert="|", **{"|":"‖", ",":" ", ";":" ", "!":"", "_":"_"})


def math(source):
    tokens = iter(re.findall(r"\\[A-Za-z]+|\\.|[A-Za-z]|.", source, re.S))

    def group(italic=True):
        result = []
        for token in tokens:
            if token == "}":
                break
            result.append(atom(token, italic))
        return "".join(result)

    def atom(token, italic):
        if token == "{":
            return group(italic)
        if token in ("_", "^"):
            tag = "sub" if token == "_" else "sup"
            return f"<{tag}>{atom(next(tokens, ''), italic)}</{tag}>"
        if token.startswith("\\"):
            command = token[1:]
            if command in ("text", "mathrm", "mathcal"):
                return atom(next(tokens, ""), command == "mathcal")
            if command == "frac":
                numerator = atom(next(tokens, ""), italic)
                denominator = atom(next(tokens, ""), italic)
                return f"<sup>{numerator}</sup>⁄<sub>{denominator}</sub>"
            return escape(SYMBOLS.get(command, command))
        return f"<i>{token}</i>" if italic and token.isalpha() else escape(token)

    return group()


def inline(s):
    def convert(match):
        token = match[0]
        if token.startswith("$"):
            return math(token[1:-1])
        if token.startswith("`"):
            return "<code>" + escape(token[1:-1]) + "</code>"
        n = 2 if token.startswith("**") else 1
        tag = "strong" if n == 2 else "em"
        return f"<{tag}>{inline(token[n:-n])}</{tag}>"

    parts = []
    start = 0
    for match in re.finditer(r"`[^`]+`|\$[^$]+\$|\*\*.+?\*\*|\*[^*]+\*", s):
        parts.extend((escape(s[start:match.start()]), convert(match)))
        start = match.end()
    return "".join(parts) + escape(s[start:])


def render_markdown_to_html(md_text: str, base_dir: Path) -> str:
    lines = iter(md_text.splitlines())
    out = []
    paragraph = []
    listing = None
    rows = []

    def flush():
        if paragraph:
            out.append("<p>" + inline(" ".join(paragraph)) + "</p>")
            paragraph.clear()
        if rows:
            out.append("<table><thead>" + rows[0] + "</thead><tbody>" +
                       "".join(rows[1:]) + "</tbody></table>")
            rows.clear()

    for line in lines:
        line = line.strip()
        item = re.match(r"([-+*]|\d+\.)\s+(.+)", line)
        kind = ("ol" if item[1].endswith(".") else "ul") if item else None
        if listing != kind:
            flush()
            if listing:
                out.append(f"</{listing}>")
            if kind:
                out.append(f"<{kind}>")
            listing = kind
        if item:
            out.append("<li>" + inline(item[2]) + "</li>")
        elif line.startswith("|"):
            if paragraph:
                flush()
            cells = re.split(r"(?<!\\)\|", line.strip("|"))
            if all(re.fullmatch(r"\s*:?-+:?\s*", c) for c in cells):
                continue
            tag = "td" if rows else "th"
            rows.append("<tr>" + "".join(f"<{tag}>{inline(c.strip())}</{tag}>" for c in cells) + "</tr>")
        else:
            if rows:
                flush()
            heading = re.match(r"(#{1,3})\s+(.+)", line)
            image = re.fullmatch(r"!\[(.*?)\]\((.*?)\)", line)
            if not line:
                flush()
            elif heading:
                flush()
                tag = f"h{len(heading[1])}"
                out.append(f"<{tag}>{inline(heading[2])}</{tag}>")
            elif image:
                flush()
                data = base64.b64encode((base_dir / image[2]).read_bytes()).decode()
                out.append(f'<figure><img alt="{escape(image[1])}" src="data:image/png;base64,{data}"></figure>')
            elif line.startswith("$$"):
                flush()
                equation = line[2:]
                while "$$" not in equation:
                    equation += " " + next(lines)
                out.append('<div class="equation">' + math(equation.partition("$$")[0]) + "</div>")
            elif re.fullmatch(r"(-{3,}|\*{3,}|_{3,})", line):
                flush()
                out.append("<hr>")
            elif line.startswith(("*Table ", "*Figure ")) and line.endswith("*"):
                flush()
                out.append('<p class="caption">' + inline(line) + "</p>")
            else:
                paragraph.append(line)
    flush()
    if listing:
        out.append(f"</{listing}>")
    return """<!doctype html><meta charset="utf-8"><style>
@page { size: A4; margin: 13mm 14mm 14mm 14mm; }
body { font: 9.8pt/1.38 Georgia, serif; color: #172434; }
h1, h2, h3 { break-after: avoid; font-family: Arial, sans-serif; color: #183c59; }
figure, table { break-inside: avoid; page-break-inside: avoid; }
figure, .caption, .equation { text-align: center; margin: 0.75em auto; }
figure { break-after: avoid; }
img { max-width: 96%; max-height: 82mm; object-fit: contain; }
table { width: 100%; border-collapse: collapse; font: 8.5pt/1.3 Arial, sans-serif; }
th, td { border: 1px solid #bac7d2; padding: 4px; }
thead { background: #e4edf4; print-color-adjust: exact; }
code { font-size: .92em; overflow-wrap: anywhere; }
</style><body>""" + "\n".join(out) + "</body>"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default="reports/group_report_draft.md")
    parser.add_argument("--output", type=Path, default="reports/COMP4132_Group_Report.pdf")
    args = parser.parse_args()
    browsers = [Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
                Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
                Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")]
    browser = next((p for p in browsers if p.is_file()), None)
    if browser is None:
        parser.error("Edge or Chrome required")
    args.output = args.output.resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        page = (Path(temp) / "report.html").resolve()
        pdf = page.with_suffix(".pdf")
        page.write_text(render_markdown_to_html(args.input.read_text(encoding="utf-8-sig"),
                                                args.input.parent), encoding="utf-8")
        for mode in ("--headless=new", "--headless"):
            result = subprocess.run([str(browser), mode, "--disable-gpu", "--no-pdf-header-footer",
                                     f"--print-to-pdf={pdf}", page.as_uri()])
            if result.returncode == 0 and pdf.is_file() and pdf.stat().st_size > 10240:
                pdf.replace(args.output)
                break
        else:
            raise SystemExit("PDF printing failed")
