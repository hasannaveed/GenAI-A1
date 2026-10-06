"""Minimal Markdown -> DOCX converter for the project documents (headings, paragraphs, bullets, numbered lists, tables, code, bold/italic/inline code)."""
import re
import sys

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor

src, dst = sys.argv[1], sys.argv[2]
doc = Document()
st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(10.5)
for s in doc.sections:
    s.left_margin = s.right_margin = Pt(54); s.top_margin = s.bottom_margin = Pt(54)


def runs(par, text):
    for tok in re.split(r"(\*\*[^*]+\*\*|`[^`]+`|\*[^*\s][^*]*\*)", text):
        if not tok: continue
        if tok.startswith("**") and tok.endswith("**"): r = par.add_run(tok[2:-2]); r.bold = True
        elif tok.startswith("`") and tok.endswith("`"):
            r = par.add_run(tok[1:-1]); r.font.name = "Consolas"; r.font.size = Pt(9.5); r.font.color.rgb = RGBColor(0x9a, 0x1d, 0x5a)
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2: r = par.add_run(tok[1:-1]); r.italic = True
        else: par.add_run(tok)


def shade(cell, color):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), color); tcPr.append(sh)


lines = open(src, encoding="utf-8").read().split("\n")
i = 0
while i < len(lines):
    ln = lines[i]
    if ln.startswith("```"):
        buf = []; i += 1
        while i < len(lines) and not lines[i].startswith("```"): buf.append(lines[i]); i += 1
        p = doc.add_paragraph(); r = p.add_run("\n".join(buf)); r.font.name = "Consolas"; r.font.size = Pt(9)
        p.paragraph_format.left_indent = Pt(12)
    elif ln.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:|-]+\|$", lines[i + 1].strip()):
        rows = [ln]; i += 2
        while i < len(lines) and lines[i].startswith("|"): rows.append(lines[i]); i += 1
        cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
        t = doc.add_table(rows=len(cells), cols=len(cells[0])); t.style = "Table Grid"
        for ri, row in enumerate(cells):
            for ci, txt in enumerate(row[: len(cells[0])]):
                c = t.cell(ri, ci); c.text = ""; runs(c.paragraphs[0], txt)
                for r in c.paragraphs[0].runs:
                    r.font.size = Pt(9)
                    if ri == 0: r.bold = True
                if ri == 0: shade(c, "DCE4FF")
        doc.add_paragraph()
        continue
    elif ln.startswith("# Part") or re.match(r"^# ", ln):
        doc.add_heading(ln[2:], level=1)
    elif ln.startswith("## "):
        doc.add_heading(ln[3:], level=2)
    elif ln.startswith("### "):
        doc.add_heading(ln[4:], level=3)
    elif ln.strip() == "---":
        pass
    elif re.match(r"^\s*[-*] ", ln):
        p = doc.add_paragraph(style="List Bullet"); runs(p, re.sub(r"^\s*[-*] ", "", ln))
    elif re.match(r"^\s*\d+\. ", ln):
        p = doc.add_paragraph(style="List Number"); runs(p, re.sub(r"^\s*\d+\. ", "", ln))
    elif ln.strip():
        p = doc.add_paragraph(); runs(p, ln)
    i += 1
doc.save(dst); print("wrote", dst)
