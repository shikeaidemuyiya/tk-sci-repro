# -*- coding: utf-8 -*-
import re, os, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(r"D:\trae-workspace\projects\tk-sci")
SRC = ROOT / "paper-draft-v3.md"
OUT = Path(os.environ.get("TIMC_OUT", str(ROOT / "paper-draft-v3-TIMC.docx")))
FIGDIR = ROOT / "paper-v3-figures"
TMP = Path(tempfile.gettempdir()) / "timc_build"
TMP.mkdir(exist_ok=True)

text = SRC.read_text(encoding="utf-8")
start = text.index("## Abstract")
end = text.index("## Notes for 4-zone submission")
body = text[start:end]

# drop markdown images and horizontal rules
lines = []
for ln in body.splitlines():
    if ln.startswith("!["):
        continue
    if ln.strip() == "---":
        continue
    lines.append(ln)
body = "\n".join(lines).strip()

# split level-2 headings
parts = re.split(r"^## (.+)$", body, flags=re.M)
blocks = []
for i in range(1, len(parts), 2):
    blocks.append([parts[i].strip(), parts[i + 1].strip()])

d = {h: c for h, c in blocks}

# figure captions (full) are used below each figure and NOT printed as a separate section
fig_key = None
caps = []
for h, c in blocks:
    if h.startswith("Figure captions"):
        fig_key = h
        for ln in c.splitlines():
            ln = ln.strip()
            if ln.startswith("- "):
                caps.append(ln[2:].strip())
if len(caps) != 4:
    raise RuntimeError("expected 4 figure captions, got %d" % len(caps))

ordered = []
for h, c in blocks:
    if h.startswith("Figure captions"):
        continue
    ordered.append((h, c))

out_lines = []
for h, c in ordered:
    if h.startswith("References"):
        h = "References"
    if h == "References":
        items = []
        for ln in c.splitlines():
            ln = ln.strip()
            if re.match(r"^\d+\.\s", ln):
                items.append(ln)
        c = "\n\n".join(items)
        c = re.sub(r"\n{3,}", "\n\n", c)
    # demote sub-headings: ### -> ## (sections are emitted as level 1 below)
    c = re.sub(r"^### ", "## ", c, flags=re.M)
    out_lines.append(f"# {h}\n\n{c}\n")
body_md = "\n".join(out_lines)
body_md = re.sub(r"\n{4,}", "\n\n\n", body_md)

# figures at the end, each followed by its full caption (no forced breaks)
fig_files = ["fig1_protocol.png", "fig2_theory.png", "fig3_audit.png", "fig4_euroc_dose.png"]
FIGWIDTH_CM = 12.5
fig_md = []
for k, fn in enumerate(fig_files):
    p = (FIGDIR / fn).as_posix()
    fig_md.append(f"![]({p}){{width={FIGWIDTH_CM}cm}}\n\n{caps[k]}")
body_md = body_md.rstrip() + "\n\n" + "\n\n".join(fig_md) + "\n"

# in-text numeric citations -> superscript numerals (Sage Vancouver)
body_md = re.sub(r"\[(\d+(?:(?:[,\u2013-])\d+)*)\]", r"^\1^", body_md)

md_path = TMP / "body.md"
md_path.write_text(body_md, encoding="utf-8")

body_docx = TMP / "body.docx"
subprocess.run(["pandoc", str(md_path), "-f", "markdown+pipe_tables+tex_math_dollars",
                "-t", "docx", "-o", str(body_docx)], check=True)

from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

doc = Document(str(body_docx))
sec = doc.sections[0]
sec.page_width = Cm(21.0)
sec.page_height = Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.54)
sec.top_margin = sec.bottom_margin = Cm(2.54)

def style_font(style, size, bold=False, italic=False):
    style.font.name = "Times New Roman"
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.italic = italic
    style.font.color.rgb = RGBColor(0, 0, 0)
    rpr = style.element.get_or_add_rPr()
    rf = rpr.get_or_add_rFonts()
    rf.set(qn("w:ascii"), "Times New Roman")
    rf.set(qn("w:hAnsi"), "Times New Roman")
    rf.set(qn("w:eastAsia"), "Times New Roman")

styles = doc.styles
for nm in ("Normal",):
    st = styles[nm]
    style_font(st, 12)
    st.paragraph_format.line_spacing = 2.0
    st.paragraph_format.space_before = Pt(0)
    st.paragraph_format.space_after = Pt(0)

for nm, size, bold, italic in (("Heading 1", 14, True, False),
                               ("Heading 2", 12, True, True),
                               ("Heading 3", 12, False, True)):
    try:
        st = styles[nm]
        style_font(st, size, bold, italic)
        st.paragraph_format.space_before = Pt(12)
        st.paragraph_format.space_after = Pt(6)
        st.paragraph_format.line_spacing = 1.5
        st.paragraph_format.keep_with_next = True
    except KeyError:
        pass

def rfont(run, size=12, bold=None, italic=None):
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic
    run.font.color.rgb = RGBColor(0, 0, 0)
    rpr = run._element.get_or_add_rPr()
    rf = rpr.get_or_add_rFonts()
    rf.set(qn("w:eastAsia"), "Times New Roman")

# ---- Title page ----
first = doc.paragraphs[0]
def new_before():
    p = first.insert_paragraph_before()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    return p

p = new_before(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.line_spacing = 1.5
p.paragraph_format.space_after = Pt(18)
r = p.add_run("Noise-Scale Regression Priors in Kalman Filtering: A Block-Gate Audit and the Q/R Boundary")
rfont(r, 16, bold=True)

# authors with superscripts
p = new_before(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(10)
authors = ["Peng Wei", "Hao Jiang", "Jiaqi Li", "Yunjie Gao", "Shiqi Huang", "He Wang"]
for i, a in enumerate(authors):
    r = p.add_run(a); rfont(r, 12)
    r = p.add_run("1" + (" ,*" if i == 0 else "")); rfont(r, 12); r.font.superscript = True
    if i < len(authors) - 1:
        r = p.add_run(", "); rfont(r, 12)

p = new_before(); p.alignment = WD_ALIGN_PARAGRAPH.LEFT
r = p.add_run("1"); rfont(r, 9); r.font.superscript = True
r = p.add_run(" Harbin Institute of Information Technology (HIIT), No. 9 Xueyuan Road, Limin Development Zone, Harbin 150025, China")
rfont(r, 11)

p = new_before(); p.alignment = WD_ALIGN_PARAGRAPH.LEFT
p.paragraph_format.space_before = Pt(6)
r = p.add_run("* Corresponding author: Peng Wei, Harbin Institute of Information Technology (HIIT), No. 9 Xueyuan Road, Limin Development Zone, Harbin 150025, China. Email: weipeng@hrbiit.edu.cn. ORCID: 0009-0007-7094-6466.")
rfont(r, 11)

p = new_before(); p.alignment = WD_ALIGN_PARAGRAPH.LEFT
r = p.add_run("Emails: weipeng@hrbiit.edu.cn; jianghao@hrbiit.edu.cn; lijiaqihxc@163.com; hxcgaoyunjie@163.com; chuyunmu1124@163.com; wh059872@163.com")
rfont(r, 11)

# Abstract starts on a new page (page-break-before on the Abstract heading, no empty filler paragraph)
first.paragraph_format.page_break_before = True

# ---- Body paragraphs formatting ----
for para in doc.paragraphs:
    sname = para.style.name if para.style is not None else ""
    if sname.startswith("Heading"):
        for r in para.runs:
            r.font.name = "Times New Roman"
            r.font.color.rgb = RGBColor(0, 0, 0)
        para.paragraph_format.keep_with_next = True
        continue
    pf = para.paragraph_format
    pf.line_spacing = 2.0
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    for r in para.runs:
        rfont(r, 12)

# ---- References hanging indent (References runs until the next Heading or end) ----
paras = doc.paragraphs
ref_start = None
for i, para in enumerate(paras):
    if para.style is not None and para.style.name.startswith("Heading") and para.text.strip() == "References":
        ref_start = i
        break
if ref_start is not None:
    ref_end = len(paras)
    for j in range(ref_start + 1, len(paras)):
        sname = paras[j].style.name if paras[j].style is not None else ""
        if sname.startswith("Heading"):
            ref_end = j
            break
    for para in paras[ref_start + 1:ref_end]:
        if para.text.strip():
            para.paragraph_format.left_indent = Cm(0.75)
            para.paragraph_format.first_line_indent = Cm(-0.75)
            para.paragraph_format.line_spacing = 2.0

# ---- Tables: three-line style ----
from docx.text.paragraph import Paragraph

def keep_prev_paragraph_with_table(tbl):
    prev = tbl._tbl.getprevious()
    if prev is not None and prev.tag == qn("w:p"):
        try:
            Paragraph(prev, doc).paragraph_format.keep_with_next = True
        except Exception:
            pass

def set_table_widths(tbl, total_cm=15.9):
    ncols = len(tbl.columns)
    scores = []
    for col in tbl.columns:
        scores.append(max(len(c.text.strip()) for c in col.cells))
    weights = [max(s, 5) ** 0.75 for s in scores]
    tot = sum(weights)
    min_cm = 1.15 if ncols >= 8 else 1.5
    widths = [max(total_cm * w / tot, min_cm) for w in weights]
    sc = total_cm / sum(widths)
    widths = [w * sc for w in widths]
    twips = [int(round(w * 567)) for w in widths]
    tbl.autofit = False
    tblPr = tbl._tbl.tblPr
    for tag in ("w:tblW", "w:tblLayout"):
        for el in tblPr.findall(qn(tag)):
            tblPr.remove(el)
    tw = OxmlElement("w:tblW"); tw.set(qn("w:w"), str(sum(twips))); tw.set(qn("w:type"), "dxa")
    successors = [qn(t) for t in ("w:tblBorders", "w:shd", "w:tblLayout", "w:tblCellMar", "w:tblLook", "w:tblCaption", "w:tblDescription")]
    placed = False
    for child in list(tblPr):
        if child.tag in successors:
            child.addprevious(tw); placed = True; break
    if not placed:
        tblPr.append(tw)
    lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed")
    succ2 = [qn(t) for t in ("w:tblCellMar", "w:tblLook", "w:tblCaption", "w:tblDescription")]
    placed = False
    for child in list(tblPr):
        if child.tag in succ2:
            child.addprevious(lay); placed = True; break
    if not placed:
        tblPr.append(lay)
    grid = tbl._tbl.tblGrid
    for gc, w in zip(grid.findall(qn("w:gridCol")), twips):
        gc.set(qn("w:w"), str(w))
    for row in tbl.rows:
        for cell, w in zip(row.cells, twips):
            tcPr = cell._tc.get_or_add_tcPr()
            for el in tcPr.findall(qn("w:tcW")):
                tcPr.remove(el)
            cw = OxmlElement("w:tcW"); cw.set(qn("w:w"), str(w)); cw.set(qn("w:type"), "dxa"); tcPr.insert(0, cw)

def set_three_line_borders(tbl):
    tblPr = tbl._tbl.tblPr
    for el in tblPr.findall(qn("w:tblBorders")):
        tblPr.remove(el)
    b = OxmlElement("w:tblBorders")
    def line(tag, sz):
        el = OxmlElement(tag)
        el.set(qn("w:val"), "single"); el.set(qn("w:sz"), str(sz)); el.set(qn("w:space"), "0"); el.set(qn("w:color"), "000000")
        return el
    b.append(line("w:top", 12))      # 1.5 pt
    nil = OxmlElement("w:left"); nil.set(qn("w:val"), "nil"); b.append(nil)
    b.append(line("w:bottom", 12))   # 1.5 pt
    for tag in ("w:right", "w:insideH", "w:insideV"):
        el = OxmlElement(tag); el.set(qn("w:val"), "nil"); b.append(el)
    # schema order: tblBorders before shd/tblLayout/tblCellMar/tblLook
    succ = [qn(t) for t in ("w:shd", "w:tblLayout", "w:tblCellMar", "w:tblLook", "w:tblCaption", "w:tblDescription")]
    placed = False
    for child in list(tblPr):
        if child.tag in succ:
            child.addprevious(b); placed = True; break
    if not placed:
        tblPr.append(b)
    # rule under header row (0.75 pt) on each header cell
    for cell in tbl.rows[0].cells:
        tcPr = cell._tc.get_or_add_tcPr()
        for el in tcPr.findall(qn("w:tcBorders")):
            tcPr.remove(el)
        tb = OxmlElement("w:tcBorders")
        bot = OxmlElement("w:bottom")
        bot.set(qn("w:val"), "single"); bot.set(qn("w:sz"), "6"); bot.set(qn("w:space"), "0"); bot.set(qn("w:color"), "000000")
        tb.append(bot)
        tcW = tcPr.find(qn("w:tcW"))
        if tcW is not None:
            tcW.addnext(tb)
        else:
            tcPr.insert(0, tb)

for tbl in doc.tables:
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    keep_prev_paragraph_with_table(tbl)
    set_table_widths(tbl)
    set_three_line_borders(tbl)
    ncols = len(tbl.columns)
    fsize = 7 if ncols >= 10 else (8 if ncols >= 8 else 9)
    tblPr = tbl._tbl.tblPr
    for el in tblPr.findall(qn("w:tblCellMar")):
        tblPr.remove(el)
    mar = OxmlElement("w:tblCellMar")
    for side in ("left", "right"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), "45")
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    succ = [qn(t) for t in ("w:tblLook", "w:tblCaption", "w:tblDescription")]
    placed = False
    for child in list(tblPr):
        if child.tag in succ:
            child.addprevious(mar); placed = True; break
    if not placed:
        tblPr.append(mar)
    tr = tbl.rows[0]._tr
    trPr = tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader")
    trPr.append(th)
    for ri, row in enumerate(tbl.rows):
        for cell in row.cells:
            for cp in cell.paragraphs:
                cp.paragraph_format.line_spacing = 1.0
                cp.paragraph_format.space_before = Pt(1)
                cp.paragraph_format.space_after = Pt(1)
                for r in cp.runs:
                    rfont(r, fsize)
                    if ri == 0:
                        r.font.bold = True
    if len(tbl.rows) <= 10:
        for row in tbl.rows[:-1]:
            for cell in row.cells:
                for cp in cell.paragraphs:
                    cp.paragraph_format.keep_with_next = True

# ---- Figures: flow continuously; each image is followed by its full caption ----
def has_drawing(par):
    return bool(par._p.findall(".//" + qn("w:drawing")))

paras = doc.paragraphs
img_idx = [i for i, p in enumerate(paras) if has_drawing(p)]
if len(img_idx) != 4:
    raise RuntimeError("expected 4 image paragraphs, found %d" % len(img_idx))

for n, i in enumerate(img_idx):
    p = paras[i]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    # caption paragraph(s) immediately after this image, until next image
    nxt = img_idx[n + 1] if n + 1 < len(img_idx) else len(paras)
    for j in range(i + 1, nxt):
        cp = paras[j]
        if not cp.text.strip():
            continue
        cp.alignment = WD_ALIGN_PARAGRAPH.LEFT
        cp.paragraph_format.line_spacing = 1.0
        cp.paragraph_format.space_before = Pt(0)
        cp.paragraph_format.space_after = Pt(14)
        cp.paragraph_format.keep_with_next = False
        for r in cp.runs:
            rfont(r, 11)

# ---- Footer page number ----
footer = sec.footer
fp0 = footer.paragraphs[0]
fp0.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = fp0.add_run()
f1 = OxmlElement("w:fldChar"); f1.set(qn("w:fldCharType"), "begin")
it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = " PAGE "
f2 = OxmlElement("w:fldChar"); f2.set(qn("w:fldCharType"), "end")
run._r.append(f1); run._r.append(it); run._r.append(f2)

doc.save(str(OUT))
print("saved", OUT, OUT.stat().st_size)

# ---- Verification ----
d2 = Document(str(OUT))
paras2 = d2.paragraphs
ia = None
for i, para in enumerate(paras2):
    if para.text.strip() == "Abstract" and para.style.name.startswith("Heading"):
        ia = i
        break
abstract = ""
if ia is not None:
    for para in paras2[ia + 1:]:
        t = para.text.strip()
        if not t:
            continue
        if t.startswith("Keywords:"):
            break
        abstract += " " + t
abstract = abstract.strip()
tokens = abstract.split()
filtered = [t for t in tokens if re.search(r"[A-Za-z0-9]", t)]
print("ABSTRACT raw tokens:", len(tokens))
print("ABSTRACT alnum tokens:", len(filtered))
print("paragraphs:", len(paras2), "tables:", len(d2.tables))
print("tables widths (cm):", [round(sum(int(g.get(qn("w:w"))) for g in t._tbl.tblGrid.findall(qn("w:gridCol"))) / 567.0, 2) for t in d2.tables])
print("headings:", [p.text.strip() for p in paras2 if p.style is not None and p.style.name.startswith("Heading") and p.text.strip() in ("Figure captions", "References")])
print("ABSTRACT_TEXT_START:", abstract[:150])
