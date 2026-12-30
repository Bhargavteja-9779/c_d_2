"""Markdown -> DOCX with native equations (pandoc) and book-chapter styling (python-docx)."""
from __future__ import annotations

import subprocess
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

FONT = "Times New Roman"


def _font(style, size, bold=None, italic=None):
    f = style.font
    f.name, f.size, f.color.rgb = FONT, Pt(size), RGBColor(0, 0, 0)
    if bold is not None:
        f.bold = bold
    if italic is not None:
        f.italic = italic
    rpr = style.element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.insert(0, fonts)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        fonts.set(qn(a), FONT)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        fonts.attrib.pop(qn(a), None)


def _borders(table):
    """Three-line table: rules above, under the header and at the bottom."""
    tblPr = table._tbl.tblPr
    for old in tblPr.findall(qn("w:tblBorders")):
        tblPr.remove(old)
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single" if edge in ("top", "bottom") else "nil")
        e.set(qn("w:sz"), "8")
        borders.append(e)
    tblPr.append(borders)
    for cell in table.rows[0].cells:
        tcPr = cell._tc.get_or_add_tcPr()
        b = OxmlElement("w:tcBorders")
        e = OxmlElement("w:bottom")
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), "6")
        b.append(e)
        tcPr.append(b)
        for p in cell.paragraphs:
            for r in p.runs:
                r.bold = True


TEXT_WIDTH_CM = 16.6


def _fit_columns(table):
    """Give each column width in proportion to its content, never narrower than its longest word."""
    cells = [[c.text for c in row.cells] for row in table.rows]
    cols = list(zip(*cells))
    need = [max(max(len(word) for v in col for word in (v.split() or [""])), 4) * 0.19 + 0.38 for col in cols]
    want = [max(n, min(max(len(v) for v in col), 34) * 0.15 + 0.35) for n, col in zip(need, cols)]
    extra = TEXT_WIDTH_CM - sum(need)
    spare = sum(w - n for w, n in zip(want, need))
    share = min(1.0, max(extra, 0) / spare) if spare else 0
    widths = [n + (w - n) * share for w, n in zip(want, need)]
    table.autofit = False
    grid_cols = table._tbl.tblGrid.findall(qn("w:gridCol"))
    for gc, width in zip(grid_cols, widths):
        gc.set(qn("w:w"), str(int(width * 567)))
    for row in table.rows:
        for cell, width in zip(row.cells, widths):
            cell.width = Cm(width)
    tblPr = table._tbl.tblPr
    for old in tblPr.findall(qn("w:tblW")):
        tblPr.remove(old)
    tw = OxmlElement("w:tblW")
    tw.set(qn("w:w"), str(int(sum(widths) * 567)))
    tw.set(qn("w:type"), "dxa")
    tblPr.append(tw)


def _page_number(section):
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    p._p.append(fld)


def convert(markdown: str, out: Path, resource_dir: Path):
    md = out.with_suffix(".md")
    md.write_text(markdown)
    subprocess.run(["pandoc", str(md), "-f", "markdown+pipe_tables+tex_math_dollars+implicit_figures",
                    "-o", str(out), f"--resource-path={resource_dir}"], check=True)
    style(out)


def style(path: Path):
    doc = Document(path)
    s = doc.styles
    present = {x.name: x for x in s}
    sizes = {"Normal": (11, None, None), "Title": (16, True, None), "Author": (11, None, None),
             "Date": (11, None, None), "Heading 1": (12, True, False), "Heading 2": (11, True, False),
             "Heading 3": (11, False, True), "Body Text": (11, None, None),
             "First Paragraph": (11, None, None), "Compact": (8.5, None, None),
             "Image Caption": (9.5, False, False), "Table Caption": (9.5, False, False),
             "Caption": (9.5, False, False), "Abstract": (10, None, None),
             "Bibliography": (9.5, None, None)}
    for name, (size, bold, italic) in sizes.items():
        if name in present:
            _font(present[name], size, bold, italic)
    for name in ("Body Text", "First Paragraph"):
        if name in present:
            pf = present[name].paragraph_format
            pf.space_before, pf.space_after, pf.line_spacing = Pt(0), Pt(6), 1.1
            pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for sec in doc.sections:
        sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
        sec.left_margin = sec.right_margin = Cm(2.2)
        sec.top_margin = sec.bottom_margin = Cm(2.3)
        _page_number(sec)
    for t in doc.tables:
        if t.rows and t.rows[0].cells and any(c.text.strip() for c in t.rows[0].cells):
            # pandoc wraps figures in tables in some versions; only style data tables
            if not t._tbl.xpath(".//w:drawing"):
                t.alignment = WD_TABLE_ALIGNMENT.CENTER
                _borders(t)
                _fit_columns(t)
                for row in t.rows:
                    for c in row.cells:
                        for p in c.paragraphs:
                            p.paragraph_format.space_after = Pt(1)
                            for r in p.runs:
                                r.font.size = Pt(8.5)
    for p in doc.paragraphs:
        if p._p.xpath(".//w:drawing"):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(8)
    doc.save(path)
