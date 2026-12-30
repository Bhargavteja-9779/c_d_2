"""Fill the conference's Word template (LNCS layout) from plain Python content.

The template supplied by the conference is read from data/template.docx (not redistributed).
Inline markup: **bold**, *italic*, ^superscript^, ~subscript~, [@key; @key] citations.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt
from pypdf import PdfReader

import data

TEMPLATE = data.ROOT / "data" / "template.docx"
TEXT_WIDTH_MM = 121

REFS = {
    "hong2016": "Hong, T., Fan, S.: Probabilistic electric load forecasting: a tutorial review. Int. J. Forecast. 32(3), 914–938 (2016)",
    "mumtahina2024": "Mumtahina, U., Alahakoon, S., Wolfs, P.: Hyperparameter tuning of load-forecasting models using metaheuristic optimization algorithms: a systematic review. Mathematics 12(21), 3353 (2024)",
    "perez2026": "Pérez-Rodríguez, S.A., et al.: Comparative benchmark of metaheuristic and model-based hyperparameter optimization for deep learning models in global solar irradiance forecasting. Algorithms 19(11), 929 (2026)",
    "tashman2000": "Tashman, L.J.: Out-of-sample tests of forecasting accuracy: an analysis and review. Int. J. Forecast. 16(4), 437–450 (2000)",
    "bergmeir2012": "Bergmeir, C., Benítez, J.M.: On the use of cross-validation for time series predictor evaluation. Inf. Sci. 191, 192–213 (2012)",
    "cerqueira2020": "Cerqueira, V., Torgo, L., Mozetič, I.: Evaluating time series forecasting models: an empirical study on performance estimation methods. Mach. Learn. 109, 1997–2028 (2020)",
    "bergstra2012": "Bergstra, J., Bengio, Y.: Random search for hyper-parameter optimization. J. Mach. Learn. Res. 13, 281–305 (2012)",
    "bergstra2011": "Bergstra, J., Bardenet, R., Bengio, Y., Kégl, B.: Algorithms for hyper-parameter optimization. In: Advances in Neural Information Processing Systems 24 (2011)",
    "sorensen2015": "Sörensen, K.: Metaheuristics: the metaphor exposed. Int. Trans. Oper. Res. 22(1), 3–18 (2015)",
    "klein2019": "Klein, A., Hutter, F.: Tabular benchmarks for joint architecture and hyperparameter optimization. arXiv:1905.04970 (2019)",
    "cawley2010": "Cawley, G.C., Talbot, N.L.C.: On over-fitting in model selection and subsequent selection bias in performance evaluation. J. Mach. Learn. Res. 11, 2079–2107 (2010)",
    "schneider2025": "Schneider, L., Bischl, B., Feurer, M.: Overtuning in hyperparameter optimization. In: 4th International Conference on Automated Machine Learning (2025)",
    "wiese2019": "Wiese, F., et al.: Open Power System Data: frictionless data for electricity system modelling. Appl. Energy 236, 401–409 (2019)",
    "opsd2020": "Open Power System Data: Data package time series, version 2020-10-06. https://data.open-power-system-data.org/time_series/2020-10-06/ (2020)",
    "ke2017": "Ke, G., et al.: LightGBM: a highly efficient gradient boosting decision tree. In: Advances in Neural Information Processing Systems 30 (2017)",
    "huang2006": "Huang, G.-B., Zhu, Q.-Y., Siew, C.-K.: Extreme learning machine: theory and applications. Neurocomputing 70(1–3), 489–501 (2006)",
    "akiba2019": "Akiba, T., Sano, S., Yanase, T., Ohta, T., Koyama, M.: Optuna: a next-generation hyperparameter optimization framework. In: 25th ACM SIGKDD Conference, pp. 2623–2631 (2019)",
    "kennedy1995": "Kennedy, J., Eberhart, R.: Particle swarm optimization. In: International Conference on Neural Networks, vol. 4, pp. 1942–1948 (1995)",
    "holland1992": "Holland, J.H.: Adaptation in Natural and Artificial Systems. MIT Press, Cambridge (1992)",
    "storn1997": "Storn, R., Price, K.: Differential evolution: a simple and efficient heuristic for global optimization over continuous spaces. J. Glob. Optim. 11(4), 341–359 (1997)",
    "mirjalili2014": "Mirjalili, S., Mirjalili, S.M., Lewis, A.: Grey wolf optimizer. Adv. Eng. Softw. 69, 46–61 (2014)",
    "mirjalili2016": "Mirjalili, S., Lewis, A.: The whale optimization algorithm. Adv. Eng. Softw. 95, 51–67 (2016)",
    "wilcoxon1945": "Wilcoxon, F.: Individual comparisons by ranking methods. Biometrics Bull. 1(6), 80–83 (1945)",
    "caruana2004": "Caruana, R., Niculescu-Mizil, A., Crew, G., Ksikes, A.: Ensemble selection from libraries of models. In: 21st International Conference on Machine Learning (2004)",
    "sun2011": "Sun, Q., Pfahringer, B.: Bagging ensemble selection. In: AI 2011: Advances in Artificial Intelligence, pp. 251–260 (2011)",
    "mustafa2020": "Mustafa, B., Riquelme, C., Puigcerver, J., Pinto, A.S., Keysers, D., Houlsby, N.: Deep ensembles for low-data transfer learning. arXiv:2010.06866 (2020)",
    "hubicka2019": "Hubicka, K., Marcjasz, G., Weron, R.: A note on averaging day-ahead electricity price forecasts across calibration windows. IEEE Trans. Sustain. Energy 10(1), 321–323 (2019)",
    "holttinen2012": "Holttinen, H., et al.: Methodologies to determine operating reserves due to increased wind power. IEEE Trans. Sustain. Energy 3(4), 713–723 (2012)",
    "he2016": "He, K., Zhang, X., Ren, S., Sun, J.: Deep residual learning for image recognition. In: IEEE Conference on Computer Vision and Pattern Recognition, pp. 770–778 (2016)",
    "nasapower": "NASA Langley Research Center: Prediction Of Worldwide Energy Resources (POWER) project. https://power.larc.nasa.gov/ (accessed 30 December 2026)",
}

TOKEN = re.compile(r"(\*\*.+?\*\*|\*[^*]+?\*|\^[^^]+?\^|~[^~]+?~)")


class Paper:
    def __init__(self, running_title: str, running_authors: str = "[Author names]"):
        self.d = docx.Document(str(TEMPLATE))
        body = self.d.element.body
        for el in list(body):
            if el.tag != qn("w:sectPr"):
                body.remove(el)
        for rid, rel in list(self.d.part.rels.items()):   # the template's sample chart
            if rel.reltype.endswith("/chart"):
                self.d.part.drop_rel(rid)
        self.cited: list[str] = []
        self.first = True   # first paragraph after a heading, table or figure is not indented
        self.tables = self.figures = 0
        self._headers(running_title, running_authors)
        props = self.d.core_properties
        props.author = props.last_modified_by = ""
        props.title = running_title

    def _headers(self, title, authors):
        seen = set()
        for sec in self.d.sections:
            for h in (sec.header, sec.even_page_header, sec.first_page_header):
                if id(h.part) in seen:
                    continue
                seen.add(id(h.part))
                for t in h._element.iter(qn("w:t")):
                    if t.text == "Contribution Title (shortened if too long)":
                        t.text = title
                    elif t.text == "F. Author and S. Author":
                        t.text = authors

    def _cite(self, match):
        numbers = []
        for key in re.findall(r"@(\w+)", match.group(0)):
            assert key in REFS, key
            if key not in self.cited:
                self.cited.append(key)
            numbers.append(self.cited.index(key) + 1)
        return "[" + ", ".join(map(str, sorted(numbers))) + "]"

    def _runs(self, par, text, size=None, bold=False):
        text = re.sub(r"\[@[^\]]+\]", self._cite, text)
        for piece in TOKEN.split(text):
            if not piece:
                continue
            kind = None
            if piece.startswith("**"):
                kind, piece = "b", piece[2:-2]
            elif piece[0] in "*^~" and len(piece) > 1 and piece[-1] == piece[0]:
                kind, piece = piece[0], piece[1:-1]
            run = par.add_run(piece)
            if bold:
                run.bold = True
            if kind == "b":
                run.bold = True
            elif kind == "*":
                run.italic = True
            elif kind == "^":
                run.font.superscript = True
            elif kind == "~":
                run.font.subscript = True
            if size:
                run.font.size = Pt(size)

    def add(self, style, text="", numbered=True):
        par = self.d.add_paragraph()
        par._p.get_or_add_pPr().get_or_add_pStyle().val = style
        if not numbered:
            num = par._p.pPr.get_or_add_numPr()
            num.get_or_add_ilvl().val = 0
            num.get_or_add_numId().val = 0
            par.paragraph_format.left_indent = par.paragraph_format.first_line_indent = 0
        self._runs(par, text)
        return par

    def h1(self, text, numbered=True):
        par = self.add("heading1", text, numbered)
        par.paragraph_format.space_before, par.paragraph_format.space_after = Pt(12), Pt(8)
        self.first = True

    def h2(self, text):
        par = self.add("heading2", text)
        par.paragraph_format.space_before, par.paragraph_format.space_after = Pt(9), Pt(5)
        self.first = True

    def p(self, text):
        self.add("p1a" if self.first else "Normal", text)
        self.first = False

    def small(self, text):
        self.add("acknowlegments", text)

    def front(self, title, abstract, keywords, authors="[First Author]^1^ and [Second Author]^2^",
              addresses=("^1^ [Affiliation, city, country]", "^2^ [Affiliation, city, country] [e-mail]")):
        self.add("papertitle", title).paragraph_format.space_after = Pt(14)
        self.add("author", authors)
        for a in addresses:
            self.add("address", a).paragraph_format.space_after = Pt(0)
        words = len(abstract.split())
        assert words <= 250, f"abstract has {words} words; the template allows 250"
        par = self.add("abstract", "**Abstract.** " + abstract)
        par.paragraph_format.space_before, par.paragraph_format.space_after = Pt(14), Pt(0)
        self.add("keywords", "**Keywords:** " + keywords).paragraph_format.space_before = Pt(8)

    def table(self, caption, rows, widths, align="lrrrrrr", bold_rows=()):
        self.tables += 1
        cap = self.add("tablecaption", f"**Table {self.tables}.** {caption}")
        cap.paragraph_format.space_before, cap.paragraph_format.space_after = Pt(8), Pt(4)
        assert sum(widths) <= TEXT_WIDTH_MM + 0.5, sum(widths)
        t = self.d.add_table(rows=len(rows), cols=len(rows[0]))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        side = {"l": WD_ALIGN_PARAGRAPH.LEFT, "r": WD_ALIGN_PARAGRAPH.RIGHT, "c": WD_ALIGN_PARAGRAPH.CENTER}
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                cell = t.cell(i, j)
                cell.width = Mm(widths[j])
                par = cell.paragraphs[0]
                par.paragraph_format.first_line_indent = 0
                par.alignment = side[align[j]]
                self._runs(par, value, size=8.5, bold=i == 0 or i in bold_rows)
                par.paragraph_format.keep_with_next = i < len(rows) - 1   # keep the table on one page
                edges = {}
                if i == 0:
                    edges = {"top": 12, "bottom": 6}
                if i == len(rows) - 1:
                    edges["bottom"] = 12
                if edges:
                    borders = OxmlElement("w:tcBorders")
                    for edge, size in edges.items():
                        e = OxmlElement(f"w:{edge}")
                        for k, v in (("val", "single"), ("sz", str(size)), ("space", "0"), ("color", "000000")):
                            e.set(qn(f"w:{k}"), v)
                        borders.append(e)
                    cell._tc.get_or_add_tcPr().append(borders)
        grid = t._tbl.tblGrid.findall(qn("w:gridCol"))
        for col, w in zip(grid, widths):
            col.set(qn("w:w"), str(int(w * 56.69)))
        margins = OxmlElement("w:tblCellMar")
        for edge in ("left", "right"):
            e = OxmlElement(f"w:{edge}")
            e.set(qn("w:w"), "50")
            e.set(qn("w:type"), "dxa")
            margins.append(e)
        t._tbl.tblPr.append(margins)
        self.first = True

    def figure(self, path: Path, caption, width_mm):
        self.figures += 1
        par = self.add("Normal")
        par.paragraph_format.first_line_indent = 0
        par.paragraph_format.space_before = Pt(8)
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.add_run().add_picture(str(path), width=Mm(width_mm))
        cap = self.add("figurecaption", f"**Fig. {self.figures}.** {caption}")
        cap.paragraph_format.space_before, cap.paragraph_format.space_after = Pt(5), Pt(8)
        self.first = True

    def references(self):
        self.h1("References", numbered=False)
        for key in list(self.cited):
            self.add("referenceitem", REFS[key])

    def save(self, out: Path) -> int:
        """Write the file, render it with LibreOffice and return the number of pages."""
        body = self.d.element.body   # air between a table and the text below it
        for tbl in body.findall(qn("w:tbl")):
            nxt = tbl.getnext()
            if nxt is not None and nxt.tag == qn("w:p"):
                docx.text.paragraph.Paragraph(nxt, self.d._body).paragraph_format.space_before = Pt(7)
        self.d.save(str(out))
        subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(out.parent), str(out)],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return len(PdfReader(str(out.with_suffix(".pdf"))).pages)
