"""Small python-docx layer that applies the MIT-WPU B.Tech report format.

Format (BTECH-REPORT FORMAT-SEMESTER-2026-27): Times New Roman; chapter titles 16 bold,
sub-headings 14 bold, text 12; line spacing 1.5 with 0 pt before/after; text justified;
no page numbers on the title page and certificate; Roman numbers (centred) from the
acknowledgement to the lists; Arabic numbers (centred) from Chapter 1.
Tables: caption above, grey header row, thin borders. Figures: caption below, bold, centred.
"""

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import (
    WD_ALIGN_PARAGRAPH,
    WD_BREAK,
    WD_LINE_SPACING,
    WD_TAB_ALIGNMENT,
    WD_TAB_LEADER,
)
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

FONT = "Times New Roman"


def _font(run, size=12, bold=False, italic=False, color=None):
    run.font.name = FONT
    run._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color:
        run.font.color.rgb = RGBColor.from_string(color)


def _spacing(p, line=1.5, before=0, after=0):
    pf = p.paragraph_format
    pf.space_before, pf.space_after = Pt(before), Pt(after)
    pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    pf.line_spacing = line


def rich(p, text, size=12, base_bold=False, italic=False):
    """Add text with **bold** spans."""
    parts = text.split("**")
    for k, s in enumerate(parts):
        if s:
            _font(p.add_run(s), size, bold=base_bold or k % 2 == 1, italic=italic)


class Report:
    def __init__(self):
        self.d = Document()
        st = self.d.styles["Normal"]
        st.font.name, st.font.size = FONT, Pt(12)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        s = self.d.sections[0]
        s.page_width, s.page_height = Cm(21.0), Cm(29.7)
        s.left_margin, s.right_margin = Inches(1.25), Inches(1.0)
        s.top_margin, s.bottom_margin = Inches(1.0), Inches(1.0)
        self.toc: list[tuple[int, str]] = []  # (level, text) headings for the contents
        self.figures: list[str] = []
        self.tables: list[str] = []
        self.chapter = 0
        self.fig_n = self.tab_n = 0
        self.sec_n = self.sub_n = 0
        for name in ("Figure Caption", "Table Caption"):
            self.d.styles.add_style(name, 1)

    # ---------------- sections and page numbers ----------------
    def new_section(self, numbering: str | None, start: int | None = None):
        """numbering: None (no number), 'lowerRoman' or 'decimal'."""
        sec = self.d.add_section(WD_SECTION.NEW_PAGE)
        sec.footer.is_linked_to_previous = False
        ftr = sec.footer.paragraphs[0]
        for r in list(ftr.runs):
            r._element.getparent().remove(r._element)
        pg = sec._sectPr.find(qn("w:pgNumType"))
        if pg is None:
            pg = OxmlElement("w:pgNumType")
            sec._sectPr.append(pg)
        if numbering:
            pg.set(qn("w:fmt"), numbering)
            if start is not None:
                pg.set(qn("w:start"), str(start))
            ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
            self._page_field(ftr)
        return sec

    @staticmethod
    def _page_field(p):
        r = p.add_run()
        _font(r, 11)
        for tag, text in (("begin", None), (None, "PAGE"), ("end", None)):
            if tag:
                e = OxmlElement("w:fldChar")
                e.set(qn("w:fldCharType"), tag)
            else:
                e = OxmlElement("w:instrText")
                e.set(qn("xml:space"), "preserve")
                e.text = text
            r._element.append(e)

    def page_break(self):
        p = self.d.add_paragraph()
        p.add_run().add_break(WD_BREAK.PAGE)

    # ---------------- text ----------------
    def centre(self, text, size=12, bold=False, italic=False, before=0, after=0, line=1.15):
        p = self.d.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _spacing(p, line, before, after)
        rich(p, text, size, bold, italic)
        return p

    def para(self, text, indent=True, size=12, align="justify", italic=False):
        p = self.d.add_paragraph()
        p.alignment = {
            "justify": WD_ALIGN_PARAGRAPH.JUSTIFY,
            "left": WD_ALIGN_PARAGRAPH.LEFT,
            "right": WD_ALIGN_PARAGRAPH.RIGHT,
            "center": WD_ALIGN_PARAGRAPH.CENTER,
        }[align]
        _spacing(p)
        if indent:
            p.paragraph_format.first_line_indent = Inches(0.5)
        rich(p, text, size, italic=italic)
        return p

    def bullets(self, items, size=12):
        for it in items:
            p = self.d.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            _spacing(p)
            p.paragraph_format.left_indent = Inches(0.5)
            p.paragraph_format.first_line_indent = Inches(-0.25)
            rich(p, "•\t" + it, size)
            p.paragraph_format.tab_stops.add_tab_stop(Inches(0.5))

    # ---------------- headings ----------------
    def part(self, text):
        self.centre(text, 13, bold=True, after=6)

    def chapter_title(self, title, numbered=True, part=None):
        if numbered:
            self.chapter += 1
            self.sec_n = self.fig_n = self.tab_n = 0
            text = f"Chapter {self.chapter}: {title}"
        else:
            text = title
        if part:
            self.part(part)
        p = self.centre(text, 16, bold=True, after=12, line=1.5)
        p.paragraph_format.keep_with_next = True
        self.toc.append((1, text))
        return p

    def h2(self, title, numbered=True):
        if numbered:
            self.sec_n += 1
            self.sub_n = 0
            title = f"{self.chapter}.{self.sec_n} {title}"
        p = self.d.add_paragraph()
        _spacing(p, 1.5, 10, 2)
        p.paragraph_format.keep_with_next = True
        rich(p, title, 14, base_bold=True)
        self.toc.append((2, title))
        return p

    def h3(self, title):
        self.sub_n += 1
        title = f"{self.chapter}.{self.sec_n}.{self.sub_n} {title}"
        p = self.d.add_paragraph()
        _spacing(p, 1.5, 6, 0)
        p.paragraph_format.keep_with_next = True
        rich(p, title, 12, base_bold=True)
        return p

    # ---------------- figures and tables ----------------
    def figure(self, path, caption, width=6.0):
        self.fig_n += 1
        cap = f"Figure {self.chapter}.{self.fig_n}: {caption}"
        p = self.d.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _spacing(p, 1.0, 6, 2)
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(str(path), width=Inches(width))
        c = self.d.add_paragraph(style="Figure Caption")
        c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _spacing(c, 1.15, 2, 10)
        rich(c, cap, 11, base_bold=True)
        self.figures.append(cap)
        return f"Figure {self.chapter}.{self.fig_n}"

    def next_figure(self):
        return f"Figure {self.chapter}.{self.fig_n + 1}"

    def next_table(self):
        return f"Table {self.chapter}.{self.tab_n + 1}"

    def table(self, caption, header, rows, widths=None, size=10):
        self.tab_n += 1
        cap = f"Table {self.chapter}.{self.tab_n}: {caption}"
        c = self.d.add_paragraph(style="Table Caption")
        c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _spacing(c, 1.15, 8, 4)
        c.paragraph_format.keep_with_next = True
        rich(c, cap, 11, base_bold=True)
        self.tables.append(cap)
        t = self.d.add_table(rows=1 + len(rows), cols=len(header))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        total = 6.25
        widths = widths or [total / len(header)] * len(header)
        scale = total / sum(widths)
        for i, row in enumerate([header, *rows]):
            for j, val in enumerate(row):
                cell = t.cell(i, j)
                cell.width = Inches(widths[j] * scale)
                p = cell.paragraphs[0]
                _spacing(p, 1.0, 1, 1)
                rich(p, str(val), size, base_bold=(i == 0))
                if i == 0:
                    sh = OxmlElement("w:shd")
                    sh.set(qn("w:val"), "clear")
                    sh.set(qn("w:color"), "auto")
                    sh.set(qn("w:fill"), "D9D9D9")
                    cell._tc.get_or_add_tcPr().append(sh)
        # repeat header row on page breaks
        trPr = t.rows[0]._tr.get_or_add_trPr()
        h = OxmlElement("w:tblHeader")
        h.set(qn("w:val"), "true")
        trPr.append(h)
        sp = self.d.add_paragraph()
        _spacing(sp, 1.0, 0, 4)
        return f"Table {self.chapter}.{self.tab_n}"

    # ---------------- contents ----------------
    def listing(self, entries, pages, indent_level=False):
        """Static contents lines with dot leaders; pages = {text: page label}."""
        for level, text in entries:
            p = self.d.add_paragraph()
            _spacing(p, 1.3, 0, 0)
            p.paragraph_format.left_indent = (
                Inches(0.3 * (level - 1)) if indent_level else Inches(0)
            )
            p.paragraph_format.tab_stops.add_tab_stop(
                Inches(6.25), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS
            )
            _font(p.add_run(text), 12 if level == 1 else 11.5, bold=(level == 1 and indent_level))
            _font(p.add_run("\t" + pages.get(text, "")), 12 if level == 1 else 11.5)

    def image(self, path, width, before=0, after=0):
        p = self.d.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _spacing(p, 1.0, before, after)
        p.add_run().add_picture(str(path), width=Inches(width))

    def save(self, path):
        self.d.save(str(path))
