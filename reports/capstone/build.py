"""Build the capstone report (MIT-WPU B.Tech format) as .docx and, through Pages, .pdf.

    uv run --with python-docx==1.2.0 python reports/capstone/build.py [--figures] [--no-pdf]

Two passes: the first PDF gives the page of every heading, figure and table; the second
build writes those page numbers into the contents and lists. Every number in the text is
computed in facts.py from committed result files.
"""

import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import content_a as A  # noqa: E402
import content_b as B  # noqa: E402
import facts  # noqa: E402
from engine import Report  # noqa: E402

OUT = HERE / "out"
ASSETS = HERE / "assets"
APPLESCRIPT = """
on run argv
    set inPath to POSIX file (item 1 of argv)
    set outPath to POSIX file (item 2 of argv)
    tell application "Pages"
        set d to open inPath
        delay 3
        export d to outPath as PDF
        close d saving no
    end tell
end run
"""
FRONT = ["ACKNOWLEDGEMENT", "ABSTRACT", "CONTENTS", "LIST OF FIGURES", "LIST OF TABLES"]


def roman(k: int) -> str:
    vals = [(10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")]
    s = ""
    for v, r in vals:
        while k >= v:
            s, k = s + r, k - v
    return s


def title_page(R):
    R.image(ASSETS / "cnt_image1.png", 1.3, after=4)
    R.centre("MIT WORLD PEACE UNIVERSITY", 16, bold=True)
    R.centre("School of Computer Engineering and Technology", 12, bold=True)
    R.centre("124, Paud Road, Kothrud, Pune 411038, Maharashtra- India", 10)
    R.centre("Web: www.mitwpu.edu.in", 10, after=14)
    R.centre("Project Report", 14, bold=True)
    R.centre("on", 11, after=6)
    R.centre(A.TITLE, 17, bold=True, after=14)
    R.centre("Submitted by", 11, italic=True, after=4)
    for name, prn in A.TEAM:
        R.centre(f"{name} (PRN: {prn})", 12, bold=True)
    R.centre(
        f"Group No.: {A.GROUP} | In-house Capstone Project | Domain: Machine Learning for Finance",
        10,
        before=6,
        after=12,
    )
    R.centre("Under the Internal Guidance of", 11, italic=True)
    R.centre(A.GUIDE, 13, bold=True, after=14)
    R.centre("B.Tech (Computer Science & Engineering)", 12, bold=True)
    R.centre("School of Computer Engineering and Technology", 11)
    R.centre("MIT World Peace University, Kothrud, Pune 411 038, Maharashtra, India", 11)
    R.centre("2026-2027", 12, bold=True, before=6)


def certificate(R):
    R.image(ASSETS / "cnt_image2.png", 5.0, after=10)
    R.centre("SCHOOL OF COMPUTER ENGINEERING AND TECHNOLOGY", 13, bold=True, after=8)
    R.centre("C E R T I F I C A T E", 16, bold=True, after=14)
    names = (
        ", ".join(f"{n} (PRN {p})" for n, p in A.TEAM[:-1])
        + f" and {A.TEAM[-1][0]} (PRN {A.TEAM[-1][1]})"
    )
    R.para(
        f"This is to certify that {names} of B.Tech (Computer Science & Engineering) have completed their project "
        f"titled “{A.TITLE}” and have submitted this Capstone Project Report towards fulfilment of the "
        "requirement for the Degree - Bachelor of Computer Science & Engineering (BTech-CSE) for the academic year "
        "2026-2027.",
        indent=False,
    )
    for _ in range(4):
        R.para("", indent=False)
    t = R.d.add_table(rows=6, cols=2)
    left = [
        "Signature:",
        A.GUIDE,
        "Project Guide",
        "School of Computer Engineering and Technology",
        "MIT World Peace University, Pune",
        "",
    ]
    right = [
        "Signature:",
        "Dr. Balaji M Patil",
        "Program Director",
        "School of Computer Engineering and Technology",
        "MIT World Peace University, Pune",
        "",
    ]
    from engine import rich

    for i, (a, b) in enumerate(zip(left, right, strict=True)):
        for j, txt in enumerate((a, b)):
            p = t.cell(i, j).paragraphs[0]
            rich(p, txt, 11, base_bold=(i == 1))
    R.para("", indent=False)
    R.para("Date: ____________________", indent=False)


def acknowledgement(R):
    R.centre("ACKNOWLEDGEMENT", 16, bold=True, after=12, line=1.5)
    R.para(
        f"We express our sincere gratitude to our project guide, {A.GUIDE}, for guidance, review and "
        "encouragement throughout the capstone project, and for feedback on the problem definition, the "
        "pre-registration of our tests and the allocation of the four modules."
    )
    R.para(
        "We thank the School of Computer Engineering and Technology and MIT World Peace University, Pune, for "
        "the academic framework, resources and report guidelines within which this work was carried out."
    )
    R.para(
        "We also acknowledge the researchers whose recent work on LLM-built company networks, network Hawkes "
        "models and the evaluation of language models on financial data formed the basis of our survey, and "
        "the maintainers of the open-source libraries and free data services the project depends on."
    )
    for name, _ in A.TEAM:
        R.para(name, indent=False, align="right")


def abstract(R, F):
    sp = F["p2"].loc[("sp500", "LLM")]
    vs, vr = F["vol"].loc[("sp500", "LLM")], F["vol_rand"]
    hk = F["hawkes"].loc[("sp500", "LLM graph, typed")]
    t1 = F["pt"].loc[("sp500", "T1 big move tomorrow")]
    R.centre("ABSTRACT", 16, bold=True, after=12, line=1.5)
    R.para(
        "When one company makes a large, unexpected move, its competitors, suppliers and customers often move too. "
        "Ripple studies how such shocks spread through a company-linkage graph built by a large language model "
        "(LLM) from company descriptions alone, and turns the parts that survive testing into a risk monitor for "
        f"investors. The graph covers the S&P 500, the Nifty 200 and {F['graph']['niftyext']['firms']} Indian "
        f"mid/small caps: {n_(F['graph']['sp500']['candidates'])} S&P 500 candidate pairs were labelled by "
        f"{F['graph']['sp500']['model']} with relation, direction, confidence and a reason, with firm names "
        "masked, and frozen with SHA-256 hashes before any return was computed."
    )
    R.para(
        "Every test was pre-registered and run once. In the S&P 500, linked firms do not move in a predictable "
        f"direction (sign-balanced hit rate {sp['hit_rate']:.3f}, z = {sp['hit_z']:.2f}), but they move more than "
        f"usual after a shock (excess |SAR| {vs['mean_excess']:.3f}, t = {vs['t']:.1f}, beating 200 shuffled graphs, "
        f"p = {vr.at['sp500', 'p_value']:.3f}), the effect propagates along multi-step chains, and a typed graph "
        f"Hawkes model improves out-of-sample forecasts of big moves (t = {hk['t']:.1f}), beating industry links, "
        "shuffled graphs, LightGBM and a neural network. Results after the LLM's training cutoff confirm the gain "
        "in India but not yet in the US."
    )
    R.para(
        "The product, a Streamlit application refreshed by a daily GitHub Actions scan, shows each holding's "
        f"calibrated chance of a big move (calibration error {t1['ece_pp']:.2f} percentage points), money at "
        "risk from bands that pass Value-at-Risk backtests, the linked firms of any event, live prices, headlines "
        f"and filings, with private per-user data and Google sign-in. All {F['tests_total']} automated tests pass."
    )
    R.para(
        "**Keywords:** large language models, company-linkage graph, event study, shock propagation, Hawkes "
        "process, risk management, forecast calibration.",
        indent=False,
    )


def n_(x):
    return f"{int(x):,}"


def content(R, F, phases):
    A.chapter1(R, F)
    for ch in (A.chapter2, A.chapter3, A.chapter4, A.chapter5):
        R.page_break()
        ch(R, F)
    R.page_break()
    A.chapter6(R, F, phases)
    for ch in (B.chapter7, B.chapter8, B.chapter9, B.chapter10, B.chapter11, B.chapter12):
        R.page_break()
        ch(R, F)
    R.page_break()
    B.back_matter(R, F)
    R.page_break()
    B.part_b(R, F)


def build(F, phases, entries=None, pages=None) -> Report:
    R = Report()
    title_page(R)
    R.new_section(None)
    certificate(R)
    R.new_section("lowerRoman", 1)
    acknowledgement(R)
    R.page_break()
    abstract(R, F)
    R.page_break()
    pages = pages or {}
    if entries:
        toc, figs, tabs = entries
        R.centre("CONTENTS", 16, bold=True, after=10, line=1.5)
        front = [(1, t.title()) for t in FRONT[1:2]] + [
            (1, "List of Figures"),
            (1, "List of Tables"),
        ]
        R.listing([(1, "Abstract"), *front[1:], *toc], pages, indent_level=True)
        R.page_break()
        R.centre("LIST OF FIGURES", 16, bold=True, after=10, line=1.5)
        R.listing([(2, f) for f in figs], pages)
        R.page_break()
        R.centre("LIST OF TABLES", 16, bold=True, after=10, line=1.5)
        R.listing([(2, t) for t in tabs], pages)
    R.new_section("decimal", 1)
    content(R, F, phases)
    return R


def to_pdf(docx: Path, pdf: Path) -> bool:
    script = OUT / "topdf.applescript"
    script.write_text(APPLESCRIPT)
    r = subprocess.run(
        ["osascript", str(script), str(docx), str(pdf)], capture_output=True, text=True
    )
    return r.returncode == 0 and pdf.exists()


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def page_map(pdf: Path, entries) -> dict:
    n_pages = int(
        re.search(
            r"Pages:\s+(\d+)",
            subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout,
        ).group(1)
    )
    text = [
        norm(
            subprocess.run(
                ["pdftotext", "-f", str(k), "-l", str(k), "-layout", str(pdf), "-"],
                capture_output=True,
                text=True,
            ).stdout
        )
        for k in range(1, n_pages + 1)
    ]
    flat = [re.sub(r" ", "", t) for t in text]

    def first(s, start=0):
        key = re.sub(r" ", "", norm(s))[:45]
        for k in range(start, n_pages):
            if key in flat[k]:
                return k
        return None

    ack, ch1 = first("ACKNOWLEDGEMENT"), None
    lists_end = first("LIST OF TABLES", ack or 0) or 0
    ch1 = first("Chapter 1: Introduction", lists_end + 1)
    pages = {}

    def label(k):
        return str(k - ch1 + 1) if k >= ch1 else roman(k - ack + 1)

    for t in ("Abstract", "List of Figures", "List of Tables"):
        k = first(t.upper(), ack)
        if k is not None:
            pages[t] = label(k)
    toc, figs, tabs = entries
    for _, t in toc:
        k = first(t, ch1)
        if k is not None:
            pages[t] = label(k)
    for t in figs + tabs:
        k = first(t, ch1)
        if k is not None:
            pages[t] = label(k)
    return pages


def main():
    OUT.mkdir(exist_ok=True)
    if "--figures" in sys.argv:
        import fig_arch
        import fig_uml

        fig_arch.make(A.FIG)
        fig_uml.make(A.FIG)
    import fig_charts

    fig_charts.style()
    phases, _ = fig_charts.phases()
    if "--figures" in sys.argv:
        fig_charts.make(A.FIG)
    F = facts.load()
    dry = build(F, phases)
    entries = (dry.toc, dry.figures, dry.tables)
    docx, pdf = OUT / "Ripple_Capstone_Report.docx", OUT / "Ripple_Capstone_Report.pdf"
    build(F, phases, entries).save(docx)
    if "--no-pdf" in sys.argv or not to_pdf(docx, pdf):
        print("saved", docx, "(no PDF: Pages export unavailable or skipped)")
        return
    pages = page_map(pdf, entries)
    missing = [t for _, t in entries[0] if t not in pages] + [
        t for t in entries[1] + entries[2] if t not in pages
    ]
    build(F, phases, entries, pages).save(docx)
    to_pdf(docx, pdf)
    print("saved", docx, "and", pdf, f"({len(pages)} page numbers; missing: {missing[:5]})")


if __name__ == "__main__":
    main()
