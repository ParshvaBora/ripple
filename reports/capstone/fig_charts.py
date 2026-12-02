"""Charts for the capstone report, read from results/ and reports/capstone/data/.

Style follows the reference report's charts: Times serif, navy bars with value labels,
grey for comparisons, a single legend box, no chart junk.
"""

import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
DATA = Path(__file__).parent / "data"
NAVY, GREY, LIGHT, GOLD = "#1F3A5F", "#9AA5B1", "#D9DDE2", "#D4A24C"
MK = {"sp500": "S&P 500", "nifty200": "Nifty 200"}


def style():
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 1.0,
            "legend.frameon": True,
            "legend.edgecolor": "#BBBBBB",
            "savefig.dpi": 220,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
        }
    )


def labels(ax, bars, fmt="{:.3f}", dy=0.0, size=10):
    for b in bars:
        h = b.get_height()
        ax.text(
            b.get_x() + b.get_width() / 2,
            h + dy,
            fmt.format(h),
            ha="center",
            va="bottom" if h >= 0 else "top",
            fontsize=size,
        )


# ---------------- plan ----------------
# Each commit goes to the first phase whose pattern it matches (bot "chore(scan)" commits and
# merges are left out). Phases are then shown in order of their first commit.
PHASES = [
    ("Scaffold, data check and feasibility study", r"scaffold|feasibility"),
    ("Results report and references (P5)", r"docs\(report\)|ci\(report\)"),
    ("Stocks page, filings, ML challengers, refit", r"monthly refit|challengers|stocks page"),
    ("Volatility spillover test", r"volatility spillover"),
    ("Options trade and Direction A tests", r"Direction A|options"),
    ("Risk product: portfolio, events, news, brokers", r"portfolio|product|economic|\becon\b"),
    ("Chain reactions and graph Hawkes model", r"chain|Hawkes"),
    ("Event study and learned model (P2, P3)", r"P2|P3"),
    ("LLM company-linkage graph (P1)", r"\(graph\)"),
    ("Exposure Monitor, scan and digest (P4)", r"monitor|Google News"),
]


def phases() -> tuple[pd.DataFrame, pd.DataFrame]:
    log = (
        subprocess.run(
            ["git", "log", "--format=%aI|%s"], cwd=ROOT, capture_output=True, text=True, check=True
        )
        .stdout.strip()
        .splitlines()
    )
    c = pd.DataFrame([x.split("|", 1) for x in log], columns=["when", "msg"])
    c = c[~c["msg"].str.match(r"chore\(scan\)|Merge ")]
    c["when"] = (
        pd.to_datetime(c["when"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    )
    c["phase"] = None
    for name, pat in PHASES:
        free = c["phase"].isna() & c["msg"].str.contains(pat, flags=re.I, regex=True)
        c.loc[free, "phase"] = name
    g = (
        c.dropna(subset=["phase"])
        .groupby("phase")
        .agg(start=("when", "min"), end=("when", "max"), commits=("msg", "size"))
    )
    return g.sort_values("start").reset_index(), c


def gantt(path):
    p, _ = phases()
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    for k, r in enumerate(p.itertuples()):
        end = max(r.end, r.start + pd.Timedelta(hours=5))
        ax.barh(k, end - r.start, left=r.start, color=NAVY, height=0.55)
    ax.set_yticks(range(len(p)), p["phase"])
    ax.invert_yaxis()
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.grid(axis="x", color="#CCCCCC", lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("2026 (commit times, IST)")
    for s in ("left",):
        ax.spines[s].set_visible(False)
    fig.savefig(path)
    plt.close(fig)
    return p


# ---------------- testing ----------------
def junit() -> pd.DataFrame:
    root = ET.parse(DATA / "pytest.xml").getroot()
    rows = []
    for tc in root.iter("testcase"):
        status = "passed"
        if tc.find("failure") is not None or tc.find("error") is not None:
            status = "failed"
        elif tc.find("skipped") is not None:
            status = "skipped"
        rows.append(
            {
                "file": tc.get("classname").split(".")[-1],
                "test": tc.get("name"),
                "seconds": float(tc.get("time", 0)),
                "status": status,
            }
        )
    return pd.DataFrame(rows)


def tests_per_module(path):
    t = junit()
    g = t.groupby("file")["status"].value_counts().unstack(fill_value=0)
    g.index = [i.removeprefix("test_") for i in g.index]
    g = g.sort_index(ascending=False)
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    left = np.zeros(len(g))
    for col, colr, lab in (
        ("passed", NAVY, "Passed"),
        ("skipped", GOLD, "Skipped"),
        ("failed", "#B03A2E", "Failed"),
    ):
        if col in g:
            ax.barh(g.index, g[col], left=left, color=colr, label=lab)
            left += g[col].to_numpy()
    for k, v in enumerate(left):
        ax.text(v + 0.1, k, f"{int(v)}", va="center", fontsize=10)
    ax.set_xlabel("Tests per module")
    ax.legend(loc="lower right")
    fig.savefig(path)
    plt.close(fig)
    return t


def terminal(path):
    """The real pytest run, drawn as a terminal window (absolute paths shortened)."""
    raw = (DATA / "pytest_output.txt").read_text().splitlines()
    out = []
    for line in raw:
        line = re.sub(r"/Users/[^ ]*?/captsone\. ?/?", "ripple/", line)
        if line.startswith("tests/") and "::" in line:
            continue  # one line per file below instead
        if line.startswith(("platform", "collect", "=====", "rootdir")) or "passed" in line:
            out.append(line)
    t = junit()
    per = t.groupby("file").size()
    body = [f"tests/{f}.py".ljust(34) + " " + "." * n for f, n in per.items()]
    lines = ["$ uv run pytest -v --tb=no tests", *out[:3], "", *body, "", out[-1] if out else ""]
    fig = plt.figure(figsize=(9.5, 0.2 * len(lines) + 0.4))
    fig.patch.set_facecolor("#1E1E1E")
    for k, s in enumerate(lines):
        col = "#7EC97E" if "passed" in s else "#E6E6E6"
        fig.text(0.02, 1 - (k + 1) / (len(lines) + 1), s, family="Menlo", fontsize=8.5, color=col)
    fig.savefig(path, facecolor="#1E1E1E", bbox_inches=None)
    plt.close(fig)


# ---------------- results ----------------
GRAPHS = ["LLM", "LLM-rejected", "Industry", "Embedding", "Co-movement"]


def _grouped(ax, data, ylab, fmt, band=None, ref=None):
    x = np.arange(len(GRAPHS))
    w = 0.38
    for k, (u, col) in enumerate((("sp500", NAVY), ("nifty200", GREY))):
        v = data[u]
        b = ax.bar(x + (k - 0.5) * w, v, w, color=col, label=MK[u])
        labels(ax, b, fmt, size=9)
        if band is not None:
            lo, hi = band[u]
            ax.add_patch(
                plt.Rectangle(
                    (x[0] + (k - 1) * w, lo),
                    w,
                    hi - lo,
                    fc="none",
                    ec=GOLD,
                    hatch="////",
                    lw=1.2,
                    zorder=5,
                    label="Random placebo 95% band" if k == 0 else None,
                )
            )
    if ref is not None:
        ax.axhline(ref, color="#555555", lw=1, ls="--")
    ax.set_xticks(x, GRAPHS)
    ax.set_ylabel(ylab)
    ax.legend(loc="upper right")


def direction(path):
    r = pd.read_csv(RES / "prototype" / "results.csv")
    r = r[(r["sample"] == "all") & (r["horizon"] == "h5")]
    rs = pd.read_csv(RES / "prototype" / "random_summary.csv").set_index("universe")
    data = {
        u: r[r["universe"] == u].set_index("graph").loc[GRAPHS, "hit_rate"].to_numpy() for u in MK
    }
    band = {u: (rs.at[u, "hit_lo"], rs.at[u, "hit_hi"]) for u in MK}
    fig, ax = plt.subplots(figsize=(9, 4.4))
    _grouped(ax, data, "Sign-balanced hit rate, CAR[1,5]", "{:.3f}", band, ref=0.5)
    ax.set_ylim(0.485, 0.52)
    fig.savefig(path)
    plt.close(fig)
    return r, rs


def volatility(path):
    v = pd.read_csv(RES / "prototype" / "vol_results.csv")
    v = v[v["window"] == "v5"]
    vr = pd.read_csv(RES / "prototype" / "vol_random_summary.csv").set_index("universe")
    data = {
        u: v[v["universe"] == u].set_index("graph").loc[GRAPHS, "mean_excess"].to_numpy()
        for u in MK
    }
    band = {u: (vr.at[u, "random_lo"], vr.at[u, "random_hi"]) for u in MK}
    fig, ax = plt.subplots(figsize=(9, 4.4))
    _grouped(ax, data, "Mean excess |SAR|, days 1-5", "{:.3f}", band, ref=0)
    fig.savefig(path)
    plt.close(fig)
    return v, vr


def chains(path):
    c = pd.read_csv(RES / "prototype" / "chains_summary.csv")
    keys = ["hop-1 minus control", "T1 primary: hop-2", "hop-3 minus control"]
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    x = np.arange(3)
    for k, (u, col) in enumerate((("sp500", NAVY), ("nifty200", GREY))):
        d = c[c["universe"] == u]
        m = [d[d["test"].str.startswith(s)]["mean"].iloc[0] for s in keys]
        se = [d[d["test"].str.startswith(s)]["se"].iloc[0] for s in keys]
        b = ax.bar(
            x + (k - 0.5) * 0.38,
            m,
            0.38,
            yerr=1.96 * np.array(se),
            capsize=3,
            color=col,
            label=MK[u],
            error_kw={"lw": 1},
        )
        labels(ax, b, "{:.3f}", dy=0.004, size=9)
    ax.set_xticks(x, ["Hop 1", "Hop 2", "Hop 3"])
    ax.set_ylabel("Excess |SAR| vs unconnected firms, days 1-5")
    ax.legend()
    fig.savefig(path)
    plt.close(fig)
    return c


def hawkes(path):
    h = pd.read_csv(RES / "prototype" / "hawkes_tests.csv")
    models = [
        "LLM graph, typed",
        "LLM graph, untyped",
        "industry graph",
        "shuffled LLM graph (x10), max gain",
    ]
    names = [
        "LLM graph\n(typed)",
        "LLM graph\n(untyped)",
        "Industry\ngraph",
        "Best of 10\nshuffled",
    ]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(4)
    for k, (u, col) in enumerate((("sp500", NAVY), ("nifty200", GREY))):
        d = h[h["universe"] == u].set_index("model")
        v = 1e4 * d.loc[models, "gain_per_firm_day"].to_numpy()
        b = ax.bar(x + (k - 0.5) * 0.38, v, 0.38, color=col, label=MK[u])
        labels(ax, b, "{:.2f}", size=9)
    ax.set_xticks(x, names)
    ax.set_ylabel("Log-likelihood gain per firm-day (x1e-4)\nvs self + market model")
    ax.legend()
    fig.savefig(path)
    plt.close(fig)
    return h


def calibration(path):
    r = pd.read_csv(RES / "prototype" / "product_reliability.csv")
    r = r[r["test"] == "T1 big move tomorrow"]
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    top = 100 * max(r["p"].max(), r["y"].max()) * 1.05
    ax.plot([0, top], [0, top], ls="--", color="#777777", lw=1)
    for u, col, mkr in (("sp500", NAVY, "o"), ("nifty200", GREY, "s")):
        d = r[r["universe"] == u]
        ax.plot(100 * d["p"], 100 * d["y"], marker=mkr, color=col, label=MK[u], lw=1.4, ms=6)
    ax.set_xlabel("Forecast chance of a big move tomorrow (%)")
    ax.set_ylabel("Observed share (%)")
    ax.legend()
    fig.savefig(path)
    plt.close(fig)
    return r


def money(path):
    p = pd.read_csv(RES / "prototype" / "product_tests.csv")
    tests = [
        "T3' stock, real 5-day return: typical week",
        "T3' stock, real 5-day return: bad week",
        "T6 book of 10 stocks: typical week",
        "T6 book of 10 stocks: bad week",
    ]
    names = ["Stock,\ntypical week", "Stock,\nbad week", "Book,\ntypical week", "Book,\nbad week"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(4)
    nominal = [p[p["test"] == t]["nominal_pct"].iloc[0] for t in tests]
    ax.bar(x - 0.27, nominal, 0.27, color=LIGHT, label="Promised", edgecolor="#999999")
    for k, (u, col) in enumerate((("sp500", NAVY), ("nifty200", GREY))):
        d = p[p["universe"] == u].set_index("test")
        b = ax.bar(x + k * 0.27, d.loc[tests, "exceed_pct"], 0.27, color=col, label=MK[u])
        labels(ax, b, "{:.1f}", size=9)
    ax.set_xticks(x, names)
    ax.set_ylabel("Weeks outside the band (%)")
    ax.legend()
    fig.savefig(path)
    plt.close(fig)
    return p


def challengers(path):
    c = pd.read_csv(RES / "prototype" / "challengers.csv")
    models = [
        "LightGBM, with graph",
        "LightGBM, no graph",
        "Hawkes, no graph",
        "Neural net (MLP), with graph",
    ]
    names = ["LightGBM\n+ graph", "LightGBM\nno graph", "Hawkes\nno graph", "MLP\n+ graph"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.0))
    for ax, u in zip(axs, MK, strict=True):
        d = c[c["universe"] == u].set_index("model").loc[models]
        g = 1e4 * d["vs_hawkes_gain_per_firm_day"].to_numpy()
        se = 1e4 * 1.96 * d["vs_hawkes_se"].to_numpy()
        lim = -25
        shown = np.maximum(g, lim)
        ax.bar(range(4), shown, color=[NAVY, NAVY, GREY, GOLD])
        ax.errorbar(range(3), g[:3], yerr=se[:3], fmt="none", ecolor="#333333", capsize=3, lw=1)
        ax.axhline(0, color="#333333", lw=0.8)
        ax.set_ylim(lim - 3, 10)
        ax.set_xticks(range(4), names, fontsize=10)
        ax.set_title(MK[u], fontsize=12)
        for k, v in enumerate(g):
            txt = f"{v:.1f}" + (" (off scale)" if v < lim else "")
            yy = max(v, lim)
            ax.text(
                k,
                yy + (0.6 if v >= 0 else -0.6),
                txt,
                ha="center",
                va="bottom" if v >= 0 else "top",
                fontsize=9,
            )
    axs[0].set_ylabel("Gain vs typed graph Hawkes\n(log-lik per firm-day, x1e-4)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return c


def timing(path):
    f = pd.read_csv(DATA / "forecast_timing.csv")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    a = f[f["days"] == 750]
    axs[0].plot(a["firms"], 1000 * a["seconds"], marker="o", color=NAVY)
    axs[0].set_xlabel("Firms N (T = 750 days)")
    axs[0].set_ylabel("Forecast time (ms)")
    b = f[f["firms"] == f["firms"].max()].sort_values("days")
    axs[1].plot(b["days"], 1000 * b["seconds"], marker="s", color=GREY)
    axs[1].set_xlabel(f"Days T (N = {int(f['firms'].max())} firms)")
    for ax in axs:
        ax.set_ylim(bottom=0)
        ax.grid(color="#E5E5E5")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return f


def pages(path):
    p = pd.read_csv(DATA / "page_timing.csv")
    names = {
        "home": "My ripple risk",
        "stocks": "Stocks",
        "news": "News",
        "event": "Event ripple",
        "shocks": "Today's shocks",
        "map": "Ripple map",
        "score": "Scorecard",
        "method": "Evidence & method",
    }
    fig, ax = plt.subplots(figsize=(8, 3.8))
    y = [names[k] for k in p["page"]][::-1]
    b = ax.barh(y, p["seconds"][::-1], color=NAVY)
    for r in b:
        ax.text(
            r.get_width() + 0.05,
            r.get_y() + r.get_height() / 2,
            f"{r.get_width():.2f} s",
            va="center",
            fontsize=10,
        )
    ax.set_xlabel("Headless render time, first run (s)")
    fig.savefig(path)
    plt.close(fig)
    return p


def make(out: Path) -> dict:
    style()
    return {
        "phases": gantt(out / "fig_gantt.png"),
        "tests": tests_per_module(out / "fig_tests.png"),
        "direction": direction(out / "fig_direction.png"),
        "vol": volatility(out / "fig_volatility.png"),
        "chains": chains(out / "fig_chains.png"),
        "hawkes": hawkes(out / "fig_hawkes.png"),
        "calib": calibration(out / "fig_calibration.png"),
        "money": money(out / "fig_money.png"),
        "chall": challengers(out / "fig_challengers.png"),
        "timing": timing(out / "fig_timing.png"),
        "pages": pages(out / "fig_pages.png"),
        "terminal": terminal(out / "fig_terminal.png"),
    }
