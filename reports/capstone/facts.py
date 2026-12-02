"""Every number quoted in the capstone report, computed from committed files."""

import json
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
P = RES / "prototype"
DATA = Path(__file__).parent / "data"
MK = {"sp500": "S&P 500", "nifty200": "Nifty 200"}


def f(x, d=3):
    return f"{x:.{d}f}"


def lines_of(paths) -> int:
    return sum(len(p.read_text().splitlines()) for p in paths)


def load() -> dict:
    F: dict = {}
    # ---------------- tests ----------------
    root = ET.parse(DATA / "pytest.xml").getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    F["tests_total"] = int(suite.get("tests"))
    F["tests_failed"] = int(suite.get("failures")) + int(suite.get("errors"))
    F["tests_skipped"] = int(suite.get("skipped"))
    F["tests_passed"] = F["tests_total"] - F["tests_failed"] - F["tests_skipped"]
    F["tests_seconds"] = float(suite.get("time"))
    out = (DATA / "pytest_output.txt").read_text()
    F["python"] = re.search(r"Python (\d+\.\d+\.\d+)", out).group(1)
    F["pytest"] = re.search(r"pytest-(\d+\.\d+\.\d+)", out).group(1)
    per = {}
    for tc in root.iter("testcase"):
        per.setdefault(tc.get("classname").split(".")[-1], []).append(tc.get("name"))
    F["tests_per_file"] = per
    F["test_files"] = len(per)
    # ---------------- code size ----------------
    src = sorted((ROOT / "src" / "ripple").rglob("*.py"))
    F["py_files"] = len(src) + 1
    F["loc_src"] = lines_of(src)
    F["loc_app"] = lines_of([ROOT / "app" / "ripple_app.py"])
    F["loc_css"] = lines_of([ROOT / "app" / "theme.css"])
    F["loc_tests"] = lines_of(sorted((ROOT / "tests").glob("test_*.py")))
    F["loc_by_pkg"] = {
        d.name: (len(list(d.glob("*.py"))), lines_of(sorted(d.glob("*.py"))))
        for d in sorted((ROOT / "src" / "ripple").iterdir())
        if d.is_dir() and d.name != "__pycache__"
    }
    for m in ("events.py", "config.py"):  # top-level modules
        F["loc_by_pkg"][m] = (1, lines_of([ROOT / "src" / "ripple" / m]))
    log = subprocess.run(
        ["git", "log", "--format=%ad|%s", "--date=short"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    F["commits"] = len(log)
    F["bot_commits"] = sum("chore(scan)" in x for x in log)
    F["first_day"], F["last_day"] = log[-1].split("|")[0], log[0].split("|")[0]
    # ---------------- feasibility ----------------
    g = pd.read_csv(RES / "feasibility" / "gates.csv")
    F["gates"] = g
    cov = pd.read_csv(RES / "feasibility" / "coverage_summary.csv").set_index("universe")
    F["cov"] = cov
    ev = pd.read_csv(RES / "feasibility" / "event_counts.csv")
    F["events3"] = ev[ev["sigma"] == 3.0].set_index("universe")
    # ---------------- graph ----------------
    gr = {}
    for u in ("sp500", "nifty200", "niftyext"):
        lg = pd.read_csv(ROOT / "graph" / f"llm_graph_{u}.csv")
        txt = pd.read_csv(ROOT / "graph" / f"company_text_{u}.csv")
        gr[u] = {
            "candidates": len(lg),
            "linked": int((lg["relation"] != "unrelated").sum()),
            "unrelated": int((lg["relation"] == "unrelated").sum()),
            "relations": lg["relation"].value_counts().to_dict(),
            "confidence": lg["confidence"].value_counts().to_dict(),
            "firms": len(txt),
            "model": lg["model"].mode().iloc[0],
        }
    F["graph"] = gr
    F["lock"] = json.loads((ROOT / "graph" / "GRAPH.lock").read_text())
    # ---------------- direction (P2) ----------------
    r = pd.read_csv(P / "results.csv")
    F["p2"] = r[(r["sample"] == "all") & (r["horizon"] == "h5")].set_index(["universe", "graph"])
    F["p2_h20"] = r[(r["sample"] == "all") & (r["horizon"] == "h20")].set_index(
        ["universe", "graph"]
    )
    F["p2_rand"] = pd.read_csv(P / "random_summary.csv").set_index("universe")
    F["p2_n"] = F["p2"].loc[("sp500", "LLM")]
    F["p3"] = pd.read_csv(P / "p3_metrics.csv")
    # ---------------- volatility ----------------
    v = pd.read_csv(P / "vol_results.csv")
    F["vol"] = v[v["window"] == "v5"].set_index(["universe", "graph"])
    F["vol_rand"] = pd.read_csv(P / "vol_random_summary.csv").set_index("universe")
    # ---------------- chains / Hawkes / econ ----------------
    F["chains"] = pd.read_csv(P / "chains_summary.csv")
    F["hawkes"] = pd.read_csv(P / "hawkes_tests.csv").set_index(["universe", "model"])
    F["econ"] = pd.read_csv(P / "econ_tests.csv")
    F["options"] = pd.read_csv(P / "options_summary.csv")
    F["dira"] = pd.read_csv(P / "direction_a" / "summary.csv")
    # ---------------- product tests ----------------
    pt = pd.read_csv(P / "product_tests.csv")
    F["pt"] = pt.set_index(["universe", "test"])
    nl = pd.read_csv(P / "news_labels.csv")
    col = [c for c in nl.columns if "topic" in c.lower()][0]
    F["news_n"], F["news_on"] = (
        len(nl),
        int(nl[col].astype(str).str.lower().isin(["1", "true", "yes", "on-topic"]).sum()),
    )
    F["chall"] = pd.read_csv(P / "challengers.csv").set_index(["universe", "model"])
    F["post"] = pd.read_csv(P / "challengers_post_cutoff.csv")
    # ---------------- monitor ----------------
    al = {}
    for u in MK:
        a = pd.read_csv(ROOT / "app_data" / f"alerts_{u}.csv")
        s = a[a["scored"] == True]  # noqa: E712
        al[u] = {
            "n": len(a),
            "simulated": int((a["source"] == "simulated").sum()),
            "live": int((a["source"] == "live").sum()),
            "scored": len(s),
            "beat": float((s["realised_excess"] > s["control_excess"]).mean()),
            "days": s["date"].nunique(),
        }
    F["alerts"] = al
    F["scan"] = {
        u: json.loads((ROOT / "app_data" / u / "scan_status.json").read_text()) for u in MK
    }
    # ---------------- performance ----------------
    F["ftime"] = pd.read_csv(DATA / "forecast_timing.csv")
    F["ptime"] = pd.read_csv(DATA / "page_timing.csv")
    req = (ROOT / "app" / "requirements.txt").read_text().split()
    F["app_reqs"] = [x for x in req if "==" in x]
    pyp = (ROOT / "pyproject.toml").read_text()
    F["pins"] = dict(re.findall(r'"([A-Za-z0-9_.\-]+)==([0-9][^"]*)"', pyp))
    return F
