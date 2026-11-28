"""Entry point: `python -m ripple.model --config configs/prototype.yaml`.

P3 learned model on the same events as P2. For every (source shock, shortlist pair),
predict whether the peer moves with the shock over CAR[1,5], walk-forward by year:
rule baseline vs logistic regression vs LightGBM. Writes p3_*.csv and figures to
results/prototype/.
"""

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

from ripple.feasibility.config import load_config
from ripple.graph import freeze
from ripple.model import dataset, learn, plots
from ripple.study.__main__ import horizons_of, prepare


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Ripple P3 learned model")
    p.add_argument("--config", default="configs/prototype.yaml")
    p.add_argument("--universe", default=None)
    a = p.parse_args(argv)
    matplotlib.use("Agg")
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    freeze.verify_lock(Path(cfg["graph"]["dir"]))
    fcfg = load_config(cfg["study"]["feasibility_config"])
    mcfg = cfg["model"]
    horizons = horizons_of(fcfg)
    short = f"h{fcfg['horizons']['short'][1]}"
    out_dir = Path(cfg["study"]["results_dir"])
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    tabs = {k: [] for k in ("metrics", "by_year", "importance", "deciles", "rows")}
    for u in [a.universe] if a.universe else cfg["universes"]:
        rng = np.random.default_rng(cfg["seed"])
        prep = prepare(cfg, fcfg, u)
        g = pd.read_csv(Path(cfg["graph"]["dir"]) / f"llm_graph_{u}.csv")
        df, feats = dataset.build_dataset(prep, g, horizons, short, cfg["study"]["comove_min_obs"])
        print(f"[{u}] {len(df):,} rows, {len(feats)} features, base rate {df['y'].mean():.3f}")
        pr, imp = learn.walk_forward(df, feats, mcfg, cfg["seed"])
        met, by_year = learn.evaluate(pr, f"car_{short}", mcfg["n_boot"], rng)
        tabs["metrics"].append(met.assign(universe=u))
        tabs["by_year"].append(by_year.assign(universe=u))
        tabs["importance"].append(imp.assign(universe=u))
        tabs["deciles"].append(learn.deciles(pr).assign(universe=u))
        tabs["rows"].append(
            df.groupby("year")
            .agg(n_rows=("y", "size"), base_rate=("y", "mean"))
            .reset_index()
            .assign(universe=u)
        )
    t = {k: pd.concat(v, ignore_index=True) for k, v in tabs.items()}
    for k, v in t.items():
        v.to_csv(out_dir / f"p3_{k}.csv", index=False)
    figs = {
        "fig_p5_auc_by_year": plots.fig_auc_by_year(t["by_year"]),
        "fig_p6_importance": plots.fig_importance(t["importance"]),
        "fig_p7_calibration": plots.fig_deciles(t["deciles"]),
    }
    for name, fig in figs.items():
        fig.savefig(out_dir / "figures" / f"{name}.png", dpi=150, bbox_inches="tight")
    cols = [
        "universe",
        "model",
        "auc",
        "auc_lo",
        "auc_hi",
        "log_loss_skill_pct",
        "all_hit_rate",
        "all_hit_z",
        "top10_hit_rate",
        "top10_hit_z",
    ]
    print(t["metrics"][cols].round(4).to_string(index=False))
    print(f"wrote {len(t)} tables and {len(figs)} figures to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
