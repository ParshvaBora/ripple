"""Chart builders for the app (Altair, ships with Streamlit). One look everywhere:
thin rounded marks, recessive axes, text in ink colours, colour carries one job each.

Palettes (relation hues checked for colour-blind separation with the dataviz validator):
  relation    categorical, fixed order: competitor, peer, supply chain, substitute,
              complementary
  status      in path / watch / normal (always shown with a text label too)
  sequential  lime -> deep green (the shock calendar)
"""

import altair as alt
import pandas as pd

INK, MUTED, TRACK, CARD = "#111111", "#6F6F68", "#E6E6DF", "#FFFFFF"
LIME, DEEP = "#B5E36F", "#21420F"
RELATION = {
    "competitor": "#E0603F",
    "peer": "#3F6FC6",
    "supply_chain": "#4F8A1E",
    "substitute": "#C2589A",
    "complementary": "#A87A08",
}
STATUS = {"in path": "#C8371F", "watch": "#C98A0B", "normal": "#A3A39B"}
MOVE = {"moved": "#C8371F", "not yet": "#C98A0B", "stayed calm": "#A3A39B"}
SEQ = ["#E6E6DF", "#D7EEAE", "#B5E36F", "#6FAE34", "#2F6B12"]  # 0 = no shock (track)
FONT = "Urbanist, sans-serif"


@alt.theme.register("ripple", enable=True)
def _theme() -> alt.theme.ThemeConfig:
    return {
        "config": {
            "background": "transparent",
            "font": FONT,
            "view": {"stroke": None},
            "axis": {
                "domain": False,
                "ticks": False,
                "gridColor": "#ECECE6",
                "labelColor": MUTED,
                "titleColor": MUTED,
                "titleFontWeight": 500,
                "labelFontSize": 12,
                "titleFontSize": 12,
                "labelPadding": 6,
            },
            "legend": {
                "labelColor": INK,
                "titleColor": MUTED,
                "labelFontSize": 12,
                "symbolType": "circle",
                "orient": "bottom",
            },
            "title": {"color": INK, "font": FONT},
        }
    }


def _scale(d: dict) -> alt.Scale:
    return alt.Scale(domain=list(d), range=list(d.values()))


def risk_donut(t: pd.DataFrame, total_txt: str) -> alt.LayerChart:
    """Where the book's bad-week risk sits: one segment per holding, coloured by status.
    Needs columns holding, status, bad_week, bad_week_txt."""
    base = alt.Chart(t).encode(
        theta=alt.Theta("bad_week:Q", stack=True),
        order=alt.Order("bad_week:Q", sort="descending"),
    )
    # radius from the chart's own size, so a narrow column shrinks the ring instead of
    # clipping it
    ring = base.mark_arc(
        innerRadius=alt.expr("max(min(width, height) / 2 - 34, 40)"),
        outerRadius=alt.expr("max(min(width, height) / 2 - 8, 60)"),
        cornerRadius=6,
        padAngle=0.025,
    ).encode(
        color=alt.Color("status:N", scale=_scale(STATUS), title=None),
        tooltip=[
            alt.Tooltip("holding:N"),
            alt.Tooltip("status:N"),
            alt.Tooltip("bad_week_txt:N", title="bad week could lose"),
        ],
    )
    mid = pd.DataFrame({"t": [total_txt, "bad week, added up"], "dy": [-6, 16], "s": [22, 12]})
    text = (
        alt.Chart(mid)
        .mark_text(font=FONT, color=INK, fontWeight=600)
        .encode(
            text="t:N",
            size=alt.Size("s:Q", legend=None, scale=None),
            yOffset=alt.YOffset("dy:Q", scale=None),
        )
    )
    return (ring + text).properties(height=240)


def chance_bars(t: pd.DataFrame) -> alt.LayerChart:
    """Chance of a big move tomorrow per holding (bar) vs its usual chance (tick).
    Needs holding, status, p_1d, p_usual (fractions)."""
    d = t.assign(chance=100 * t["p_1d"], usual=100 * t["p_usual"])
    top = max(float(d[["chance", "usual"]].max().max()) * 1.15, 5)
    y = alt.Y("holding:N", sort=list(d["holding"]), title=None, axis=alt.Axis(labelLimit=150))
    track = (
        alt.Chart(d.assign(top=top))
        .mark_bar(color=TRACK, cornerRadius=7, height=14)
        .encode(y=y, x=alt.X("top:Q", scale=alt.Scale(domain=[0, top]), title=None))
    )
    bar = (
        alt.Chart(d)
        .mark_bar(cornerRadius=7, height=14)
        .encode(
            y=y,
            x=alt.X("chance:Q", title="chance of a big move tomorrow (%)"),
            color=alt.Color("status:N", scale=_scale(STATUS), title=None),
            tooltip=[
                "holding:N",
                "status:N",
                alt.Tooltip("chance:Q", title="chance tomorrow %", format=".0f"),
                alt.Tooltip("usual:Q", title="usually %", format=".0f"),
            ],
        )
    )
    tick = (
        alt.Chart(d)
        .mark_tick(color=INK, thickness=2, size=20)
        .encode(y=y, x="usual:Q", tooltip=[alt.Tooltip("usual:Q", title="usually %", format=".0f")])
    )
    return (track + bar + tick).properties(height=max(120, 40 * len(d)))


def shock_calendar(days: pd.Series, end: pd.Timestamp, weeks: int = 53) -> alt.Chart:
    """GitHub-style calendar: shocks touching the book per trading day, last ~year.
    days: one entry (a date) per shock."""
    end = pd.Timestamp(end).normalize()
    idx = pd.bdate_range(end - pd.Timedelta(weeks=weeks) + pd.Timedelta(days=1), end)
    n = pd.to_datetime(days).dt.normalize().value_counts().reindex(idx, fill_value=0)
    d = pd.DataFrame({"date": idx, "n": n.to_numpy()})
    d["week"] = ((d["date"] - idx[0].to_period("W").start_time).dt.days // 7).astype(int)
    d["weekday"] = d["date"].dt.strftime("%a")
    d["level"] = pd.cut(d["n"], [-1, 0, 1, 3, 6, 1e9], labels=False).astype(int)
    starts = d[d["date"].dt.day <= 7].groupby(d["date"].dt.to_period("M"))["week"].min()
    labels = {int(w): p.strftime("%b") for p, w in starts.items()}  # whole months only
    expr = " : ".join(f"datum.value == {w} ? '{m}'" for w, m in labels.items()) + " : ''"
    return (
        alt.Chart(d)
        .mark_rect(cornerRadius=3, width=13, height=13)
        .encode(
            x=alt.X(
                "week:O",
                title=None,
                axis=alt.Axis(labelExpr=expr, labelAngle=0, labelOverlap=False, grid=False),
            ),
            y=alt.Y("weekday:O", sort=["Mon", "Tue", "Wed", "Thu", "Fri"], title=None),
            color=alt.Color(
                "level:O",
                scale=alt.Scale(domain=[0, 1, 2, 3, 4], range=SEQ),
                legend=alt.Legend(
                    title="shocks",
                    labelExpr="['0', '1', '2-3', '4-6', '7+'][datum.value]",
                    orient="bottom",
                    direction="horizontal",
                    symbolType="square",
                ),
            ),
            tooltip=[
                alt.Tooltip("date:T", format="%a %d %b %Y"),
                alt.Tooltip("n:Q", title="shocks touching your book"),
            ],
        )
        .properties(height=150)
    )


def ripple_lines(p: pd.DataFrame) -> alt.Chart:
    """Cumulative move vs the market after an event. Needs day, moved_pct, ticker, who,
    name."""
    who = {"stock in the news": INK, "your holding": "#C8371F", "linked firm": "#B9B9B1"}
    return (
        alt.Chart(p)
        .mark_line(point=alt.OverlayMarkDef(size=60, filled=True))
        .encode(
            x=alt.X("day:Q", title="trading days after the event (0 = event day)"),
            y=alt.Y("moved_pct:Q", title="move vs the market since the day before (%)"),
            detail="ticker:N",
            color=alt.Color("who:N", scale=_scale(who), title=None),
            strokeWidth=alt.condition(alt.datum.who == "linked firm", alt.value(1.5), alt.value(3)),
            tooltip=["name", "day", alt.Tooltip("moved_pct", title="moved %", format=".1f")],
        )
        .properties(height=320)
    )


def status_strip(counts: dict[str, int]) -> alt.Chart:
    """One rounded stacked bar: linked firms that moved / not yet / stayed calm."""
    d = pd.DataFrame({"status": list(counts), "n": list(counts.values()), "row": ""})
    d = d[d["n"] > 0]
    return (
        alt.Chart(d)
        .mark_bar(cornerRadius=8, height=22, stroke=CARD, strokeWidth=2)
        .encode(
            x=alt.X("n:Q", stack="zero", axis=None),
            y=alt.Y("row:N", axis=None),
            color=alt.Color("status:N", scale=_scale(MOVE), title=None),
            order=alt.Order("status:N"),
            tooltip=["status:N", alt.Tooltip("n:Q", title="firms")],
        )
        .properties(height=70)
    )


def reliability(r: pd.DataFrame) -> alt.LayerChart:
    """Calibration: what we said (x) vs what happened (y), per decile. Needs p, y,
    forecast (series name)."""
    d = r.assign(said=100 * r["p"], happened=100 * r["y"])
    top = float(d[["said", "happened"]].max().max()) * 1.05
    diag = (
        alt.Chart(pd.DataFrame({"a": [0, top], "b": [0, top]}))
        .mark_line(color=MUTED, strokeDash=[4, 4], strokeWidth=1.5)
        .encode(x="a:Q", y="b:Q")
    )
    names = list(dict.fromkeys(d["forecast"]))
    pts = (
        alt.Chart(d)
        .mark_line(point=alt.OverlayMarkDef(size=70, filled=True), strokeWidth=2)
        .encode(
            x=alt.X("said:Q", title="Ripple said (%)", scale=alt.Scale(domain=[0, top])),
            y=alt.Y("happened:Q", title="it happened (%)", scale=alt.Scale(domain=[0, top])),
            color=alt.Color(
                "forecast:N",
                scale=alt.Scale(domain=names, range=[DEEP, "#6FAE34", "#3F6FC6"][: len(names)]),
                title=None,
            ),
            tooltip=[
                "forecast:N",
                alt.Tooltip("said:Q", format=".1f"),
                alt.Tooltip("happened:Q", format=".1f"),
                alt.Tooltip("n:Q", title="forecasts in bin", format=","),
            ],
        )
    )
    return (diag + pts).properties(height=300)


def breach_bars(b: pd.DataFrame) -> alt.LayerChart:
    """How often each money figure was exceeded vs its promise. Needs figure, exceed_pct,
    target_pct."""
    y = alt.Y("figure:N", sort=list(b["figure"]), title=None, axis=alt.Axis(labelLimit=220))
    bar = (
        alt.Chart(b)
        .mark_bar(cornerRadius=6, height=14, color=LIME)
        .encode(
            y=y,
            x=alt.X("exceed_pct:Q", title="weeks the figure was exceeded (%)"),
            tooltip=[
                "figure:N",
                alt.Tooltip("exceed_pct:Q", title="exceeded %", format=".1f"),
                alt.Tooltip("target_pct:Q", title="promised %", format=".1f"),
            ],
        )
    )
    tick = alt.Chart(b).mark_tick(color=INK, thickness=2, size=24).encode(y=y, x="target_pct:Q")
    return (bar + tick).properties(height=max(120, 40 * len(b)))


def skill_lines(long: pd.DataFrame) -> alt.LayerChart:
    """Evidence sharpening by test year. Needs test_year, skill, estimate."""
    ch = (
        alt.Chart(long)
        .mark_line(point=alt.OverlayMarkDef(size=60, filled=True), strokeWidth=2)
        .encode(
            x=alt.X("test_year:O", title="test year (fitted on all earlier years)"),
            y=alt.Y("skill:Q", title="% lower error than the overall average"),
            color=alt.Color(
                "estimate:N",
                scale=alt.Scale(
                    domain=["relation-type average", "per-link, shrunk"], range=[MUTED, DEEP]
                ),
                title=None,
            ),
            tooltip=["test_year", "estimate", alt.Tooltip("skill", format=".2f")],
        )
    )
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=MUTED).encode(y="y:Q")
    return (ch + zero).properties(height=280)


UP, DOWN = "#3E8E1F", "#C8371F"


def price_area(
    s: pd.Series, base: float, intraday: bool, size: dict | None = None, marks: list | None = None
) -> alt.LayerChart:
    """Apple-Stocks-style price chart: line + soft area, green if above `base` (the
    previous close for 1D, the range's first price otherwise), dashed base line, hover
    crosshair with the price.

    `size` puts Ripple's move sizes on the chart (fractions, e.g. 0.024):
      day      normal daily move (1 sd). 1D charts shade the normal-day range around the
               previous close and draw the big-move lines at 2x (Ripple's big move).
      typical, bad   next-week typical swing and bad-week loss. Longer ranges get a
               cone over the next week from the last price: typical range shaded, the
               bad-week level dashed.
    `marks` are the visitor's own price lines: [{"price", "note"}]."""
    col = UP if s.iloc[-1] >= base else DOWN
    d = pd.DataFrame({"t": s.index.tz_localize(None) if s.index.tz else s.index, "p": s.values})
    last_t, last_p = d["t"].iloc[-1], float(d["p"].iloc[-1])
    levels = [float(d["p"].min()), float(d["p"].max()), base]
    extra = []  # layers drawn under the price
    labels = []  # (y, text, colour)
    t_end = last_t
    if size and intraday and size.get("day"):
        v = size["day"]
        levels += [base * (1 - 2 * v), base * (1 + 2 * v)]
        t0 = d["t"].iloc[0]
        band = pd.DataFrame(
            {"t0": [t0], "t1": [last_t], "lo": [base * (1 - v)], "hi": [base * (1 + v)]}
        )
        extra.append(
            alt.Chart(band)
            .mark_rect(color=TRACK, opacity=0.55)
            .encode(x="t0:T", x2="t1:T", y="lo:Q", y2="hi:Q")
        )
        big = pd.DataFrame({"y": [base * (1 + 2 * v), base * (1 - 2 * v)]})
        extra.append(
            alt.Chart(big)
            .mark_rule(color=STATUS["watch"], strokeDash=[6, 4], strokeWidth=1.5)
            .encode(y="y:Q")
        )
        labels += [
            (base * (1 + 2 * v), f"big move +{200 * v:.1f}%", STATUS["watch"]),
            (base * (1 - 2 * v), f"big move -{200 * v:.1f}%", STATUS["watch"]),
            (base * (1 + v), f"normal day ±{100 * v:.1f}%", MUTED),
        ]
    elif size and not intraday and size.get("typical"):
        tp, bad = size["typical"], size.get("bad")
        span = (d["t"].iloc[-1] - d["t"].iloc[0]) / 12  # the cone takes ~1/12 of the width
        t_end = last_t + max(span, pd.Timedelta(days=7))
        cone = pd.DataFrame(
            {"t0": [last_t], "t1": [t_end], "lo": [last_p * (1 - tp)], "hi": [last_p * (1 + tp)]}
        )
        levels += [last_p * (1 - tp), last_p * (1 + tp)]
        extra.append(
            alt.Chart(cone)
            .mark_rect(color=LIME, opacity=0.35)
            .encode(x="t0:T", x2="t1:T", y="lo:Q", y2="hi:Q")
        )
        labels.append((last_p * (1 + tp), f"next week ±{100 * tp:.1f}%", DEEP, last_t))
        if bad:
            levels.append(last_p * (1 - bad))
            seg = pd.DataFrame({"t0": [last_t], "t1": [t_end], "y": [last_p * (1 - bad)]})
            extra.append(
                alt.Chart(seg)
                .mark_rule(color=STATUS["in path"], strokeDash=[6, 4], strokeWidth=1.5)
                .encode(x="t0:T", x2="t1:T", y="y:Q")
            )
            labels.append(
                (last_p * (1 - bad), f"bad week -{100 * bad:.1f}%", STATUS["in path"], last_t)
            )
    # own lines within reach of the price, so a far-off target does not flatten the chart
    span = 3 * (max(levels) - min(levels)) or base * 0.1
    for m in marks or []:
        y0 = float(m["price"])
        if min(levels) - span <= y0 <= max(levels) + span:
            extra.append(
                alt.Chart(pd.DataFrame({"y": [y0]}))
                .mark_rule(color=INK, strokeWidth=1.5)
                .encode(y="y:Q")
            )
            labels.append((y0, f"{m.get('note') or 'my line'} {y0:,.2f}", INK))
    levels += [y0 for y0, *_ in labels]
    lo, hi = min(levels), max(levels)
    pad = (hi - lo) * 0.08 or hi * 0.01
    y = alt.Y(
        "p:Q",
        title=None,
        scale=alt.Scale(domain=[lo - pad, hi + pad], zero=False),
        axis=alt.Axis(orient="right", format=",.2f", tickCount=5),
    )
    x = alt.X(
        "t:T",
        title=None,
        scale=alt.Scale(domain=[d["t"].iloc[0], t_end]) if t_end != last_t else alt.Undefined,
        axis=alt.Axis(
            format="%H:%M" if intraday else "%d %b %y", labelOverlap=True, grid=False, tickCount=6
        ),
    )
    grad = alt.Gradient(
        gradient="linear",
        x1=1,
        x2=1,
        y1=1,
        y2=0,
        stops=[alt.GradientStop(color=CARD, offset=0), alt.GradientStop(color=col, offset=1)],
    )
    base_chart = alt.Chart(d).encode(x=x)
    area = base_chart.mark_area(
        line={"color": col, "strokeWidth": 2}, color=grad, opacity=0.35
    ).encode(y=y, y2=alt.datum(lo - pad))
    rule = (
        alt.Chart(pd.DataFrame({"b": [base]}))
        .mark_rule(color=MUTED, strokeDash=[3, 4], strokeWidth=1)
        .encode(y="b:Q")
    )
    hover = alt.selection_point(
        fields=["t"], nearest=True, on="pointerover", empty=False, clear="pointerout"
    )
    pts = (
        base_chart.mark_point(size=80, filled=True, color=col)
        .encode(
            y=y,
            opacity=alt.condition(hover, alt.value(1), alt.value(0)),
            tooltip=[
                alt.Tooltip(
                    "t:T",
                    title="time" if intraday else "date",
                    format="%d %b %H:%M" if intraday else "%d %b %Y",
                ),
                alt.Tooltip("p:Q", title="price", format=",.2f"),
            ],
        )
        .add_params(hover)
    )
    cross = (
        base_chart.mark_rule(color=MUTED, strokeWidth=1)
        .encode(opacity=alt.condition(hover, alt.value(0.6), alt.value(0)))
        .transform_filter(hover)
    )
    texts = []
    for yv, tx, c, *at in labels:  # at = [time] to place the label by the cone
        lab = pd.DataFrame({"y": [yv], "txt": [tx], "t": at or [d["t"].iloc[0]]})
        texts.append(
            alt.Chart(lab)
            .mark_text(
                align="right" if at else "left",
                baseline="bottom",
                dx=-4 if at else 4,
                dy=-2,
                fontSize=11,
                fontWeight=600,
                color=c,
            )
            .encode(y="y:Q", text="txt:N", x="t:T")
        )
    return alt.layer(*extra, area, rule, cross, pts, *texts).properties(height=340)
