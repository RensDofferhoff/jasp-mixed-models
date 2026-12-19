"""Theme-free Altair / Vega-Lite v6 + `jasp_graphs` plot builders for `jasp_mixed_models`."""

from __future__ import annotations

import json
import math
from typing import Any, Mapping, Sequence

import altair as alt
import numpy as np
import polars as pl
from scipy import stats

import jasp
import jasp_graphs as jg

from ._common import (
    INTERACTION_SEP,
    PreparedMixedData,
    format_level_value,
    format_stanova_param_title,
    norm_ci,
)


def _combine_factor_cols(df: pl.DataFrame, cols: Sequence[str]) -> tuple[list[str], list[str]]:
    if not cols:
        return [], []
    if len(cols) == 1:
        c = cols[0]
        s = df.get_column(c)
        vals = [format_level_value(v) for v in s.to_list()]
        if isinstance(s.dtype, pl.Enum):
            lvls = list(s.dtype.categories)
        elif s.dtype.is_numeric():
            lvls = list(dict.fromkeys(format_level_value(v) for v in sorted(set(s.to_list()))))
        else:
            lvls = sorted(set(vals))
        return vals, lvls

    col_lists = [[format_level_value(v) for v in df.get_column(c).to_list()] for c in cols]
    vals = [" / ".join(parts) for parts in zip(*col_lists)]
    uniq_sets = []
    for c, lst in zip(cols, col_lists):
        s = df.get_column(c)
        if isinstance(s.dtype, pl.Enum):
            uniq_sets.append(list(s.dtype.categories))
        elif s.dtype.is_numeric():
            uniq_sets.append(list(dict.fromkeys(format_level_value(v) for v in sorted(set(s.to_list())))))
        else:
            uniq_sets.append(sorted(set(lst)))
    import itertools

    present = set(vals)
    lvls = [" / ".join(comb) for comb in itertools.product(*uniq_sets) if " / ".join(comb) in present]
    return vals, lvls


def _gaussian_kde(vals: np.ndarray, grid: np.ndarray) -> np.ndarray:
    n = len(vals)
    if n < 2:
        return np.zeros_like(grid)
    sd = float(np.std(vals, ddof=1))
    q75, q25 = np.percentile(vals, [75, 25])
    iqr = float(q75 - q25)
    sigma = min(sd, iqr / 1.34) if (sd > 0.0 and iqr > 0.0) else max(sd, 1e-6)
    bw = max(0.9 * sigma * (n ** (-0.2)), 1e-6)
    diff = (grid[:, None] - vals[None, :]) / bw
    return np.mean(np.exp(-0.5 * diff * diff), axis=1) / (bw * math.sqrt(2.0 * math.pi))


def _compute_cell_summary(
    bg_df: pl.DataFrame,
    x_lvls: Sequence[str],
    t_lvls: Sequence[str],
    ci_type: str,
    ci_level: float,
    model_emm_df: pl.DataFrame | None,
    x_cols: Sequence[str],
    t_cols: Sequence[str],
    p_cols: Sequence[str],
    panel_val: str,
    *,
    morey_mult: float | None = None,
) -> pl.DataFrame:
    ci_lvl = norm_ci(ci_level)
    has_trace = len(t_lvls) > 0

    if "y_adj" in bg_df.columns and morey_mult is not None:
        bg_adj = bg_df
        eff_mult = float(morey_mult)
    elif ci_type == "within" and bg_df.height > 0:
        cell_counts = bg_df.group_by("bg_id").agg(pl.len().alias("_nc"))
        max_cells = int(cell_counts.get_column("_nc").max() or 0)
        if max_cells <= 1:
            raise ValueError("within-subject SE only possible if within-subject factors present.")
        cell_cols = ["p_lbl", "x_lbl", "t_lbl"] if "p_lbl" in bg_df.columns else ["x_lbl", "t_lbl"]
        n_cells = bg_df.select(cell_cols).unique().height
        subj_means = bg_df.group_by("bg_id").agg(pl.col("y_val").mean().alias("_sm"))
        grand_mean = float(bg_df.get_column("y_val").mean() or 0.0)
        bg_adj = bg_df.join(subj_means, on="bg_id", how="left").with_columns(
            (pl.col("y_val") - pl.col("_sm") + grand_mean).alias("y_adj")
        )
        eff_mult = math.sqrt(n_cells / (n_cells - 1.0)) if n_cells > 1 else 1.0
    else:
        bg_adj = bg_df.with_columns(pl.col("y_val").alias("y_adj"))
        eff_mult = 1.0

    rows: list[dict[str, Any]] = []
    ts = list(t_lvls) if has_trace else ["__single__"]
    # Vary x fastest inside each trace (matching R afex_plot / EstimatesTable order)
    for tv in ts:
        for xv in x_lvls:
            sub = bg_adj.filter(pl.col("x_lbl") == xv)
            if has_trace:
                sub = sub.filter(pl.col("t_lbl") == tv)
            n = sub.height
            est = float("nan")
            lo = float("nan")
            hi = float("nan")

            if ci_type in ("model", "none") and model_emm_df is not None and model_emm_df.height > 0:
                m_df = model_emm_df
                if p_cols:
                    p_vals, _ = _combine_factor_cols(m_df, p_cols)
                    m_df = m_df.with_columns(pl.Series("__p", p_vals)).filter(pl.col("__p") == panel_val)
                x_vals, _ = _combine_factor_cols(m_df, x_cols)
                m_df = m_df.with_columns(pl.Series("__x", x_vals)).filter(pl.col("__x") == xv)
                if has_trace:
                    t_vals, _ = _combine_factor_cols(m_df, t_cols)
                    m_df = m_df.with_columns(pl.Series("__t", t_vals)).filter(pl.col("__t") == tv)
                if m_df.height > 0:
                    est = float(m_df.get_column("estimate").mean())
                    if ci_type == "model":
                        lo = float(m_df.get_column("lower").mean())
                        hi = float(m_df.get_column("upper").mean())
            elif n > 0:
                yv = sub.get_column("y_val").to_numpy()
                est = float(np.nanmean(yv))
                if ci_type != "none" and n > 1:
                    vals_se = sub.get_column("y_adj").to_numpy()
                    s = float(np.nanstd(vals_se, ddof=1)) * eff_mult
                    se = s / math.sqrt(n)
                    tc = float(stats.t.ppf(0.5 + 0.5 * ci_lvl, df=n - 1))
                    lo = est - tc * se
                    hi = est + tc * se

            if math.isfinite(est):
                rows.append(
                    {
                        "x_lbl": xv,
                        "t_lbl": tv if has_trace else "__single__",
                        "mean": est,
                        "lo": lo if math.isfinite(lo) else est,
                        "hi": hi if math.isfinite(hi) else est,
                    }
                )

    if not rows:
        return pl.DataFrame(schema={"x_lbl": pl.String, "t_lbl": pl.String, "mean": pl.Float64, "lo": pl.Float64, "hi": pl.Float64})
    return pl.DataFrame(rows)


def _single_effects_chart(
    bg_slice: pl.DataFrame,
    summary_df: pl.DataFrame,
    x_lvls: Sequence[str],
    t_lvls: Sequence[str],
    x_title: str,
    y_title: str,
    trace_title: str,
    opts: Any,
) -> alt.Chart | alt.LayerChart:
    has_trace = len(t_lvls) > 0
    n_x = len(x_lvls)
    n_t = len(t_lvls) if has_trace else 1
    dodge_w = float(opts.plot_dodge) if has_trace else 0.0
    alpha_val = max(0.05, min(1.0, float(opts.plot_transparency)))
    rel_data = max(0.2, float(opts.plot_relative_size_data))
    show_ci = opts.plot_ci_type != "none"
    elem = str(opts.plot_background_element)

    use_color = has_trace and (bool(opts.plot_levels_by_color) or bool(opts.plot_levels_by_fill))
    use_shape = has_trace and bool(opts.plot_levels_by_shape)
    use_dash = has_trace and bool(opts.plot_levels_by_linetype)

    show_leg = has_trace and opts.plot_legend_position != "none"
    leg_obj = (
        alt.Legend(title=trace_title, orient=opts.plot_legend_position)
        if show_leg
        else None
    )

    color_enc = (
        alt.Color("t_lbl:N", title=trace_title, sort=list(t_lvls), legend=leg_obj)
        if use_color
        else None
    )
    shape_enc = (
        alt.Shape("t_lbl:N", title=trace_title, sort=list(t_lvls), legend=leg_obj)
        if use_shape
        else None
    )
    dash_enc = (
        alt.StrokeDash("t_lbl:N", title=trace_title, sort=list(t_lvls), legend=leg_obj)
        if use_dash
        else None
    )

    x_idx_map = {xv: float(i) for i, xv in enumerate(x_lvls)}
    t_idx_map = {tv: float(i) for i, tv in enumerate(t_lvls)}

    def _calc_x(xv: str, tv: str) -> float:
        xi = x_idx_map[xv]
        if not has_trace or n_t <= 1:
            return xi
        ti = t_idx_map[tv]
        return xi + ((ti / (n_t - 1.0)) - 0.5) * dodge_w

    tick_vals = list(range(n_x))
    label_expr = " || ".join(
        f"(datum.value == {i} ? {json.dumps(x_lvls[i])} : '')" for i in range(n_x)
    )
    x_axis = alt.Axis(values=tick_vals, labelExpr=label_expr, grid=False, title=x_title)
    x_scale = alt.Scale(domain=[-0.5, n_x - 0.5])
    y_scale = alt.Scale(zero=False)

    def _x(field: str) -> alt.X:
        return alt.X(f"{field}:Q", axis=x_axis, scale=x_scale, title=x_title)

    def _y(field: str) -> alt.Y:
        return alt.Y(f"{field}:Q", title=y_title, scale=y_scale)

    layers: list[alt.Chart] = []

    if bg_slice.height > 0:
        x_bases = [
            _calc_x(xv, tv)
            for xv, tv in zip(bg_slice.get_column("x_lbl").to_list(), bg_slice.get_column("t_lbl").to_list())
        ]
        bg_work = bg_slice.with_columns(pl.Series("x_base", x_bases))
        cell_span = max(0.08, dodge_w / (n_t * 1.4)) if (has_trace and n_t > 1) else 0.18

        if elem in ("violin", "boxplot", "boxjitter"):
            vio_rows: list[dict[str, Any]] = []
            box_rows: list[dict[str, Any]] = []
            out_rows: list[dict[str, Any]] = []
            for xv in x_lvls:
                ts = list(t_lvls) if has_trace else ["__single__"]
                for tv in ts:
                    sub = bg_work.filter(pl.col("x_lbl") == xv)
                    if has_trace:
                        sub = sub.filter(pl.col("t_lbl") == tv)
                    if sub.height == 0:
                        continue
                    xp = float(sub.get_column("x_base")[0])
                    gv = sub.get_column("y_val").to_numpy()
                    gr = sub.get_column("_row_id").to_list()

                    if elem == "violin" and len(gv) >= 2 and float(np.std(gv, ddof=1)) > 0.0:
                        lo_g, hi_g = float(np.min(gv)), float(np.max(gv))
                        pad = max((hi_g - lo_g) * 0.15, 1e-3)
                        grid = np.linspace(lo_g - pad, hi_g + pad, 64)
                        dens = _gaussian_kde(gv, grid)
                        pk = float(np.max(dens))
                        if not math.isfinite(pk) or pk <= 0.0:
                            pk = 1.0
                        hw = cell_span * min(1.2, max(0.3, float(opts.plot_element_width)))
                        sc = (dens / pk) * hw
                        cid = f"{xv}|{tv}"
                        for val_y, s_val in zip(grid.tolist(), sc.tolist()):
                            vio_rows.append(
                                {
                                    "x_lbl": xv,
                                    "t_lbl": tv,
                                    "value": val_y,
                                    "x_lo": xp - s_val,
                                    "x_hi": xp + s_val,
                                    "cell_id": cid,
                                }
                            )

                    if elem in ("boxplot", "boxjitter"):
                        q1, med, q3 = [float(v) for v in np.percentile(gv, [25, 50, 75])]
                        iqr = q3 - q1
                        is_out = (gv < q1 - 1.5 * iqr) | (gv > q3 + 1.5 * iqr)
                        inl = gv[~is_out]
                        hw = cell_span * 0.75 * min(1.2, max(0.3, float(opts.plot_element_width)))
                        box_rows.append(
                            {
                                "x_lbl": xv,
                                "t_lbl": tv,
                                "x": xp,
                                "x_lo": xp - hw,
                                "x_hi": xp + hw,
                                "w_lo": float(np.min(inl)) if len(inl) > 0 else float(np.min(gv)),
                                "q1": q1,
                                "median": med,
                                "q3": q3,
                                "w_hi": float(np.max(inl)) if len(inl) > 0 else float(np.max(gv)),
                            }
                        )
                        if elem == "boxplot" and np.any(is_out):
                            for r_id, ov in zip(
                                [r for r, flag in zip(gr, is_out.tolist()) if flag],
                                gv[is_out].tolist(),
                            ):
                                out_rows.append(
                                    {
                                        "_row_id": int(r_id),
                                        "x_lbl": xv,
                                        "t_lbl": tv,
                                        "x": xp,
                                        "value": float(ov),
                                    }
                                )

            if vio_rows:
                vdf = pl.DataFrame(vio_rows)
                venc: dict[str, Any] = {
                    "x": _x("x_lo"),
                    "x2": "x_hi:Q",
                    "y": _y("value"),
                    "detail": "cell_id:N",
                }
                if color_enc is not None:
                    venc["color"] = color_enc
                layers.append(
                    alt.Chart(vdf)
                    .mark_area(orient="horizontal", opacity=alpha_val * 0.55, strokeWidth=1.0)
                    .encode(**venc)
                )

            if box_rows:
                bdf = pl.DataFrame(box_rows)
                wenc: dict[str, Any] = {"x": _x("x"), "y": _y("w_lo"), "y2": "w_hi:Q"}
                if color_enc is not None:
                    wenc["color"] = color_enc
                layers.append(
                    alt.Chart(bdf)
                    .mark_rule(strokeWidth=1.2, opacity=alpha_val)
                    .encode(**wenc)
                )
                renc: dict[str, Any] = {
                    "x": _x("x_lo"),
                    "x2": "x_hi:Q",
                    "y": _y("q1"),
                    "y2": "q3:Q",
                    "tooltip": [
                        alt.Tooltip("x_lbl:N", title=x_title),
                        alt.Tooltip("q1:Q", format=".3f", title="Q1"),
                        alt.Tooltip("median:Q", format=".3f", title="Median"),
                        alt.Tooltip("q3:Q", format=".3f", title="Q3"),
                    ],
                }
                if color_enc is not None:
                    renc["color"] = color_enc
                layers.append(
                    alt.Chart(bdf)
                    .mark_rect(opacity=alpha_val * 0.7, strokeWidth=1.0)
                    .encode(**renc)
                )
                layers.append(
                    alt.Chart(bdf)
                    .mark_rule(strokeWidth=2.0)
                    .encode(x=_x("x_lo"), x2="x_hi:Q", y=_y("median"))
                )

            if out_rows:
                odf = pl.DataFrame(out_rows)
                sel_o = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
                oenc: dict[str, Any] = {
                    "x": _x("x"),
                    "y": _y("value"),
                    "opacity": alt.when(sel_o).then(alt.value(0.9)).otherwise(alt.value(0.35)),
                    "size": alt.when(sel_o).then(alt.value(55)).otherwise(alt.value(32)),
                    "tooltip": [
                        alt.Tooltip("_row_id:Q", title="Row"),
                        alt.Tooltip("x_lbl:N", title=x_title),
                        alt.Tooltip("value:Q", format=".3f", title=y_title),
                    ],
                }
                if color_enc is not None:
                    oenc["color"] = color_enc
                layers.append(
                    alt.Chart(odf)
                    .mark_circle()
                    .encode(**oenc)
                    .add_params(sel_o)
                )

        if elem in ("jitter", "beeswarm", "boxjitter"):
            jw = min(cell_span * 0.8, max(0.0, float(opts.plot_jitter_width)))
            jh = max(0.0, float(opts.plot_jitter_height))
            seed_val = int(opts.seed) if bool(opts.set_seed) else 42
            rng = np.random.default_rng(seed_val)
            xb = bg_work.get_column("x_base").to_numpy()
            yv = bg_work.get_column("y_val").to_numpy()
            x_jit = xb + (rng.uniform(-jw, jw, size=len(xb)) if jw > 0 else 0.0)
            y_jit = yv + (rng.uniform(-jh, jh, size=len(yv)) if jh > 0 else 0.0)
            jdf = bg_work.with_columns(
                [pl.Series("x_jit", x_jit), pl.Series("y_jit", y_jit)]
            )
            pt_tt = [
                alt.Tooltip("_row_id:Q", title="Row"),
                alt.Tooltip("x_lbl:N", title=x_title),
                alt.Tooltip("y_val:Q", format=".3f", title=y_title),
            ]
            if has_trace:
                pt_tt.insert(1, alt.Tooltip("t_lbl:N", title=trace_title))
            sel_j = alt.selection_point(name="jasp_select", fields=["_row_id"], toggle=True)
            jenc: dict[str, Any] = {
                "x": _x("x_jit"),
                "y": _y("y_jit"),
                "opacity": alt.when(sel_j).then(alt.value(min(1.0, alpha_val + 0.15))).otherwise(alt.value(max(0.15, alpha_val * 0.35))),
                "size": alt.when(sel_j).then(alt.value(56)).otherwise(alt.value(30)),
                "tooltip": pt_tt,
            }
            if color_enc is not None:
                jenc["color"] = color_enc
            if shape_enc is not None:
                jenc["shape"] = shape_enc
            layers.append(
                alt.Chart(jdf)
                .mark_point(filled=True, strokeWidth=0.4)
                .encode(**jenc)
                .add_params(sel_j)
            )

        if elem == "count":
            cdf = bg_work.with_columns(pl.col("y_val").round(4).alias("y_round"))
            grouped = cdf.group_by(["x_lbl", "t_lbl", "y_round"]).agg(
                [
                    pl.col("x_base").first().alias("x_base"),
                    pl.col("y_val").first().alias("y_val"),
                    pl.len().alias("cnt"),
                ]
            )
            cenc: dict[str, Any] = {
                "x": _x("x_base"),
                "y": _y("y_val"),
                "size": alt.Size("cnt:Q", title="Count", legend=None),
                "tooltip": [
                    alt.Tooltip("x_lbl:N", title=x_title),
                    alt.Tooltip("y_val:Q", format=".3f", title=y_title),
                    alt.Tooltip("cnt:Q", title="Count"),
                ],
            }
            if color_enc is not None:
                cenc["color"] = color_enc
            if shape_enc is not None:
                cenc["shape"] = shape_enc
            layers.append(
                alt.Chart(grouped)
                .mark_point(filled=True, opacity=alpha_val)
                .encode(**cenc)
            )

    if summary_df.height > 0:
        x_pos = [
            _calc_x(xv, tv)
            for xv, tv in zip(summary_df.get_column("x_lbl").to_list(), summary_df.get_column("t_lbl").to_list())
        ]
        sdf = summary_df.with_columns(pl.Series("x_pos", x_pos))

        if show_ci:
            eb_enc: dict[str, Any] = {
                "x": _x("x_pos"),
                "y": _y("lo"),
                "y2": "hi:Q",
            }
            if color_enc is not None:
                eb_enc["color"] = color_enc
            layers.append(
                alt.Chart(sdf)
                .mark_rule(strokeWidth=1.6 * rel_data)
                .encode(**eb_enc)
            )
            for bnd in ("lo", "hi"):
                tk_enc: dict[str, Any] = {"x": _x("x_pos"), "y": _y(bnd)}
                if color_enc is not None:
                    tk_enc["color"] = color_enc
                layers.append(
                    alt.Chart(sdf)
                    .mark_tick(thickness=1.6 * rel_data, size=10, orient="horizontal")
                    .encode(**tk_enc)
                )

        if n_x >= 2:
            ln_enc: dict[str, Any] = {
                "x": _x("x_pos"),
                "y": _y("mean"),
                "order": alt.Order("x_pos:Q"),
            }
            if color_enc is not None:
                ln_enc["color"] = color_enc
            if dash_enc is not None:
                ln_enc["strokeDash"] = dash_enc
            if has_trace and color_enc is None and dash_enc is None:
                ln_enc["detail"] = "t_lbl:N"
            layers.append(
                alt.Chart(sdf)
                .mark_line(strokeWidth=2.0 * rel_data)
                .encode(**ln_enc)
            )

        fg_tt = [
            alt.Tooltip("x_lbl:N", title=x_title),
            alt.Tooltip("mean:Q", format=".3f", title="Mean"),
        ]
        if has_trace:
            fg_tt.insert(1, alt.Tooltip("t_lbl:N", title=trace_title))
        if show_ci:
            fg_tt.extend(
                [
                    alt.Tooltip("lo:Q", format=".3f", title="Lower"),
                    alt.Tooltip("hi:Q", format=".3f", title="Upper"),
                ]
            )
        pt_enc: dict[str, Any] = {
            "x": _x("x_pos"),
            "y": _y("mean"),
            "tooltip": fg_tt,
        }
        if color_enc is not None:
            pt_enc["color"] = color_enc
        if shape_enc is not None:
            pt_enc["shape"] = shape_enc
        layers.append(
            alt.Chart(sdf)
            .mark_point(filled=True, size=80 * rel_data)
            .encode(**pt_enc)
        )

    chart: alt.Chart | alt.LayerChart = alt.layer(*layers) if len(layers) > 1 else layers[0]
    res_kw: dict[str, str] = {}
    if use_color:
        res_kw["color"] = "shared"
    if use_shape:
        res_kw["shape"] = "shared"
    if use_dash:
        res_kw["strokeDash"] = "shared"
    if res_kw and isinstance(chart, alt.LayerChart):
        chart = chart.resolve_scale(**res_kw).resolve_legend(**res_kw)

    w_px = max(320, min(900, int(opts.plot_width)))
    h_px = max(240, min(700, int(opts.plot_height)))
    return chart.properties(width=w_px, height=h_px)


def emit_effects_plots(
    report: jasp.Report,
    prep: PreparedMixedData,
    opts: Any,
    *,
    model_emm_df: pl.DataFrame | None = None,
) -> None:
    x_orig = list(opts.plot_horizontal_axis or [])
    trace_orig = list(opts.plot_separate_lines or [])
    panel_orig = list(opts.plot_separate_plots or [])
    bg_orig = list(opts.plot_background_data or [])

    x_safe = [prep.orig_to_safe[v] for v in x_orig if v in prep.orig_to_safe]
    trace_safe = [prep.orig_to_safe[v] for v in trace_orig if v in prep.orig_to_safe]
    panel_safe = [prep.orig_to_safe[v] for v in panel_orig if v in prep.orig_to_safe]
    bg_safe = [prep.orig_to_safe[v] for v in bg_orig if v in prep.orig_to_safe]

    if not x_safe:
        return

    cont_plot_vars = [
        prep.safe_to_display.get(v, v)
        for v in (*x_safe, *trace_safe, *panel_safe)
        if prep.is_num_safe.get(v, False)
    ]
    if cont_plot_vars:
        report.callout(
            "plots/callout_continuous_axis",
            f"Effects plots require categorical or ordinal variables on axes/lines/panels (continuous variable(s): {', '.join(dict.fromkeys(cont_plot_vars))}).",
            title="Plot",
            level="warning",
        )
        return

    if not bg_safe:
        report.callout(
            "plots/callout_missing_bg",
            "At least one random effects grouping factor needs to be selected in field 'Background data show'.",
            title="Plot",
            level="warning",
        )
        return

    if not (
        bool(opts.plot_levels_by_color)
        or bool(opts.plot_levels_by_shape)
        or bool(opts.plot_levels_by_linetype)
        or bool(opts.plot_levels_by_fill)
    ):
        report.callout(
            "plots/callout_distinguish",
            "Factor levels need to be distinguished by at least one feature. Please check one of the 'Distinguish factor levels' options.",
            title="Plot",
            level="warning",
        )
        return

    # Build Polars DataFrame from safe factor levels + y + _row_id
    cols_needed = list(dict.fromkeys([*x_safe, *trace_safe, *panel_safe, *bg_safe]))
    df_dict: dict[str, Any] = {
        "_row_id": prep.rids.tolist(),
        "y": prep.y.tolist(),
    }
    for c in cols_needed:
        if c in prep.factor_codes_safe:
            lvls = prep.factor_levels_safe[c]
            codes = prep.factor_codes_safe[c]
            df_dict[c] = pl.Series(c, [lvls[int(k)] for k in codes], dtype=pl.Enum(lvls))
        else:
            df_dict[c] = [str(v) for v in prep.cont_vals_safe[c].tolist()]
    df = pl.DataFrame(df_dict)

    if opts.plot_background_element == "violin" and len(bg_safe) == 1:
        if df.get_column(bg_safe[0]).n_unique() < 3:
            report.callout(
                "plots/callout_violin",
                "Violin geom requires that the random effects grouping factor has at least 3 levels.",
                title="Plot",
                level="warning",
            )
            return

    x_vals, x_lvls = _combine_factor_cols(df, x_safe)
    if trace_safe:
        t_vals, t_lvls = _combine_factor_cols(df, trace_safe)
    else:
        t_vals, t_lvls = ["__single__"] * df.height, []
    if panel_safe:
        p_vals, p_lvls = _combine_factor_cols(df, panel_safe)
    else:
        p_vals, p_lvls = ["__all__"] * df.height, ["__all__"]
    bg_vals, _ = _combine_factor_cols(df, bg_safe)

    work_df = pl.DataFrame(
        {
            "_row_id": df.get_column("_row_id"),
            "bg_id": bg_vals,
            "p_lbl": p_vals,
            "x_lbl": x_vals,
            "t_lbl": t_vals,
            "y": df.get_column("y"),
        }
    )
    bg_df = work_df.group_by(["bg_id", "p_lbl", "x_lbl", "t_lbl"], maintain_order=True).agg(
        [
            pl.col("_row_id").first().alias("_row_id"),
            pl.col("y").mean().alias("y_val"),
        ]
    )

    x_title = INTERACTION_SEP.join(prep.safe_to_display.get(s, s) for s in x_safe)
    y_title = prep.safe_to_display.get("y", "y")
    trace_title = (
        INTERACTION_SEP.join(prep.safe_to_display.get(s, s) for s in trace_safe)
        if trace_safe
        else ""
    )
    panel_title = (
        INTERACTION_SEP.join(prep.safe_to_display.get(s, s) for s in panel_safe)
        if panel_safe
        else ""
    )

    ci_lvl = norm_ci(opts.plot_ci_level)
    ci_pct = f"{100.0 * ci_lvl:g}"
    y_axis_lbl = f"{y_title} ({ci_pct}% CI)" if opts.plot_ci_type != "none" else y_title

    est_rows_all: list[dict[str, Any]] = []
    w_px = max(320, min(900, int(opts.plot_width)))
    h_px = max(240, min(700, int(opts.plot_height)))

    # Cousineau-Morey within-subject adjustment across ALL (x, trace, panel) cells before slicing by panel
    if opts.plot_ci_type == "within" and bg_df.height > 0:
        cell_counts = bg_df.group_by("bg_id").agg(pl.len().alias("_nc"))
        max_cells = int(cell_counts.get_column("_nc").max() or 0)
        if max_cells <= 1:
            raise ValueError("within-subject SE only possible if within-subject factors present.")
        n_cells_global = bg_df.select(["p_lbl", "x_lbl", "t_lbl"]).unique().height
        subj_means = bg_df.group_by("bg_id").agg(pl.col("y_val").mean().alias("_sm"))
        grand_mean = float(bg_df.get_column("y_val").mean() or 0.0)
        bg_df = bg_df.join(subj_means, on="bg_id", how="left").with_columns(
            (pl.col("y_val") - pl.col("_sm") + grand_mean).alias("y_adj")
        )
        global_morey_mult = math.sqrt(n_cells_global / (n_cells_global - 1.0)) if n_cells_global > 1 else 1.0
    else:
        bg_df = bg_df.with_columns(pl.col("y_val").alias("y_adj"))
        global_morey_mult = 1.0

    for pi, pv in enumerate(p_lvls, start=1):
        jasp.check_cancelled()
        bg_slice = bg_df.filter(pl.col("p_lbl") == pv)
        sum_df = _compute_cell_summary(
            bg_df=bg_slice,
            x_lvls=x_lvls,
            t_lvls=t_lvls,
            ci_type=opts.plot_ci_type,
            ci_level=opts.plot_ci_level,
            model_emm_df=model_emm_df,
            x_cols=x_safe,
            t_cols=trace_safe,
            p_cols=panel_safe,
            panel_val=pv,
            morey_mult=global_morey_mult,
        )
        chart = _single_effects_chart(
            bg_slice=bg_slice,
            summary_df=sum_df,
            x_lvls=x_lvls,
            t_lvls=t_lvls,
            x_title=x_title,
            y_title=y_axis_lbl,
            trace_title=trace_title,
            opts=opts,
        )
        title_str = (
            f"Effects Plot \u2014 {y_title} ({panel_title}: {pv})"
            if panel_safe
            else f"Effects Plot \u2014 {y_title}"
        )
        report.plot(f"plots/effects_{pi}", title_str, chart, width=w_px, height=h_px)

        if bool(opts.plot_estimates_table) and sum_df.height > 0:
            for row in sum_df.iter_rows(named=True):
                row_obj: dict[str, Any] = {"x_col": row["x_lbl"]}
                if trace_safe:
                    row_obj["t_col"] = row["t_lbl"]
                if panel_safe:
                    row_obj["p_col"] = pv
                row_obj["mean"] = float(row["mean"])
                if opts.plot_ci_type != "none":
                    row_obj["lowerCI"] = float(row["lo"])
                    row_obj["upperCI"] = float(row["hi"])
                est_rows_all.append(row_obj)

    if bool(opts.plot_estimates_table) and est_rows_all:
        ecols: list[dict[str, Any]] = [{"key": "x_col", "label": x_title, "type": "string"}]
        if trace_safe:
            ecols.append({"key": "t_col", "label": trace_title, "type": "string"})
        if panel_safe:
            ecols.append({"key": "p_col", "label": panel_title, "type": "string"})
        ecols.append({"key": "mean", "label": "Mean", "type": "number"})
        if opts.plot_ci_type != "none":
            ot = f"{ci_pct}% CI"
            ecols.extend(
                [
                    {"key": "lowerCI", "label": "Lower", "type": "number", "overtitle": ot},
                    {"key": "upperCI", "label": "Upper", "type": "number", "overtitle": ot},
                ]
            )
        report.table(
            "plots/estimates_table",
            "Estimated Means" if opts.plot_ci_type == "none" else "Estimated Means and Confidence Intervals",
            columns=ecols,
            rows=est_rows_all,
        )


# ── Bayesian MCMC Sampling Diagnostics Plots ─────────────────────────────────


def _canon_term_lookup(
    comps: Sequence[str],
    orig_to_safe: Mapping[str, str],
    available_keys: Sequence[str],
) -> str | None:
    sv = [orig_to_safe[c] for c in comps if c in orig_to_safe]
    if not sv:
        return None
    cand = ":".join(sv)
    if cand in available_keys:
        return cand
    key_canon = ":".join(sorted(sv))
    for ak in available_keys:
        if ":".join(sorted(ak.split(":"))) == key_canon:
            return ak
    return None


def emit_diagnostic_plots(
    report: jasp.Report,
    stanova_samples: Mapping[str, tuple[list[str], np.ndarray]],
    prep: PreparedMixedData,
    opts: Any,
) -> None:
    from ._common import parse_term_entries

    h_entries = parse_term_entries(opts.mcmc_diagnostics_horizontal)
    v_entries = parse_term_entries(opts.mcmc_diagnostics_vertical)
    if not h_entries:
        return

    dtype = str(opts.mcmc_diagnostics_type)
    if dtype == "scatterplot" and not v_entries:
        return

    avail = list(stanova_samples.keys())
    h_key = _canon_term_lookup(h_entries[0], prep.orig_to_safe, avail)
    if h_key is None:
        return

    pnames1, arr1 = stanova_samples[h_key]  # arr1 shape: (n_chains, n_draws, n_params)
    n_chains, n_draws, n_par1 = arr1.shape

    if dtype == "scatterplot":
        v_key = _canon_term_lookup(v_entries[0], prep.orig_to_safe, avail)
        if v_key is None:
            return
        pnames2, arr2 = stanova_samples[v_key]
        n_par2 = arr2.shape[2]
        nodes: list[Any] = []
        idx = 0
        chain_labels = [f"Chain {c + 1}" for c in range(n_chains) for _ in range(n_draws)]
        for i in range(n_par1):
            for j in range(n_par2):
                jasp.check_cancelled()
                idx += 1
                lbl1 = format_stanova_param_title(pnames1[i], prep.fixed_vars_safe, prep.safe_to_display)
                lbl2 = format_stanova_param_title(pnames2[j], prep.fixed_vars_safe, prep.safe_to_display)
                df = pl.DataFrame(
                    {
                        "x": arr1[:, :, i].ravel().tolist(),
                        "y": arr2[:, :, j].ravel().tolist(),
                        "chain": chain_labels,
                    }
                )
                chart = (
                    alt.Chart(df)
                    .mark_circle(size=34, opacity=0.6)
                    .encode(
                        x=alt.X("x:Q", title=lbl1, scale=alt.Scale(zero=False)),
                        y=alt.Y("y:Q", title=lbl2, scale=alt.Scale(zero=False)),
                        color=alt.Color("chain:N", title="Chain"),
                        tooltip=[
                            alt.Tooltip("chain:N", title="Chain"),
                            alt.Tooltip("x:Q", format=".3f", title=lbl1),
                            alt.Tooltip("y:Q", format=".3f", title=lbl2),
                        ],
                    )
                    .properties(width=420, height=300)
                )
                sub_rep = jasp.Report()
                sub_rep.plot(f"diagnostics/plot_{idx}", f"{lbl1} by {lbl2}", chart, width=420, height=300)
                nodes.append(sub_rep.to_document().nodes[0])
        if nodes:
            report.section("diagnostics", "Sampling diagnostics", nodes)
        return

    nodes = []
    for i in range(n_par1):
        jasp.check_cancelled()
        lbl = format_stanova_param_title(pnames1[i], prep.fixed_vars_safe, prep.safe_to_display)
        mat = arr1[:, :, i]  # (n_chains, n_draws)

        if dtype == "traceplot":
            chart = jg.trace_plot(
                [mat[c, :].tolist() for c in range(n_chains)],
                parameter_label=lbl,
                x_label="Iteration",
                width=440,
                height=280,
            )
        elif dtype == "histogram":
            chart = jg.histogram(
                mat.ravel(),
                x_label=lbl,
                width=420,
                height=280,
            )
        elif dtype == "density":
            rows_d: list[dict[str, Any]] = []
            lo_all = float(np.min(mat))
            hi_all = float(np.max(mat))
            pad = max((hi_all - lo_all) * 0.15, 1e-4)
            grid = np.linspace(lo_all - pad, hi_all + pad, 128)
            for c_idx in range(n_chains):
                cv = mat[c_idx, :]
                if len(cv) >= 2 and float(np.std(cv, ddof=1)) > 0.0:
                    dens = _gaussian_kde(cv, grid)
                    cname = f"Chain {c_idx + 1}"
                    for xv, dv in zip(grid.tolist(), dens.tolist()):
                        rows_d.append({"x": xv, "density": dv, "chain": cname})
            if not rows_d:
                continue
            ddf = pl.DataFrame(rows_d)
            col_e = alt.Color("chain:N", title="Chain", legend=alt.Legend(title="Chain"))
            l_area = (
                alt.Chart(ddf)
                .mark_area(opacity=0.25, clip=True)
                .encode(
                    x=alt.X("x:Q", title=lbl, scale=alt.Scale(zero=False)),
                    y=alt.Y("density:Q", title="Density", stack=None),
                    color=col_e,
                )
            )
            l_line = (
                alt.Chart(ddf)
                .mark_line(strokeWidth=1.8, clip=True)
                .encode(
                    x=alt.X("x:Q", title=lbl, scale=alt.Scale(zero=False)),
                    y=alt.Y("density:Q", title="Density"),
                    color=col_e,
                    tooltip=[
                        alt.Tooltip("chain:N", title="Chain"),
                        alt.Tooltip("x:Q", format=".3f", title=lbl),
                        alt.Tooltip("density:Q", format=".4f", title="Density"),
                    ],
                )
            )
            chart = (
                alt.layer(l_area, l_line)
                .resolve_scale(color="shared")
                .resolve_legend(color="shared")
                .properties(width=420, height=280)
            )
        else:
            # autocorrelation (mean ACF across chains up to lag 30)
            max_lag = min(30, max(1, n_draws - 1))
            acf_vals = np.zeros(max_lag + 1, dtype=np.float64)
            for c_idx in range(n_chains):
                cv = mat[c_idx, :]
                cv_c = cv - np.mean(cv)
                var0 = float(np.dot(cv_c, cv_c))
                if var0 <= 0.0:
                    continue
                ac_c = [1.0]
                for lag in range(1, max_lag + 1):
                    ac_c.append(float(np.dot(cv_c[:-lag], cv_c[lag:])) / var0)
                acf_vals += np.array(ac_c, dtype=np.float64) / n_chains
            adf = pl.DataFrame({"lag": list(range(max_lag + 1)), "ac": acf_vals.tolist()})
            chart = (
                alt.Chart(adf)
                .mark_bar()
                .encode(
                    x=alt.X("lag:O", title="Lag"),
                    y=alt.Y("ac:Q", title="Avg. autocorrelation"),
                    tooltip=[
                        alt.Tooltip("lag:O", title="Lag"),
                        alt.Tooltip("ac:Q", format=".3f", title="Avg. autocorrelation"),
                    ],
                )
                .properties(width=420, height=280)
            )

        sub_rep = jasp.Report()
        sub_rep.plot(f"diagnostics/plot_{i + 1}", lbl, chart, width=440, height=300)
        nodes.append(sub_rep.to_document().nodes[0])

    if nodes:
        report.section("diagnostics", "Sampling diagnostics", nodes)
