"""Bayesian Linear Mixed Models (`MixedModelsBLMM`) and BGLMM (`MixedModelsBGLMM`) powered by `jaspbayes_rs`."""

from __future__ import annotations

import contextvars
import inspect
import itertools
import math
import threading
from typing import Any, Mapping, Sequence

import numpy as np
import polars as pl

import jasp

from ._common import (
    CompiledFixedDesign,
    PreparedMixedData,
    build_fixed_design_matrix,
    build_reference_grid,
    build_trend_grid,
    contr_bayes,
    design_row_for_cell,
    emit_emm_tables,
    emit_random_effects_tables,
    emit_trends_tables,
    emit_variance_tables,
    format_coef_term,
    format_effect_term,
    format_stanova_level,
    inverse_link,
    make_footnotes,
    msg_glmm_type,
    msg_interpretability_bayesian,
    msg_missing_rows,
    msg_re_grouping,
    norm_ci,
    parse_custom_contrasts,
    prepare_mixed_data,
    trend_row_for_cell,
)
from ._options import MixedModelsBGLMMOptions, MixedModelsBLMMOptions
from .plots import emit_diagnostic_plots, emit_effects_plots


BAYESIAN_LMM_MAX_ROWS = 150_000
BAYESIAN_GLMM_MAX_ROWS = 25_000


def _import_jaspbayes() -> Any:
    try:
        import jaspbayes_rs as jb  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "jaspbayes_rs is required for Bayesian Mixed Models."
        ) from exc
    return jb


def _call_with_optional_progress(fn: Any, kwargs: dict[str, Any], progress_cb: Any) -> Any:
    """Invoke a `jaspbayes_rs` fitter with `progress_callback` when supported by the installed wheel."""
    try:
        sig = inspect.signature(fn)
        if "progress_callback" in sig.parameters:
            return fn(**kwargs, progress_callback=progress_cb)
        return fn(**kwargs)
    except (TypeError, ValueError):
        pass
    try:
        return fn(**kwargs, progress_callback=progress_cb)
    except TypeError as exc:
        if "progress_callback" in str(exc):
            return fn(**kwargs)
        raise


def _type7_quantiles(sorted_vals: np.ndarray, probs: Sequence[float]) -> list[float]:
    return [float(np.quantile(sorted_vals, p)) for p in probs]


def _hpd_interval_sorted(sorted_vals: np.ndarray, prob: float) -> tuple[float, float]:
    n = len(sorted_vals)
    if n == 0:
        return float("nan"), float("nan")
    if n == 1:
        return float(sorted_vals[0]), float(sorted_vals[0])
    gap = max(1, min(n - 1, int(round(min(max(prob, 0.0), 1.0) * n))))
    widths = sorted_vals[gap:] - sorted_vals[: n - gap]
    idx = int(np.argmin(widths))
    return float(sorted_vals[idx]), float(sorted_vals[idx + gap])


def _summarize_flat_hpd(draws: np.ndarray, ci_level: float) -> dict[str, float]:
    n = len(draws)
    mean = float(np.mean(draws)) if n > 0 else float("nan")
    sd = float(np.std(draws, ddof=1)) if n > 1 else 0.0
    s = np.sort(draws)
    median = float(np.quantile(s, 0.5)) if n > 0 else float("nan")
    hpd_lo, hpd_hi = _hpd_interval_sorted(s, ci_level)
    return {
        "median": median,
        "mean": mean,
        "sd": sd,
        "lower": hpd_lo,
        "upper": hpd_hi,
    }


def _build_stanova_weights_and_labels(
    design: CompiledFixedDesign,
    diff_intercept: bool,
) -> list[dict[str, Any]]:
    """Build exact `stanova` projection matrices `(term, kind, level_labels, param_names, W)`."""
    empty_f: dict[str, int] = {}
    empty_c: dict[str, float] = {}
    grand_row = design_row_for_cell(design, empty_f, empty_c)
    p = len(grand_row)
    tables: list[dict[str, Any]] = []

    if design.include_intercept:
        tables.append(
            {
                "term": "(Intercept)",
                "kind": "intercept",
                "levels": ["(Intercept)"],
                "param_names": ["(Intercept)"],
                "is_factor_row": [False],
                "W": grand_row[None, :],
            }
        )

    for t_idx, comps in enumerate(design.term_comps):
        t_lbl = ":".join(comps)
        factor_vars = [(c, design.factor_levels[c]) for c in comps if c in design.factor_levels]
        cont_vars = [c for c in comps if c in design.cont_means]

        if not cont_vars:
            lvls_list = [lvls for _, lvls in factor_vars]
            level_labels: list[str] = []
            param_names: list[str] = []
            weights_rows: list[np.ndarray] = []
            # Match R `expand.grid` / `stanova` order: first factor varies fastest.
            for rev_combo in itertools.product(*[list(enumerate(lv)) for lv in lvls_list[::-1]]):
                combo = rev_combo[::-1]
                fmap = {var: idx for (var, _), (idx, _) in zip(factor_vars, combo)}
                lbl_parts = [lvl for _, (_, lvl) in zip(factor_vars, combo)]
                p_parts = [f"{var} {lvl}" for (var, _), (_, lvl) in zip(factor_vars, combo)]
                cell_row = design_row_for_cell(design, fmap, empty_c)
                w = (cell_row - grand_row) if diff_intercept else cell_row
                level_labels.append(":".join(lbl_parts))
                param_names.append(", ".join(p_parts))
                weights_rows.append(w)
            tables.append(
                {
                    "term": t_lbl,
                    "kind": "deviation" if diff_intercept else "marginal_means",
                    "levels": level_labels,
                    "param_names": param_names,
                    "is_factor_row": [True] * len(level_labels),
                    "W": np.vstack(weights_rows),
                }
            )
        elif len(cont_vars) == 1 and not factor_vars:
            cv = cont_vars[0]
            w = trend_row_for_cell(design, cv, empty_f, empty_c)
            tables.append(
                {
                    "term": t_lbl,
                    "kind": "trend",
                    "levels": [cv],
                    "param_names": [cv],
                    "is_factor_row": [False],
                    "W": w[None, :],
                }
            )
        elif len(cont_vars) == 1:
            cv = cont_vars[0]
            lvls_list = [lvls for _, lvls in factor_vars]
            level_labels = []
            param_names = []
            weights_rows = []
            # stanova evaluates factor*continuous conditional slopes directly regardless of diff_intercept,
            # ordered with first factor varying fastest (expand.grid).
            for rev_combo in itertools.product(*[list(enumerate(lv)) for lv in lvls_list[::-1]]):
                combo = rev_combo[::-1]
                fmap = {var: idx for (var, _), (idx, _) in zip(factor_vars, combo)}
                lbl_parts = [lvl for _, (_, lvl) in zip(factor_vars, combo)]
                p_parts = [f"{var} {lvl}" for (var, _), (_, lvl) in zip(factor_vars, combo)]
                cell_slope = trend_row_for_cell(design, cv, fmap, empty_c)
                level_labels.append(":".join(lbl_parts))
                param_names.append(", ".join(p_parts))
                weights_rows.append(cell_slope)
            tables.append(
                {
                    "term": t_lbl,
                    "kind": "trend",
                    "levels": level_labels,
                    "param_names": param_names,
                    "is_factor_row": [True] * len(level_labels),
                    "W": np.vstack(weights_rows),
                }
            )
        else:
            # Continuous x continuous (or multi-cont + factor) -> 3-level M-SD/M/M+SD simple slopes
            focal = cont_vars[0]
            cond_vars = [v for v, _ in factor_vars] + cont_vars[1:]
            grid_cells, _, _ = build_reference_grid(design, cond_vars, 1.0)
            cont_cond_set = set(cont_vars[1:])
            level_labels = []
            param_names = []
            weights_rows = []
            for cell in grid_cells:
                fmap = {v: design.factor_levels[v].index(cell[v]) for v, _ in factor_vars}
                cmap = {cv: float(cell[cv]) for cv in cont_vars[1:]}
                w = trend_row_for_cell(design, focal, fmap, cmap)
                lbl_parts = [
                    f"{cv}={float(cell[cv]):.4f}" if cv in cont_cond_set else str(cell[cv])
                    for cv in cond_vars
                ]
                p_parts = [
                    f"{cv}={float(cell[cv]):.4f}" if cv in cont_cond_set else f"{cv} {cell[cv]}"
                    for cv in cond_vars
                ]
                level_labels.append(":".join(lbl_parts))
                param_names.append(", ".join(p_parts))
                weights_rows.append(w)
            tables.append(
                {
                    "term": t_lbl,
                    "kind": "trend",
                    "levels": level_labels,
                    "param_names": param_names,
                    "is_factor_row": [True] * len(level_labels),
                    "W": np.vstack(weights_rows),
                }
            )

    return tables


def _fit_bayes_impl(
    y: np.ndarray,
    trials: np.ndarray,
    factor_levels_safe: dict[str, list[str]],
    factor_codes_safe: dict[str, np.ndarray],
    cont_vals_safe: dict[str, np.ndarray],
    is_num_safe: dict[str, bool],
    fixed_vars_safe: list[str],
    random_vars_safe: list[str],
    fixed_terms_safe: list[list[str]],
    random_specs_safe: list[dict[str, Any]],
    *,
    kind: str,
    family: str | None,
    link: str | None,
    mcmc_chains: int,
    mcmc_samples: int,
    mcmc_burnin: int,
    mcmc_adapt_delta: float,
    mcmc_max_treedepth: int,
    seed: int | None,
) -> dict[str, Any]:
    """Heavy NUTS MCMC implementation via `jaspbayes_rs`. Returns ONLY pickle-safe Python primitives/arrays."""
    jasp.check_cancelled()
    jb = _import_jaspbayes()

    fixed_factors: dict[str, list[str]] = {}
    for sv in sorted(fixed_vars_safe):
        if not is_num_safe.get(sv, False):
            lvls = factor_levels_safe[sv]
            codes = factor_codes_safe[sv]
            fixed_factors[sv] = [lvls[int(k)] for k in codes]

    random_factors: dict[str, list[str]] = {}
    for sv in sorted(random_vars_safe):
        if sv in fixed_factors:
            continue
        lvls = factor_levels_safe[sv]
        codes = factor_codes_safe[sv]
        random_factors[sv] = [lvls[int(k)] for k in codes]

    covariates: dict[str, list[float]] = {}
    for sv in sorted(fixed_vars_safe):
        if is_num_safe.get(sv, False):
            covariates[sv] = cont_vals_safe[sv].tolist()

    re_payload = [
        {
            "group_var": spec["group_var"],
            "include_intercept": bool(spec["include_intercept"]),
            "slope_terms": [list(t) for t in spec["slope_terms"]],
            "correlated": bool(spec["correlated"]),
        }
        for spec in random_specs_safe
    ]

    if seed is not None:
        eff_seed = int(seed) & 0xFFFFFFFF
    else:
        eff_seed = int(np.random.SeedSequence().entropy) & 0xFFFFFFFF

    y_list = y.tolist()
    ft_payload = [list(t) for t in fixed_terms_safe]

    py_ctx = contextvars.copy_context()
    cb_lock = threading.Lock()

    with jasp.progress("Sampling NUTS chains…", total=100.0, min_interval_s=0.15) as pbar:
        def _on_rust_progress(done: int, total: int, phase: str) -> bool:
            def _update() -> bool:
                jasp.check_cancelled()
                frac = min(1.0, max(0.0, float(done) / float(max(total, 1))))
                if "WAIC" in phase or "LOO" in phase:
                    pct = 85.0 + 15.0 * frac
                else:
                    pct = 85.0 * frac
                msg = f"{phase} ({done:,}/{total:,})" if done > 0 else phase
                pbar.set(pct, message=msg)
                return True

            with cb_lock:
                return py_ctx.run(_update)

        if kind == "BLMM":
            fit = _call_with_optional_progress(
                jb.fit_blmm,
                dict(
                    y=y_list,
                    random_effects=re_payload,
                    fixed_factors=fixed_factors or None,
                    random_factors=random_factors or None,
                    covariates=covariates or None,
                    fixed_terms=ft_payload,
                    include_intercept=True,
                    prune_inestimable_slopes=True,
                    chains=int(mcmc_chains),
                    iter=int(mcmc_samples),
                    warmup=int(mcmc_burnin),
                    adapt_delta=float(mcmc_adapt_delta),
                    max_treedepth=int(mcmc_max_treedepth),
                    ci_level=0.95,
                    use_low_rank_mass_matrix=True,
                    seed=eff_seed,
                    factor_levels=factor_levels_safe or None,
                ),
                _on_rust_progress,
            )
            eff_link = "identity"
        else:
            assert family is not None and link is not None
            trials_col = None
            if family == "binomial":
                covariates["__trials_w"] = trials.tolist()
                trials_col = "__trials_w"
            fit = _call_with_optional_progress(
                jb.fit_bglmm,
                dict(
                    y=y_list,
                    random_effects=re_payload,
                    family=family,
                    link=link,
                    trials_col=trials_col,
                    fixed_factors=fixed_factors or None,
                    random_factors=random_factors or None,
                    covariates=covariates or None,
                    fixed_terms=ft_payload,
                    include_intercept=True,
                    prune_inestimable_slopes=True,
                    chains=int(mcmc_chains),
                    iter=int(mcmc_samples),
                    warmup=int(mcmc_burnin),
                    adapt_delta=float(mcmc_adapt_delta),
                    max_treedepth=int(mcmc_max_treedepth),
                    ci_level=0.95,
                    use_low_rank_mass_matrix=True,
                    seed=eff_seed,
                    factor_levels=factor_levels_safe or None,
                ),
                _on_rust_progress,
            )
            eff_link = link

    # Build matching `CompiledFixedDesign` for contr.bayes reference grids & CI recomputation
    prep_stub = PreparedMixedData(
        ready=True,
        y=y,
        trials=trials,
        n_obs=len(y),
        is_num_safe=is_num_safe,
        factor_levels_safe=factor_levels_safe,
        factor_codes_safe=factor_codes_safe,
        cont_vals_safe=cont_vals_safe,
        fixed_vars_safe=fixed_vars_safe,
        random_vars_safe=random_vars_safe,
        fixed_terms_safe=fixed_terms_safe,
        include_intercept=True,
        random_specs_safe=random_specs_safe,
    )
    design = build_fixed_design_matrix(prep_stub, "bayes")
    fixed_draws = np.asarray(fit.fixed_draws, dtype=np.float64)  # (n_chains, n_draws, n_fe)
    fe_draws_stanova = _rotate_draws_to_stanova(fixed_draws, design)
    summary = fit.to_dict()
    for re_blk in summary.get("ranef") or []:
        gv = re_blk.get("group_var")
        target_lvls = factor_levels_safe.get(gv) if gv else None
        cur_lvls = list(re_blk.get("group_levels") or [])
        if target_lvls and cur_lvls != list(target_lvls) and set(target_lvls) == set(cur_lvls):
            pos = {lv: idx for idx, lv in enumerate(cur_lvls)}
            est_rows = list(re_blk.get("estimates") or [])
            re_blk["group_levels"] = [lv for lv in target_lvls]
            re_blk["estimates"] = [est_rows[pos[lv]] for lv in target_lvls]
    summary["fixed_effects"] = _summarize_fe_chains_stanova(
        fe_draws_stanova, list(fit.fixed_names), summary["fixed_effects"], ci_level=0.95
    )

    return {
        "summary": summary,
        "fixed_names": list(fit.fixed_names),
        "fixed_draws": fixed_draws,
        "fixed_draws_stanova": fe_draws_stanova,
        "design": design,
        "link": eff_link,
    }


@jasp.step(cache="always")
def _fit_bayes_step(
    y: np.ndarray,
    trials: np.ndarray,
    factor_levels_safe: dict[str, list[str]],
    factor_codes_safe: dict[str, np.ndarray],
    cont_vals_safe: dict[str, np.ndarray],
    is_num_safe: dict[str, bool],
    fixed_vars_safe: list[str],
    random_vars_safe: list[str],
    fixed_terms_safe: list[list[str]],
    random_specs_safe: list[dict[str, Any]],
    *,
    kind: str,
    family: str | None,
    link: str | None,
    mcmc_chains: int,
    mcmc_samples: int,
    mcmc_burnin: int,
    mcmc_adapt_delta: float,
    mcmc_max_treedepth: int,
    seed: int,
) -> dict[str, Any]:
    """Seeded NUTS MCMC cached step (`cache="always"`)."""
    return _fit_bayes_impl(
        y=y,
        trials=trials,
        factor_levels_safe=factor_levels_safe,
        factor_codes_safe=factor_codes_safe,
        cont_vals_safe=cont_vals_safe,
        is_num_safe=is_num_safe,
        fixed_vars_safe=fixed_vars_safe,
        random_vars_safe=random_vars_safe,
        fixed_terms_safe=fixed_terms_safe,
        random_specs_safe=random_specs_safe,
        kind=kind,
        family=family,
        link=link,
        mcmc_chains=mcmc_chains,
        mcmc_samples=mcmc_samples,
        mcmc_burnin=mcmc_burnin,
        mcmc_adapt_delta=mcmc_adapt_delta,
        mcmc_max_treedepth=mcmc_max_treedepth,
        seed=seed,
    )


def _contr_stanova_r(k: int) -> np.ndarray:
    """Exact R `stanova::contr.bayes(k)` orthonormal basis: descending eigenvectors of I - 1/k."""
    if k <= 1:
        return np.zeros((k, 0), dtype=np.float64)
    from scipy.linalg import eigh

    _, vecs = eigh(np.eye(k, dtype=np.float64) - 1.0 / float(k), driver="evr")
    return np.ascontiguousarray(vecs[:, ::-1][:, : k - 1], dtype=np.float64)


def _rotate_draws_to_stanova(
    fixed_draws: np.ndarray, design: CompiledFixedDesign
) -> np.ndarray:
    """Orthogonally map `jaspbayes_rs` Helmert fixed draws to R `stanova::contr.bayes` basis."""
    p = fixed_draws.shape[-1]
    R = np.eye(p, dtype=np.float64)
    for t_idx, comps in enumerate(design.term_comps):
        sl = design.term_col_slices[t_idx]
        r_t = np.ones((1, 1), dtype=np.float64)
        for c in comps:
            if c in design.factor_levels:
                k = len(design.factor_levels[c])
                r_c = contr_bayes(k).T @ _contr_stanova_r(k)
            else:
                r_c = np.ones((1, 1), dtype=np.float64)
            r_t = np.kron(r_t, r_c)
        if r_t.shape == (sl.stop - sl.start, sl.stop - sl.start):
            R[sl, sl] = r_t
    return np.ascontiguousarray(fixed_draws @ R, dtype=np.float64)


def _vehtari_rhat_bulk_ess(chains: np.ndarray) -> tuple[float, float]:
    """Rank-normalized split-Rhat and bulk ESS matching Vehtari et al. (2021)."""
    from scipy.stats import norm, rankdata

    m, n = chains.shape
    half = n // 2
    if m < 1 or half < 2:
        return float("nan"), float("nan")
    split = np.concatenate([chains[:, :half], chains[:, half : 2 * half]], axis=0)
    ms, ns = split.shape
    total = float(ms * ns)
    ranks = rankdata(split.ravel(), method="average").reshape(ms, ns)
    z = norm.ppf((ranks - 0.375) / (total + 0.25))

    def _split_rhat(arr: np.ndarray) -> float:
        c_means = np.mean(arr, axis=1)
        B = float(ns) * float(np.var(c_means, ddof=1)) if ms > 1 else 0.0
        W = float(np.mean(np.var(arr, axis=1, ddof=1)))
        if W <= 0.0:
            return 1.0 if B <= 0.0 else float("nan")
        var_hat = ((ns - 1.0) / ns) * W + (1.0 / ns) * B
        return float(math.sqrt(max(var_hat / W, 0.0)))

    rhat_b = _split_rhat(z)
    rhat_f = _split_rhat(np.abs(z - float(np.median(z))))
    rhat = max(rhat_b, rhat_f) if (math.isfinite(rhat_b) and math.isfinite(rhat_f)) else float("nan")

    # Bulk ESS via FFT autocorrelation on z + Geyer initial positive sequence
    W_z = float(np.mean(np.var(z, axis=1, ddof=1)))
    if W_z <= 0.0:
        return rhat, float(total)
    B_z = float(ns) * float(np.var(np.mean(z, axis=1), ddof=1)) if ms > 1 else 0.0
    var_plus = ((ns - 1.0) / ns) * W_z + (1.0 / ns) * B_z
    n_fft = 1 << int(math.ceil(math.log2(max(2 * ns, 2))))
    acf_sum = np.zeros(ns, dtype=np.float64)
    for row in z:
        xc = row - float(np.mean(row))
        f = np.fft.rfft(xc, n=n_fft)
        ac = np.fft.irfft(f * np.conjugate(f), n=n_fft)[:ns] / float(ns)
        acf_sum += ac
    acf_mean = acf_sum / float(ms)
    rho = np.ones(ns, dtype=np.float64)
    if var_plus > 0.0:
        rho[1:] = 1.0 - (W_z - acf_mean[1:]) / var_plus

    # Geyer's initial positive + monotone sequence starting at t=0: P_t = rho[2t] + rho[2t+1]
    p_hat: list[float] = []
    t = 0
    while 2 * t + 1 < ns:
        p_t = float(rho[2 * t] + rho[2 * t + 1])
        if p_t <= 0.0:
            break
        if p_hat and p_t > p_hat[-1]:
            p_t = p_hat[-1]
        p_hat.append(p_t)
        t += 1
    if not p_hat:
        ess_bulk = float(total)
    else:
        min_tau = 1.0 / math.log10(max(total, 10.0))
        tau = max(-1.0 + 2.0 * sum(p_hat), min_tau)
        ess_bulk = min(total / tau, total * math.log10(max(total, 10.0)))
    return float(rhat), float(ess_bulk)


def _summarize_fe_chains_stanova(
    fe_draws: np.ndarray,
    names: list[str],
    orig_fe: list[dict[str, Any]],
    *,
    ci_level: float,
) -> list[dict[str, Any]]:
    alpha = 1.0 - norm_ci(ci_level)
    q_lo, q_hi = 0.5 * alpha, 1.0 - 0.5 * alpha
    out: list[dict[str, Any]] = []
    for j, orig in enumerate(orig_fe):
        nr = dict(orig)
        chains_j = fe_draws[:, :, j]
        flat = chains_j.ravel()
        nr["mean"] = float(np.mean(flat))
        nr["sd"] = float(np.std(flat, ddof=1)) if len(flat) > 1 else 0.0
        nr["ci_lower"] = float(np.quantile(flat, q_lo))
        nr["ci_upper"] = float(np.quantile(flat, q_hi))
        if j > 0:
            rhat, ess_bulk = _vehtari_rhat_bulk_ess(chains_j)
            if math.isfinite(rhat):
                nr["rhat"] = rhat
            if math.isfinite(ess_bulk):
                nr["ess_bulk"] = ess_bulk
        out.append(nr)
    return out


def _recompute_stanova_tables(
    bundle: Mapping[str, Any],
    *,
    ci_level: float,
    estimate_type: str,
) -> list[dict[str, Any]]:
    ci_lvl = norm_ci(ci_level)
    diff_int = estimate_type == "deviation"
    summary = bundle["summary"]
    base_tables = (
        summary["stanova_deviations"] if diff_int else summary["stanova_marginal_means"]
    )
    if abs(ci_lvl - 0.95) < 1e-9:
        return list(base_tables)

    # Recompute exact quantile CIs on cached draws for arbitrary `ci_level` in ~1ms
    design: CompiledFixedDesign = bundle["design"]
    fixed_draws: np.ndarray = bundle["fixed_draws"]
    flat_draws = fixed_draws.reshape(-1, fixed_draws.shape[-1])
    specs = _build_stanova_weights_and_labels(design, diff_int)
    alpha = 1.0 - ci_lvl
    q_lo, q_hi = 0.5 * alpha, 1.0 - 0.5 * alpha

    updated: list[dict[str, Any]] = []
    for base_tb, sp in zip(base_tables, specs):
        proj = flat_draws @ sp["W"].T  # (total_draws, n_rows)
        new_rows = []
        for j, r in enumerate(base_tb["rows"]):
            nr = dict(r)
            col = proj[:, j]
            nr["ci_lower"] = float(np.quantile(col, q_lo))
            nr["ci_upper"] = float(np.quantile(col, q_hi))
            new_rows.append(nr)
        updated.append(
            {
                "term": base_tb["term"],
                "kind": base_tb["kind"],
                "rows": new_rows,
            }
        )
    return updated


def _recompute_fixed_effects(
    bundle: Mapping[str, Any],
    *,
    ci_level: float,
) -> list[dict[str, Any]]:
    ci_lvl = norm_ci(ci_level)
    base_fe = bundle["summary"]["fixed_effects"]
    if abs(ci_lvl - 0.95) < 1e-9:
        return list(base_fe)

    fixed_draws: np.ndarray = bundle.get("fixed_draws_stanova", bundle["fixed_draws"])
    flat_draws = fixed_draws.reshape(-1, fixed_draws.shape[-1])
    alpha = 1.0 - ci_lvl
    q_lo, q_hi = 0.5 * alpha, 1.0 - 0.5 * alpha
    out: list[dict[str, Any]] = []
    for j, r in enumerate(base_fe):
        nr = dict(r)
        col = flat_draws[:, j]
        nr["ci_lower"] = float(np.quantile(col, q_lo))
        nr["ci_upper"] = float(np.quantile(col, q_hi))
        out.append(nr)
    return out


def _compute_stanova_samples_dict(
    bundle: Mapping[str, Any],
    *,
    estimate_type: str,
) -> dict[str, tuple[list[str], np.ndarray]]:
    design: CompiledFixedDesign = bundle["design"]
    fixed_draws: np.ndarray = bundle["fixed_draws"]
    n_chains, n_draws, _ = fixed_draws.shape
    flat = fixed_draws.reshape(-1, fixed_draws.shape[-1])
    specs = _build_stanova_weights_and_labels(design, estimate_type == "deviation")
    out: dict[str, tuple[list[str], np.ndarray]] = {}
    for sp in specs:
        proj = (flat @ sp["W"].T).reshape(n_chains, n_draws, len(sp["param_names"]))
        out[sp["term"]] = (list(sp["param_names"]), proj)
    return out


def _compute_bayes_emm(
    bundle: Mapping[str, Any],
    *,
    vars_safe: Sequence[str],
    sd_mult: float,
    ci_level: float,
    response_scale: bool,
    contrasts_list: Sequence[tuple[str, Sequence[float]]],
) -> dict[str, Any]:
    design: CompiledFixedDesign = bundle["design"]
    fixed_draws: np.ndarray = bundle["fixed_draws"]
    flat_draws = fixed_draws.reshape(-1, fixed_draws.shape[-1])
    link: str = bundle["link"]
    ci_lvl = norm_ci(ci_level)

    cells, X_grid, avgd_over = build_reference_grid(design, vars_safe, sd_mult)
    eta_draws = flat_draws @ X_grid.T  # (total_draws, n_cells)
    val_draws = (
        np.asarray(inverse_link(link, eta_draws), dtype=np.float64)
        if response_scale
        else eta_draws
    )

    rows_out: list[dict[str, Any]] = []
    for i, cell in enumerate(cells):
        summ = _summarize_flat_hpd(val_draws[:, i], ci_lvl)
        rd = dict(cell)
        rd["estimate"] = summ["median"]
        rd["lower"] = summ["lower"]
        rd["upper"] = summ["upper"]
        rows_out.append(rd)

    contrast_rows: list[dict[str, Any]] = []
    valid_contrs = [(nm, list(w)) for nm, w in contrasts_list if len(w) == len(cells)]
    for cname, w in valid_contrs:
        w_vec = np.asarray(w, dtype=np.float64)
        c_draws = val_draws @ w_vec
        summ = _summarize_flat_hpd(c_draws, ci_lvl)
        contrast_rows.append(
            {
                "contrast": cname,
                "estimate": summ["median"],
                "lower": summ["lower"],
                "upper": summ["upper"],
            }
        )

    return {
        "vars_safe": list(vars_safe),
        "rows": rows_out,
        "avgd_over": avgd_over,
        "contrast_rows": contrast_rows,
        "contrast_est_name": "estimate",
    }


def _compute_bayes_trends(
    bundle: Mapping[str, Any],
    *,
    trend_var_safe: str,
    vars_safe: Sequence[str],
    sd_mult: float,
    ci_level: float,
    contrasts_list: Sequence[tuple[str, Sequence[float]]],
) -> dict[str, Any]:
    design: CompiledFixedDesign = bundle["design"]
    fixed_draws: np.ndarray = bundle["fixed_draws"]
    flat_draws = fixed_draws.reshape(-1, fixed_draws.shape[-1])
    ci_lvl = norm_ci(ci_level)

    cells, X_grid, avgd_over = build_trend_grid(design, trend_var_safe, vars_safe, sd_mult)
    slope_draws = flat_draws @ X_grid.T  # (total_draws, n_cells)

    rows_out: list[dict[str, Any]] = []
    for i, cell in enumerate(cells):
        summ = _summarize_flat_hpd(slope_draws[:, i], ci_lvl)
        rd = dict(cell)
        rd["slope"] = summ["median"]
        rd["lower"] = summ["lower"]
        rd["upper"] = summ["upper"]
        rows_out.append(rd)

    contrast_rows: list[dict[str, Any]] = []
    valid_contrs = [(nm, list(w)) for nm, w in contrasts_list if len(w) == len(cells)]
    for cname, w in valid_contrs:
        w_vec = np.asarray(w, dtype=np.float64)
        c_draws = slope_draws @ w_vec
        summ = _summarize_flat_hpd(c_draws, ci_lvl)
        contrast_rows.append(
            {
                "contrast": cname,
                "estimate": summ["median"],
                "lower": summ["lower"],
                "upper": summ["upper"],
            }
        )

    return {
        "trend_var_safe": trend_var_safe,
        "vars_safe": list(vars_safe),
        "rows": rows_out,
        "avgd_over": avgd_over,
        "contrast_rows": contrast_rows,
    }


def _run_bayesian_mm(
    data: jasp.Dataset,
    opts: MixedModelsBLMMOptions | MixedModelsBGLMMOptions,
    *,
    kind: str,
) -> jasp.Report:
    is_glm = kind == "BGLMM"
    report = jasp.Report()

    prep = prepare_mixed_data(data, opts, kind=kind)
    if not prep.ready:
        report.callout(
            "hint",
            prep.hint,
            title="Bayesian Generalized Linear Mixed Models" if is_glm else "Bayesian Linear Mixed Models",
            level="info",
        )
        return report

    max_rows = BAYESIAN_GLMM_MAX_ROWS if is_glm else BAYESIAN_LMM_MAX_ROWS
    jasp.check_limit(
        "rows",
        len(prep.y),
        max_rows,
        step_id="bayesian_mixed_model",
        title=(
            "Bayesian Generalized Linear Mixed Models (MCMC)"
            if is_glm
            else "Bayesian Linear Mixed Models (MCMC)"
        ),
        overridable=True,
        message=(
            f"Bayesian mixed model MCMC sampling on {len(prep.y):,} rows exceeds the default "
            f"interactive limit of {max_rows:,} rows and may take longer to run. "
            "Click 'Run anyway' to proceed."
        ),
    )

    bayes_kwargs: dict[str, Any] = dict(
        y=prep.y,
        trials=prep.trials,
        factor_levels_safe=prep.factor_levels_safe,
        factor_codes_safe=prep.factor_codes_safe,
        cont_vals_safe=prep.cont_vals_safe,
        is_num_safe=prep.is_num_safe,
        fixed_vars_safe=sorted(prep.fixed_vars_safe),
        random_vars_safe=sorted(prep.random_vars_safe),
        fixed_terms_safe=prep.fixed_terms_safe,
        random_specs_safe=prep.random_specs_safe,
        kind=kind,
        family=opts.family if is_glm else None,
        link=opts.link if is_glm else None,
        mcmc_chains=opts.mcmc_chains,
        mcmc_samples=opts.mcmc_samples,
        mcmc_burnin=opts.mcmc_burnin,
        mcmc_adapt_delta=opts.mcmc_adapt_delta,
        mcmc_max_treedepth=opts.mcmc_max_treedepth,
    )
    if opts.set_seed:
        bundle = _fit_bayes_step(**bayes_kwargs, seed=int(opts.seed) & 0xFFFFFFFF)
    else:
        bundle = _fit_bayes_impl(**bayes_kwargs, seed=None)

    summary = bundle["summary"]
    diag = summary["diagnostics"]
    ci_lvl = norm_ci(opts.ci_level)
    ci_pct = f"{100.0 * ci_lvl:g}"
    ci_ot = f"{ci_pct}% CI"

    # 1. Stanova Model Summary tables
    stanova_tables = _recompute_stanova_tables(
        bundle, ci_level=ci_lvl, estimate_type=opts.estimate_type
    )
    re_disp = [prep.safe_to_display.get(s, s) for s in prep.random_vars_safe]
    base_fns = [msg_re_grouping(re_disp)]

    div_iter = int(diag["divergences"])
    low_bfmi = int(diag["n_low_bfmi_chains"])
    max_td = int(diag["max_treedepth_hits"])
    max_rhat = float(diag["max_rhat"])
    min_ess = min(float(diag["min_ess_bulk"]), float(diag["min_ess_tail"]))
    for row_diag in summary.get("fixed_effects") or []:
        rh = float(row_diag.get("rhat", float("nan")))
        eb = float(row_diag.get("ess_bulk", float("nan")))
        et = float(row_diag.get("ess_tail", float("nan")))
        if math.isfinite(rh):
            max_rhat = rh if not math.isfinite(max_rhat) else max(max_rhat, rh)
        if math.isfinite(eb):
            min_ess = eb if not math.isfinite(min_ess) else min(min_ess, eb)
        if math.isfinite(et):
            min_ess = et if not math.isfinite(min_ess) else min(min_ess, et)
    for tb_diag in stanova_tables:
        for row_diag in tb_diag.get("rows") or []:
            rh = float(row_diag.get("rhat", float("nan")))
            eb = float(row_diag.get("ess_bulk", float("nan")))
            et = float(row_diag.get("ess_tail", float("nan")))
            if math.isfinite(rh):
                max_rhat = rh if not math.isfinite(max_rhat) else max(max_rhat, rh)
            if math.isfinite(eb):
                min_ess = eb if not math.isfinite(min_ess) else min(min_ess, eb)
            if math.isfinite(et):
                min_ess = et if not math.isfinite(min_ess) else min(min_ess, et)

    if div_iter != 0:
        base_fns.append(
            f"Warning: The Hamiltonian Monte Carlo procedure might be invalid -- There were {div_iter} "
            "divergent transition(s) after warmup. Increase 'Adapt delta' to eliminate divergent transitions."
        )
    if low_bfmi != 0:
        base_fns.append(
            f"Warning: Bayesian Fraction of Missing Information (BFMI) was too low in {low_bfmi} chain(s). "
            "Try increasing 'Burnin' and 'Samples'."
        )
    if max_td != 0:
        base_fns.append(
            f"Note: The Hamiltonian Monte Carlo procedure might be inefficient -- {max_td} transition(s) "
            "exceeded maximum treedepth."
        )
    if math.isnan(max_rhat) or max_rhat > 1.01:
        if math.isnan(max_rhat):
            base_fns.append(
                "Warning: Inference possibly unreliable -- R-hat cannot be computed for all parameters."
            )
        else:
            base_fns.append(
                f"Warning: Inference possibly unreliable -- The largest R-hat is {max_rhat:.3f} > 1.01. "
                "Increase 'Samples' or 'Adapt delta'."
            )
    ess_thresh = 100 * int(opts.mcmc_chains)
    if math.isnan(min_ess) or min_ess < ess_thresh:
        if math.isnan(min_ess):
            base_fns.append(
                "Warning: Inference possibly unreliable -- Effective Sample Size (ESS) cannot be computed for all parameters."
            )
        else:
            base_fns.append(
                f"Warning: Low estimation accuracy -- The smallest ESS is {min_ess:.2f} < {ess_thresh}. "
                "Increase 'Samples' or 'Adapt delta'."
            )
    base_fns.extend(prep.formula_notes)
    if prep.n_missing > 0:
        base_fns.append(msg_missing_rows(prep.n_missing))
    if is_glm:
        assert isinstance(opts, MixedModelsBGLMMOptions)
        base_fns.append(msg_glmm_type(opts.family, opts.link))
        if opts.family == "bernoulli" and prep.binomial_success is not None:
            base_fns.append(f"'{prep.binomial_success}' level coded as success.")

    stanova_nodes: list[Any] = []
    for ti, tb in enumerate(stanova_tables, start=1):
        term_raw = str(tb["term"])
        is_int = term_raw == "(Intercept)"
        var_disp = format_effect_term(term_raw, prep.safe_to_display)
        tb_rows = tb["rows"]
        if is_int:
            title_str = "Intercept"
        elif opts.estimate_type == "deviation":
            title_str = f"{var_disp} (differences from intercept)"
        elif len(tb_rows) == 1:
            title_str = f"{var_disp} (trend)"
        else:
            title_str = f"{var_disp} (marginal means)"

        has_lvl = (not is_int) and (len(tb_rows) > 1)
        cols: list[jasp.TableColumn] = []
        if has_lvl:
            cols.append(jasp.TableColumn(key="level", label="Level", type="string"))
        cols.extend(
            [
                jasp.TableColumn(key="estimate", label="Estimate", type="number"),
                jasp.TableColumn(key="se", label="SE", type="number"),
                jasp.TableColumn(key="lowerCI", label="Lower", type="number", overtitle=ci_ot),
                jasp.TableColumn(key="upperCI", label="Upper", type="number", overtitle=ci_ot),
                jasp.TableColumn(key="rhat", label="R-hat", type="number"),
                jasp.TableColumn(key="ess_bulk", label="ESS (bulk)", type="number"),
                jasp.TableColumn(key="ess_tail", label="ESS (tail)", type="number"),
            ]
        )

        rows_out: list[dict[str, Any]] = []
        for r in tb_rows:
            rd: dict[str, Any] = {
                "estimate": float(r["mean"]),
                "se": float(r["mad_sd"]),
                "lowerCI": float(r["ci_lower"]),
                "upperCI": float(r["ci_upper"]),
                "rhat": float(r["rhat"]),
                "ess_bulk": float(r["ess_bulk"]),
                "ess_tail": float(r["ess_tail"]),
            }
            if has_lvl:
                lvl_raw = str(r["level"])
                rd["level"] = format_stanova_level(
                    lvl_raw, prep.fixed_vars_safe, prep.safe_to_display
                )
            rows_out.append(rd)

        fns_obj = [jasp.Footnote(id=f"st{ti}_{k}", text=txt) for k, txt in enumerate(base_fns, start=1)]
        stanova_nodes.append(
            jasp.TableNode(
                id=f"stanova/term_{ti}",
                title=title_str,
                columns=cols,
                rows=rows_out,
                footnotes=fns_obj,
            )
        )
    report.section("stanova", "Model Summary", stanova_nodes)

    # 2. Fit Statistics (WAIC & LOO) + Sample Sizes
    if opts.model_summary:
        fs = summary["fit_stats"]
        fit_fns: list[str] = []
        n_bad_waic = int(fs["n_bad_waic"])
        n_bad_loo = int(fs["n_bad_loo"])
        if n_bad_waic > 0:
            fit_fns.append(
                f"Warning: WAIC estimate unreliable -- There were {n_bad_waic} p_waic estimate(s) "
                "larger than 0.4. We recommend using LOO instead."
            )
        if n_bad_loo > 0:
            fit_fns.append(
                f"Warning: LOO estimate unreliable -- There were {n_bad_loo} observation(s) with Pareto k > 0.7."
            )
        t_fit = jasp.TableNode(
            id="fit_summary/fit_statistics",
            title="Fit Statistics",
            columns=[
                jasp.TableColumn(key="waic", label="WAIC", type="number"),
                jasp.TableColumn(key="waicSE", label="SE (WAIC)", type="number"),
                jasp.TableColumn(key="loo", label="LOO", type="number"),
                jasp.TableColumn(key="looSE", label="SE (LOO)", type="number"),
            ],
            rows=[
                {
                    "waic": float(fs["waic"]),
                    "waicSE": float(fs["waic_se"]),
                    "loo": float(fs["looic"]),
                    "looSE": float(fs["looic_se"]),
                }
            ],
            footnotes=[jasp.Footnote(id=f"fitb_{k}", text=t) for k, t in enumerate(fit_fns, start=1)],
        )

        sz_cols = [jasp.TableColumn(key="observations", label="Observations", type="int")]
        sz_row: dict[str, Any] = {"observations": int(summary["n_obs"])}
        for gi, vc in enumerate(summary["var_corr"], start=1):
            gn = vc["group_var"]
            g_disp = prep.safe_to_display.get(gn, gn)
            ckey = f"grp_{gi}"
            sz_cols.append(
                jasp.TableColumn(
                    key=ckey,
                    label=g_disp,
                    type="int",
                    overtitle="Levels of RE grouping factors",
                )
            )
            sz_row[ckey] = int(vc["n_groups"])
        t_sizes = jasp.TableNode(
            id="fit_summary/sample_sizes",
            title="Sample sizes",
            columns=sz_cols,
            rows=[sz_row],
        )
        report.section("fit_summary", "Model summary", [t_fit, t_sizes])

    # 3. Fixed Effects Estimates
    if opts.fixed_effect_estimate:
        fe_rows_raw = _recompute_fixed_effects(bundle, ci_level=ci_lvl)
        fecols = [
            {"key": "term", "label": "Term", "type": "string"},
            {"key": "estimate", "label": "Estimate", "type": "number"},
            {"key": "se", "label": "SE", "type": "number"},
            {"key": "lowerCI", "label": "Lower", "type": "number", "overtitle": ci_ot},
            {"key": "upperCI", "label": "Upper", "type": "number", "overtitle": ci_ot},
            {"key": "rhat", "label": "R-hat", "type": "number"},
            {"key": "neff", "label": "ESS", "type": "number"},
        ]
        ferows = [
            {
                "term": format_coef_term(r["name"], prep.fixed_vars_safe, prep.safe_to_display),
                "estimate": float(r["mean"]),
                "se": float(r["sd"]),
                "lowerCI": float(r["ci_lower"]),
                "upperCI": float(r["ci_upper"]),
                "rhat": float(r["rhat"]),
                "neff": float(r["ess_bulk"]),
            }
            for r in fe_rows_raw
        ]
        report.table(
            "fixed_effects",
            "Fixed Effects Estimates",
            columns=fecols,
            rows=ferows,
            footnotes=make_footnotes([msg_interpretability_bayesian()], "feb"),
        )

    # 4 & 5. Variance / Correlation Estimates & Random Effects Estimates
    if opts.variance_correlation_estimate:
        aux = summary.get("aux_summary")
        if is_glm:
            res_sigma = float(aux["mean"]) if (opts.family == "gaussian" and aux is not None) else 1.0
        else:
            res_sigma = float(aux["mean"]) if aux is not None else float("nan")
        emit_variance_tables(
            report,
            summary["var_corr"],
            res_sigma,
            prep.fixed_vars_safe,
            prep.safe_to_display,
            msg_interpretability_bayesian(),
            include_residual=math.isfinite(res_sigma),
        )

    if opts.random_effect_estimate:
        emit_random_effects_tables(
            report,
            summary["ranef"],
            prep.fixed_vars_safe,
            prep.safe_to_display,
        )

    # 6. MCMC Sampling Diagnostics
    if opts.mcmc_diagnostics_horizontal:
        s_dict = _compute_stanova_samples_dict(bundle, estimate_type=opts.estimate_type)
        emit_diagnostic_plots(report, s_dict, prep, opts)

    # 7. Effects Plots
    x_orig = list(opts.plot_horizontal_axis or [])
    if x_orig:
        t_orig = list(opts.plot_separate_lines or [])
        p_orig = list(opts.plot_separate_plots or [])
        plot_vars_safe = list(
            dict.fromkeys(
                prep.orig_to_safe[v]
                for v in [*x_orig, *t_orig, *p_orig]
                if v in prep.orig_to_safe
            )
        )
        model_emm_df: pl.DataFrame | None = None
        has_cont_plot = any(prep.is_num_safe.get(v, False) for v in plot_vars_safe)
        if opts.plot_ci_type in ("model", "none") and plot_vars_safe and not has_cont_plot:
            try:
                emm_p = _compute_bayes_emm(
                    bundle,
                    vars_safe=plot_vars_safe,
                    sd_mult=1.0,
                    ci_level=opts.plot_ci_level,
                    response_scale=is_glm,
                    contrasts_list=[],
                )
                if emm_p["rows"]:
                    model_emm_df = pl.DataFrame(emm_p["rows"])
            except Exception:
                model_emm_df = None
        emit_effects_plots(report, prep, opts, model_emm_df=model_emm_df)

    # 8. Estimated Marginal Means & Custom Contrasts
    mm_safe = [prep.orig_to_safe[v] for v in (opts.marginal_means_terms or []) if v in prep.orig_to_safe]
    if mm_safe:
        contrs = parse_custom_contrasts(opts.contrasts) if opts.marginal_means_contrast else []
        emm_res = _compute_bayes_emm(
            bundle,
            vars_safe=mm_safe,
            sd_mult=opts.marginal_means_sd,
            ci_level=opts.marginal_means_ci_level,
            response_scale=opts.marginal_means_response if isinstance(opts, MixedModelsBGLMMOptions) else True,
            contrasts_list=contrs,
        )
        emit_emm_tables(report, emm_res, prep, opts, is_freq=False, is_glm=is_glm)

    # 9. Estimated Trends & Custom Contrasts
    tr_v_orig = opts.trends_trend_variable
    tr_v_safe = prep.orig_to_safe.get(tr_v_orig, "") if tr_v_orig else ""
    tr_m_safe = [prep.orig_to_safe[v] for v in (opts.trends_variables or []) if v in prep.orig_to_safe]
    if tr_v_safe and tr_m_safe:
        t_contrs = parse_custom_contrasts(opts.trends_contrasts) if opts.trends_contrast else []
        tr_res = _compute_bayes_trends(
            bundle,
            trend_var_safe=tr_v_safe,
            vars_safe=tr_m_safe,
            sd_mult=opts.trends_sd,
            ci_level=opts.trends_ci_level,
            contrasts_list=t_contrs,
        )
        emit_trends_tables(report, tr_res, prep, opts, is_freq=False, is_glm=is_glm)

    return report


@jasp.analysis("MixedModelsBLMM", options_model=MixedModelsBLMMOptions)
def mixed_models_blmm(data: jasp.Dataset, opts: MixedModelsBLMMOptions) -> jasp.Report:
    """Bayesian Linear Mixed Models (`MixedModelsBLMM`)."""
    return _run_bayesian_mm(data, opts, kind="BLMM")


@jasp.analysis("MixedModelsBGLMM", options_model=MixedModelsBGLMMOptions)
def mixed_models_bglmm(data: jasp.Dataset, opts: MixedModelsBGLMMOptions) -> jasp.Report:
    """Bayesian Generalized Linear Mixed Models (`MixedModelsBGLMM`)."""
    return _run_bayesian_mm(data, opts, kind="BGLMM")
