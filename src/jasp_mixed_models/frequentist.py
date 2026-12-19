"""Classical Linear Mixed Models (`MixedModelsLMM`) and Generalized Linear Mixed Models (`MixedModelsGLMM`)."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import polars as pl
from scipy import stats

import jasp

from ._common import (
    CompiledFixedDesign,
    CompiledRandomBlock,
    PreparedMixedData,
    adjust_p_values,
    build_fixed_design_matrix,
    build_random_blocks,
    build_reference_grid,
    build_trend_grid,
    dmu_deta,
    emit_emm_tables,
    emit_random_effects_tables,
    emit_trends_tables,
    emit_variance_tables,
    format_coef_term,
    format_effect_term,
    inverse_link,
    make_footnotes,
    msg_glmm_type,
    msg_interpretability,
    msg_missing_rows,
    msg_re_grouping,
    msg_vovk_sellke,
    norm_ci,
    parse_custom_contrasts,
    prepare_mixed_data,
    vovk_sellke_mpr,
)
from ._glmm_engine import (
    GlmmFitResult,
    fit_glmm,
    glmm_anova_from_fit,
    glmm_parametric_bootstrap_from_lrt,
)
from ._lmm_engine import (
    LmmFitResult,
    fit_lmm,
    kenward_roger_1d_dfs,
    lmm_anova_from_fit,
    lmm_parametric_bootstrap_from_lrt,
    satterthwaite_1d_dfs,
)
from ._options import MixedModelsGLMMOptions, MixedModelsLMMOptions
from .plots import emit_effects_plots


def _serialize_prep_model_inputs(prep: PreparedMixedData) -> dict[str, Any]:
    return {
        "y": prep.y,
        "trials": prep.trials,
        "n_obs": prep.n_obs,
        "is_num_safe": prep.is_num_safe,
        "factor_levels_safe": prep.factor_levels_safe,
        "factor_codes_safe": prep.factor_codes_safe,
        "cont_vals_safe": prep.cont_vals_safe,
        "fixed_vars_safe": sorted(prep.fixed_vars_safe),
        "random_vars_safe": sorted(prep.random_vars_safe),
        "fixed_terms_safe": prep.fixed_terms_safe,
        "include_intercept": prep.include_intercept,
        "random_specs_safe": prep.random_specs_safe,
    }


def _rehydrate_prep(inputs: Mapping[str, Any]) -> PreparedMixedData:
    return PreparedMixedData(
        ready=True,
        y=inputs["y"],
        trials=inputs["trials"],
        n_obs=int(inputs["n_obs"]),
        is_num_safe=dict(inputs["is_num_safe"]),
        factor_levels_safe=dict(inputs["factor_levels_safe"]),
        factor_codes_safe=dict(inputs["factor_codes_safe"]),
        cont_vals_safe=dict(inputs["cont_vals_safe"]),
        fixed_vars_safe=list(inputs["fixed_vars_safe"]),
        random_vars_safe=list(inputs["random_vars_safe"]),
        fixed_terms_safe=list(inputs["fixed_terms_safe"]),
        include_intercept=bool(inputs["include_intercept"]),
        random_specs_safe=list(inputs["random_specs_safe"]),
    )


def _summarize_base_fit(
    base_bundle: Mapping[str, Any],
    model_inputs: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute fit stats and fixed-effect coefficient table from a cached base fit."""
    prep_r = _rehydrate_prep(model_inputs)
    kind = base_bundle["kind"]
    if kind == "LMM":
        full_fit: LmmFitResult = base_bundle["fit"]
        is_reml = full_fit.reml
        fit_stats = {
            "is_reml": is_reml,
            "deviance": float("nan") if is_reml else float(full_fit.deviance_or_reml),
            "deviance_reml": float(full_fit.deviance_or_reml) if is_reml else float("nan"),
            "loglik": float(full_fit.loglik),
            "df": int(full_fit.df_model),
            "aic": float(full_fit.aic),
            "bic": float(full_fit.bic),
            "nobs": int(full_fit.n_obs),
            "ngrps": {
                spec["group_var"]: len(prep_r.factor_levels_safe[spec["group_var"]])
                for spec in prep_r.random_specs_safe
            },
        }
        # Fixed effects table always uses Satterthwaite df + unadjusted SEs (matching lmerTest::summary)
        se_fe = np.sqrt(np.maximum(np.diag(full_fit.vcov), 0.0))
        df_fe = satterthwaite_1d_dfs(full_fit, np.eye(len(full_fit.beta)))
        t_fe = full_fit.beta / np.where(se_fe > 0.0, se_fe, np.nan)
        p_fe = np.array(
            [
                float(2.0 * stats.t.sf(abs(tv), df=max(float(dv), 1.0))) if math.isfinite(tv) else float("nan")
                for tv, dv in zip(t_fe, df_fe)
            ],
            dtype=np.float64,
        )
        fe_coef = {
            "rownames": list(full_fit.col_names),
            "estimate": full_fit.beta.tolist(),
            "se": se_fe.tolist(),
            "df": df_fe.tolist(),
            "stat": t_fe.tolist(),
            "pval": p_fe.tolist(),
        }
        return {
            "fit_stats": fit_stats,
            "fe_coef": fe_coef,
            "var_corr": full_fit.var_corr,
            "res_sigma": float(full_fit.sigma),
            "ranef_list": full_fit.ranef,
            "is_singular": bool(full_fit.is_singular),
            "conv_messages": list(full_fit.conv_messages),
        }

    full_fit_g: GlmmFitResult = base_bundle["fit"]
    fit_stats = {
        "is_reml": False,
        "deviance": float(full_fit_g.deviance),
        "deviance_reml": float("nan"),
        "loglik": float(full_fit_g.loglik),
        "df": int(full_fit_g.df_model),
        "aic": float(full_fit_g.aic),
        "bic": float(full_fit_g.bic),
        "nobs": int(full_fit_g.n_obs),
        "ngrps": {
            spec["group_var"]: len(prep_r.factor_levels_safe[spec["group_var"]])
            for spec in prep_r.random_specs_safe
        },
    }
    se_fe = np.sqrt(np.maximum(np.diag(full_fit_g.vcov), 0.0))
    z_fe = full_fit_g.beta / np.where(se_fe > 0.0, se_fe, np.nan)
    p_fe = np.array(
        [float(2.0 * stats.norm.sf(abs(zv))) if math.isfinite(zv) else float("nan") for zv in z_fe],
        dtype=np.float64,
    )
    fe_coef = {
        "rownames": list(full_fit_g.col_names),
        "estimate": full_fit_g.beta.tolist(),
        "se": se_fe.tolist(),
        "df": [],
        "stat": z_fe.tolist(),
        "pval": p_fe.tolist(),
    }
    return {
        "fit_stats": fit_stats,
        "fe_coef": fe_coef,
        "var_corr": full_fit_g.var_corr,
        "res_sigma": float(full_fit_g.sigma),
        "ranef_list": full_fit_g.ranef,
        "is_singular": bool(full_fit_g.is_singular),
        "conv_messages": list(full_fit_g.conv_messages),
    }


@jasp.step(cache="auto")
def _freq_anova_tests_step(
    base_bundle: dict[str, Any],
    model_inputs: dict[str, Any],
    *,
    factor_contrast: str,
    anova_type: str,
    test_method: str,
    intercept_test: bool,
    family: str | None,
    link: str | None,
) -> dict[str, Any]:
    """Deterministic Type II/III ANOVA tests (Satterthwaite, KR, or LRT) on a cached base fit."""
    jasp.check_cancelled()
    prep_r = _rehydrate_prep(model_inputs)
    design: CompiledFixedDesign = base_bundle["design"]
    blocks = build_random_blocks(prep_r, factor_contrast)
    kind = base_bundle["kind"]
    if kind == "LMM":
        anova_rows, lrt_terms = lmm_anova_from_fit(
            base_bundle["fit"],
            design,
            prep_r.y,
            blocks,
            anova_type=anova_type,
            test_method=test_method,
            intercept_test=intercept_test,
            prep=prep_r,
        )
    else:
        assert family is not None and link is not None
        anova_rows, lrt_terms = glmm_anova_from_fit(
            base_bundle["fit"],
            design,
            prep_r.y,
            prep_r.trials,
            blocks,
            family=family,
            link=link,
            anova_type=anova_type,
            intercept_test=intercept_test,
        )
    return {
        "anova_rows": anova_rows,
        "lrt_terms": lrt_terms,
    }


def _freq_parametric_bootstrap_impl(
    base_bundle: dict[str, Any],
    lrt_bundle: dict[str, Any],
    model_inputs: dict[str, Any],
    *,
    factor_contrast: str,
    bootstrap_samples: int,
    family: str | None,
    link: str | None,
    seed: int | None,
) -> list[dict[str, Any]]:
    """Parametric bootstrap LRT p-values (uncached helper for unseeded runs)."""
    jasp.check_cancelled()
    lrt_terms = lrt_bundle["lrt_terms"]
    if not lrt_terms:
        return list(lrt_bundle["anova_rows"])
    prep_r = _rehydrate_prep(model_inputs)
    design: CompiledFixedDesign = base_bundle["design"]
    blocks = build_random_blocks(prep_r, factor_contrast)
    if base_bundle["kind"] == "LMM":
        return lmm_parametric_bootstrap_from_lrt(
            design,
            blocks,
            lrt_terms,
            bootstrap_samples=bootstrap_samples,
            seed=seed,
        )
    assert family is not None and link is not None
    return glmm_parametric_bootstrap_from_lrt(
        design,
        prep_r.trials,
        blocks,
        lrt_terms,
        family=family,
        link=link,
        bootstrap_samples=bootstrap_samples,
        seed=seed,
    )


@jasp.step(cache="always")
def _freq_parametric_bootstrap_step(
    base_bundle: dict[str, Any],
    lrt_bundle: dict[str, Any],
    model_inputs: dict[str, Any],
    *,
    factor_contrast: str,
    bootstrap_samples: int,
    family: str | None,
    link: str | None,
    seed: int,
) -> list[dict[str, Any]]:
    """Seeded parametric bootstrap LRT cached step (`cache="always"`)."""
    return _freq_parametric_bootstrap_impl(
        base_bundle,
        lrt_bundle,
        model_inputs,
        factor_contrast=factor_contrast,
        bootstrap_samples=bootstrap_samples,
        family=family,
        link=link,
        seed=seed,
    )


@jasp.step(cache="auto")
def _fit_full_freq_grid_base_step(
    model_inputs: dict[str, Any],
    *,
    kind: str,
    factor_contrast: str,
    reml: bool,
    family: str | None,
    link: str | None,
) -> dict[str, Any]:
    """Heavy full-model fit for EMMs / Trends / Plots, independent of CI/contrast/df toggles."""
    jasp.check_cancelled()
    prep_r = _rehydrate_prep(model_inputs)
    design = build_fixed_design_matrix(prep_r, factor_contrast)
    blocks = build_random_blocks(prep_r, factor_contrast)
    if kind == "LMM":
        fit = fit_lmm(design.X, prep_r.y, design.col_names, blocks, reml=reml)
        return {
            "kind": "LMM",
            "fit": fit,
            "design": design,
        }
    assert family is not None and link is not None
    fit_g = fit_glmm(
        design.X, prep_r.y, prep_r.trials, design.col_names, blocks,
        family=family, link=link, compute_hessian_vcov=True,
    )
    return {
        "kind": "GLMM",
        "fit": fit_g,
        "design": design,
    }


def _compute_freq_emm(
    base_fit_bundle: Mapping[str, Any],
    *,
    vars_safe: Sequence[str],
    sd_mult: float,
    ci_level: float,
    df_method: str,
    force_df: bool,
    use_response: bool,
    do_comp: bool,
    comp_null: float,
    contrasts_list: Sequence[tuple[str, Sequence[float]]],
    p_adj: str,
    kr_fit: LmmFitResult | None = None,
) -> dict[str, Any]:
    kind = base_fit_bundle["kind"]
    is_glm = kind == "GLMM"
    fit: LmmFitResult | GlmmFitResult = base_fit_bundle["fit"]
    design: CompiledFixedDesign = base_fit_bundle["design"]
    ci_lvl = norm_ci(ci_level)

    cells, X_grid, avgd_over = build_reference_grid(design, vars_safe, sd_mult)
    Xg_k = X_grid[:, fit.keep_cols]
    eta_g = Xg_k @ fit.beta if len(fit.beta) > 0 else np.zeros(len(cells))

    df_disabled = False
    eff_df_method = df_method
    if not is_glm and df_method in ("satterthwaite", "kenwardRoger"):
        if fit.n_obs > 3000 and not force_df:
            eff_df_method = "asymptotic"
            df_disabled = True

    if not is_glm and eff_df_method == "kenwardRoger":
        kr_src = kr_fit if kr_fit is not None else fit
        assert isinstance(kr_src, LmmFitResult)
        Xg_kr = X_grid[:, kr_src.keep_cols]
        se_eta, df_g = kenward_roger_1d_dfs(kr_src, Xg_kr)
        from ._lmm_engine import _ensure_kr_cache
        vcov_use = _ensure_kr_cache(kr_src)["Phi_A"]
    elif not is_glm and eff_df_method == "satterthwaite":
        assert isinstance(fit, LmmFitResult)
        vcov_use = fit.vcov
        se_eta = np.sqrt(np.maximum(np.sum((Xg_k @ vcov_use) * Xg_k, axis=1), 0.0))
        df_g = satterthwaite_1d_dfs(fit, Xg_k)
    else:
        vcov_use = fit.vcov
        se_eta = np.sqrt(np.maximum(np.sum((Xg_k @ vcov_use) * Xg_k, axis=1), 0.0))
        df_g = np.full(len(cells), float("inf"), dtype=np.float64)

    crit = np.array(
        [
            float(stats.t.ppf(0.5 + 0.5 * ci_lvl, df=d)) if math.isfinite(d) else float(stats.norm.ppf(0.5 + 0.5 * ci_lvl))
            for d in df_g
        ],
        dtype=np.float64,
    )
    lo_eta = eta_g - crit * se_eta
    hi_eta = eta_g + crit * se_eta

    if is_glm and use_response:
        assert isinstance(fit, GlmmFitResult)
        est = np.asarray(inverse_link(fit.link, eta_g), dtype=np.float64)
        dmu = np.abs(dmu_deta(fit.link, eta_g, est))
        se_out = dmu * se_eta
        lo_raw = np.asarray(inverse_link(fit.link, lo_eta), dtype=np.float64)
        hi_raw = np.asarray(inverse_link(fit.link, hi_eta), dtype=np.float64)
        lo_out = np.minimum(lo_raw, hi_raw)
        hi_out = np.maximum(lo_raw, hi_raw)
    else:
        est = eta_g
        se_out = se_eta
        lo_out = lo_eta
        hi_out = hi_eta

    stat_is_t = not is_glm and eff_df_method != "asymptotic"
    rows_out: list[dict[str, Any]] = []
    for i, cell in enumerate(cells):
        rd = dict(cell)
        rd["estimate"] = float(est[i])
        rd["se"] = float(se_out[i])
        rd["df"] = float(df_g[i])
        rd["lower"] = float(lo_out[i])
        rd["upper"] = float(hi_out[i])
        if do_comp:
            # emmeans::test() tests the linear predictor against null on the link scale.
            sv = float((eta_g[i] - comp_null) / se_eta[i]) if se_eta[i] > 0 else float("nan")
            if math.isfinite(sv):
                pv = (
                    float(2.0 * stats.t.sf(abs(sv), df=max(float(df_g[i]), 1.0)))
                    if stat_is_t and math.isfinite(df_g[i])
                    else float(2.0 * stats.norm.sf(abs(sv)))
                )
            else:
                pv = float("nan")
            rd["stat"] = sv
            rd["pval"] = pv
        rows_out.append(rd)

    # Contrasts
    contrast_rows: list[dict[str, Any]] = []
    contrast_stat_is_t = stat_is_t
    valid_contrs = [(nm, list(w)) for nm, w in contrasts_list if len(w) == len(cells)]
    if valid_contrs:
        W_c = np.array([w for _, w in valid_contrs], dtype=np.float64)
        if is_glm and use_response:
            assert isinstance(fit, GlmmFitResult)
            dmu_vec = dmu_deta(fit.link, eta_g, est)
            vcov_eta = Xg_k @ vcov_use @ Xg_k.T
            vcov_resp = (dmu_vec[:, None] * vcov_eta) * dmu_vec[None, :]
            c_est = W_c @ est
            c_vcov = W_c @ vcov_resp @ W_c.T
            c_df = np.full(len(valid_contrs), float("inf"), dtype=np.float64)
            contrast_stat_is_t = False
        else:
            C_mat = W_c @ Xg_k
            c_est = C_mat @ fit.beta
            c_vcov = C_mat @ vcov_use @ C_mat.T
            if not is_glm and eff_df_method == "kenwardRoger":
                assert isinstance(fit, LmmFitResult)
                c_se_kr, c_df = kenward_roger_1d_dfs(fit, C_mat)
            elif not is_glm and eff_df_method == "satterthwaite":
                assert isinstance(fit, LmmFitResult)
                c_df = satterthwaite_1d_dfs(fit, C_mat)
            else:
                c_df = np.full(len(valid_contrs), float("inf"), dtype=np.float64)
            contrast_stat_is_t = not is_glm and eff_df_method != "asymptotic"

        c_se = np.sqrt(np.maximum(np.diag(c_vcov), 0.0))
        c_stat = c_est / np.where(c_se > 0.0, c_se, np.nan)
        p_raw = np.array(
            [
                (
                    float(2.0 * stats.t.sf(abs(ts), df=max(float(d), 1.0)))
                    if (contrast_stat_is_t and math.isfinite(d))
                    else float(2.0 * stats.norm.sf(abs(ts)))
                )
                if math.isfinite(ts)
                else float("nan")
                for ts, d in zip(c_stat, c_df)
            ],
            dtype=np.float64,
        )
        p_final = adjust_p_values(
            p_raw, p_adj, t_stats=c_stat, dfs=c_df, cov_mat=c_vcov, n_grid_means=len(cells)
        )
        c_crit = np.array(
            [
                float(stats.t.ppf(0.5 + 0.5 * ci_lvl, df=d)) if (contrast_stat_is_t and math.isfinite(d)) else float(stats.norm.ppf(0.5 + 0.5 * ci_lvl))
                for d in c_df
            ],
            dtype=np.float64,
        )
        for idx_c, (cname, _) in enumerate(valid_contrs):
            contrast_rows.append(
                {
                    "contrast": cname,
                    "estimate": float(c_est[idx_c]),
                    "se": float(c_se[idx_c]),
                    "df": float(c_df[idx_c]),
                    "lower": float(c_est[idx_c] - c_crit[idx_c] * c_se[idx_c]),
                    "upper": float(c_est[idx_c] + c_crit[idx_c] * c_se[idx_c]),
                    "stat": float(c_stat[idx_c]),
                    "pval": float(p_final[idx_c]),
                }
            )

    return {
        "vars_safe": list(vars_safe),
        "rows": rows_out,
        "stat_is_t": stat_is_t,
        "avgd_over": avgd_over,
        "df_disabled": df_disabled,
        "contrast_rows": contrast_rows,
        "contrast_est_name": "estimate",
        "contrast_stat_is_t": contrast_stat_is_t,
    }


def _compute_freq_trends(
    base_fit_bundle: Mapping[str, Any],
    *,
    trend_var_safe: str,
    vars_safe: Sequence[str],
    sd_mult: float,
    ci_level: float,
    df_method: str,
    force_df: bool,
    do_comp: bool,
    comp_null: float,
    contrasts_list: Sequence[tuple[str, Sequence[float]]],
    p_adj: str,
) -> dict[str, Any]:
    kind = base_fit_bundle["kind"]
    is_glm = kind == "GLMM"
    fit: LmmFitResult | GlmmFitResult = base_fit_bundle["fit"]
    design: CompiledFixedDesign = base_fit_bundle["design"]
    ci_lvl = norm_ci(ci_level)

    cells, X_grid, avgd_over = build_trend_grid(design, trend_var_safe, vars_safe, sd_mult)
    Xg_k = X_grid[:, fit.keep_cols]
    slopes = Xg_k @ fit.beta if len(fit.beta) > 0 else np.zeros(len(cells))

    df_disabled = False
    eff_df_method = df_method
    if not is_glm and df_method in ("satterthwaite", "kenwardRoger"):
        if fit.n_obs > 3000 and not force_df:
            eff_df_method = "asymptotic"
            df_disabled = True

    if not is_glm and eff_df_method == "kenwardRoger":
        assert isinstance(fit, LmmFitResult)
        se_tr, df_g = kenward_roger_1d_dfs(fit, Xg_k)
        from ._lmm_engine import _ensure_kr_cache
        vcov_use = _ensure_kr_cache(fit)["Phi_A"]
    elif not is_glm and eff_df_method == "satterthwaite":
        assert isinstance(fit, LmmFitResult)
        vcov_use = fit.vcov
        se_tr = np.sqrt(np.maximum(np.sum((Xg_k @ vcov_use) * Xg_k, axis=1), 0.0))
        df_g = satterthwaite_1d_dfs(fit, Xg_k)
    else:
        vcov_use = fit.vcov
        se_tr = np.sqrt(np.maximum(np.sum((Xg_k @ vcov_use) * Xg_k, axis=1), 0.0))
        df_g = np.full(len(cells), float("inf"), dtype=np.float64)

    crit = np.array(
        [
            float(stats.t.ppf(0.5 + 0.5 * ci_lvl, df=d)) if math.isfinite(d) else float(stats.norm.ppf(0.5 + 0.5 * ci_lvl))
            for d in df_g
        ],
        dtype=np.float64,
    )
    stat_is_t = not is_glm and eff_df_method != "asymptotic"

    rows_out: list[dict[str, Any]] = []
    for i, cell in enumerate(cells):
        rd = dict(cell)
        rd["slope"] = float(slopes[i])
        rd["se"] = float(se_tr[i])
        rd["df"] = float(df_g[i])
        rd["lower"] = float(slopes[i] - crit[i] * se_tr[i])
        rd["upper"] = float(slopes[i] + crit[i] * se_tr[i])
        if do_comp:
            sv = float((slopes[i] - comp_null) / se_tr[i]) if se_tr[i] > 0 else float("nan")
            if math.isfinite(sv):
                pv = (
                    float(2.0 * stats.t.sf(abs(sv), df=max(float(df_g[i]), 1.0)))
                    if stat_is_t and math.isfinite(df_g[i])
                    else float(2.0 * stats.norm.sf(abs(sv)))
                )
            else:
                pv = float("nan")
            rd["stat"] = sv
            rd["pval"] = pv
        rows_out.append(rd)

    contrast_rows: list[dict[str, Any]] = []
    valid_contrs = [(nm, list(w)) for nm, w in contrasts_list if len(w) == len(cells)]
    if valid_contrs:
        W_c = np.array([w for _, w in valid_contrs], dtype=np.float64)
        C_mat = W_c @ Xg_k
        c_est = C_mat @ fit.beta
        c_vcov = C_mat @ vcov_use @ C_mat.T
        if not is_glm and eff_df_method == "kenwardRoger":
            assert isinstance(fit, LmmFitResult)
            c_se, c_df = kenward_roger_1d_dfs(fit, C_mat)
        elif not is_glm and eff_df_method == "satterthwaite":
            assert isinstance(fit, LmmFitResult)
            c_se = np.sqrt(np.maximum(np.diag(c_vcov), 0.0))
            c_df = satterthwaite_1d_dfs(fit, C_mat)
        else:
            c_se = np.sqrt(np.maximum(np.diag(c_vcov), 0.0))
            c_df = np.full(len(valid_contrs), float("inf"), dtype=np.float64)
        c_stat = c_est / np.where(c_se > 0.0, c_se, np.nan)
        p_raw = np.array(
            [
                (
                    float(2.0 * stats.t.sf(abs(ts), df=max(float(d), 1.0)))
                    if (stat_is_t and math.isfinite(d))
                    else float(2.0 * stats.norm.sf(abs(ts)))
                )
                if math.isfinite(ts)
                else float("nan")
                for ts, d in zip(c_stat, c_df)
            ],
            dtype=np.float64,
        )
        p_final = adjust_p_values(
            p_raw, p_adj, t_stats=c_stat, dfs=c_df, cov_mat=c_vcov, n_grid_means=len(cells)
        )
        c_crit = np.array(
            [
                float(stats.t.ppf(0.5 + 0.5 * ci_lvl, df=d)) if (stat_is_t and math.isfinite(d)) else float(stats.norm.ppf(0.5 + 0.5 * ci_lvl))
                for d in c_df
            ],
            dtype=np.float64,
        )
        for idx_c, (cname, _) in enumerate(valid_contrs):
            contrast_rows.append(
                {
                    "contrast": cname,
                    "estimate": float(c_est[idx_c]),
                    "se": float(c_se[idx_c]),
                    "df": float(c_df[idx_c]),
                    "lower": float(c_est[idx_c] - c_crit[idx_c] * c_se[idx_c]),
                    "upper": float(c_est[idx_c] + c_crit[idx_c] * c_se[idx_c]),
                    "stat": float(c_stat[idx_c]),
                    "pval": float(p_final[idx_c]),
                }
            )

    return {
        "trend_var_safe": trend_var_safe,
        "vars_safe": list(vars_safe),
        "rows": rows_out,
        "stat_is_t": stat_is_t,
        "avgd_over": avgd_over,
        "df_disabled": df_disabled,
        "contrast_rows": contrast_rows,
        "contrast_stat_is_t": stat_is_t,
    }


def _run_frequentist_mm(
    data: jasp.Dataset,
    opts: MixedModelsLMMOptions | MixedModelsGLMMOptions,
    *,
    kind: str,
) -> jasp.Report:
    is_glm = kind == "GLMM"
    report = jasp.Report()

    prep = prepare_mixed_data(data, opts, kind=kind)
    if not prep.ready:
        report.callout(
            "hint",
            prep.hint,
            title="Generalized Linear Mixed Models" if is_glm else "Linear Mixed Models",
            level="info",
        )
        return report

    if is_glm:
        assert isinstance(opts, MixedModelsGLMMOptions)
        if opts.test_method == "parametricBootstrap" and opts.family != "gaussian":
            raise ValueError(
                f"Parametric bootstrap is not supported for {opts.family} family. "
                "Please use a different test method (e.g., likelihood ratio test)."
            )
        if opts.family == "binomial" and len(prep.fixed_terms_safe) == 0:
            raise ValueError(
                "Mixed-effects models with a fixed intercept only are not supported for aggregated binomial family."
            )

    model_inputs = _serialize_prep_model_inputs(prep)
    need_reml_full = (not is_glm) and opts.test_method in ("satterthwaite", "kenwardRoger")
    try:
        base_bundle = _fit_full_freq_grid_base_step(
            model_inputs,
            kind=kind,
            factor_contrast=opts.factor_contrast,
            reml=need_reml_full,
            family=opts.family if is_glm else None,
            link=opts.link if is_glm else None,
        )
    except ValueError as exc:
        msg = str(exc)
        for sv, disp in prep.safe_to_display.items():
            msg = msg.replace(f"'{sv}'", f"'{disp}'")
        raise ValueError(msg) from exc

    fit = _summarize_base_fit(base_bundle, model_inputs)
    det_test_method = "likelihoodRatioTest" if opts.test_method == "parametricBootstrap" else opts.test_method
    anova_bundle = _freq_anova_tests_step(
        base_bundle,
        model_inputs,
        factor_contrast=opts.factor_contrast,
        anova_type=opts.type,
        test_method=det_test_method,
        intercept_test=opts.intercept_test,
        family=opts.family if is_glm else None,
        link=opts.link if is_glm else None,
    )
    if opts.test_method == "parametricBootstrap":
        if opts.set_seed:
            anova_rows = _freq_parametric_bootstrap_step(
                base_bundle,
                anova_bundle,
                model_inputs,
                factor_contrast=opts.factor_contrast,
                bootstrap_samples=int(opts.bootstrap_samples),
                family=opts.family if is_glm else None,
                link=opts.link if is_glm else None,
                seed=int(opts.seed),
            )
        else:
            anova_rows = _freq_parametric_bootstrap_impl(
                base_bundle,
                anova_bundle,
                model_inputs,
                factor_contrast=opts.factor_contrast,
                bootstrap_samples=int(opts.bootstrap_samples),
                family=opts.family if is_glm else None,
                link=opts.link if is_glm else None,
                seed=None,
            )
    else:
        anova_rows = anova_bundle["anova_rows"]
    fit["anova_rows"] = anova_rows

    # 1. ANOVA Summary table
    is_f_test = opts.test_method in ("satterthwaite", "kenwardRoger")
    is_pb = opts.test_method == "parametricBootstrap"
    acols: list[dict[str, Any]] = [
        {"key": "effect", "label": "Effect", "type": "string"},
        {"key": "df", "label": "df", "type": "string" if is_f_test else "int"},
        {"key": "stat", "label": "F" if is_f_test else "ChiSq", "type": "number"},
        {"key": "pval", "label": "p", "type": "pvalue"},
    ]
    if is_pb:
        acols.append({"key": "pvalBoot", "label": "p (bootstrap)", "type": "pvalue"})
    if opts.vovk_sellke:
        acols.append({"key": "vovkSellke", "label": "VS-MPR", "type": "number"})
        if is_pb:
            acols.append({"key": "pvalBootVS", "label": "VS-MPR (bootstrap)", "type": "number"})

    arows: list[dict[str, Any]] = []
    for ar in fit["anova_rows"]:
        r: dict[str, Any] = {
            "effect": format_effect_term(ar["effect_raw"], prep.safe_to_display),
            "df": ar["df_val"],
            "stat": float(ar["stat"]),
            "pval": float(ar["pval"]),
        }
        if is_pb:
            r["pvalBoot"] = float(ar["pval_boot"])
        if opts.vovk_sellke:
            r["vovkSellke"] = vovk_sellke_mpr(float(ar["pval"]))
            if is_pb:
                r["pvalBootVS"] = vovk_sellke_mpr(float(ar["pval_boot"]))
        arows.append(r)

    re_disp = [prep.safe_to_display.get(s, s) for s in prep.random_vars_safe]
    afns = [msg_re_grouping(re_disp)]
    if fit["is_singular"]:
        afns.append(
            "Warning: Model fit is singular. Specified random effects parameters (random intercepts "
            "and random slopes) cannot be estimated from the available data."
        )
    elif fit["conv_messages"]:
        afns.append(
            "Warning: Numerical problems with the maximum-likelihood estimate (e.g., gradients too large)."
        )
    if prep.n_missing > 0:
        afns.append(msg_missing_rows(prep.n_missing))
    afns.extend(prep.formula_notes)
    afns.append(f"Type {'III' if opts.type == '3' else 'II'} Sum of Squares")
    if is_glm:
        assert isinstance(opts, MixedModelsGLMMOptions)
        afns.append(msg_glmm_type(opts.family, opts.link))
        if opts.family == "bernoulli" and prep.binomial_success is not None:
            afns.append(f"'{prep.binomial_success}' level coded as success.")
    method_lbl = {
        "satterthwaite": "Satterthwaite",
        "kenwardRoger": "Kenward-Roger",
        "likelihoodRatioTest": "likelihood ratio tests",
        "parametricBootstrap": "parametric bootstrap",
    }.get(opts.test_method, opts.test_method)
    afns.append(f"Model terms tested with {method_lbl} method.")
    if opts.vovk_sellke:
        afns.append(msg_vovk_sellke())

    report.table(
        "anova_summary",
        "ANOVA Summary",
        columns=acols,
        rows=arows,
        footnotes=make_footnotes(afns, "anova"),
    )

    # 2. Model Summary (Fit statistics + Sample sizes)
    if opts.model_summary:
        fs = fit["fit_stats"]
        is_reml = bool(fs["is_reml"])
        fs_cols = [
            {"key": "devianceREML" if is_reml else "deviance", "label": "Deviance (REML)" if is_reml else "Deviance", "type": "number"},
            {"key": "loglik", "label": "log Lik.", "type": "number"},
            {"key": "df", "label": "df", "type": "int"},
            {"key": "aic", "label": "AIC", "type": "number"},
            {"key": "bic", "label": "BIC", "type": "number"},
        ]
        fs_row: dict[str, Any] = {
            "loglik": float(fs["loglik"]),
            "df": int(fs["df"]),
            "aic": float(fs["aic"]),
            "bic": float(fs["bic"]),
        }
        if is_reml:
            fs_row["devianceREML"] = float(fs["deviance_reml"])
        else:
            fs_row["deviance"] = float(fs["deviance"])
        fs_fn = (
            "The model was fitted using restricted maximum likelihood. Please note that models with "
            "different fixed effects cannot be compared when REML is used. To use ML, switch "
            "'Test method' to 'Likelihood ratio tests'."
            if is_reml
            else "The model was fitted using maximum likelihood."
        )
        t_fit = jasp.TableNode(
            id="fit_summary/fit_statistics",
            title="Fit statistics",
            columns=[jasp.TableColumn.model_validate(c) for c in fs_cols],
            rows=[{k: v for k, v in fs_row.items()}],
            footnotes=[jasp.Footnote(id="fit_1", text=fs_fn)],
        )

        sz_cols = [jasp.TableColumn(key="observations", label="Observations", type="int")]
        sz_row: dict[str, Any] = {"observations": int(fs["nobs"])}
        for gi, (gn, gcnt) in enumerate(fs["ngrps"].items(), start=1):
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
            sz_row[ckey] = int(gcnt)
        t_sizes = jasp.TableNode(
            id="fit_summary/sample_sizes",
            title="Sample sizes",
            columns=sz_cols,
            rows=[sz_row],
        )
        report.section("fit_summary", "Model summary", [t_fit, t_sizes])

    # 3. Fixed Effects Estimates
    if opts.fixed_effect_estimate:
        fe = fit["fe_coef"]
        fecols: list[dict[str, Any]] = [
            {"key": "term", "label": "Term", "type": "string"},
            {"key": "estimate", "label": "Estimate", "type": "number"},
            {"key": "se", "label": "SE", "type": "number"},
        ]
        if not is_glm:
            fecols.append({"key": "df", "label": "df", "type": "number"})
        fecols.append({"key": "stat", "label": "z" if is_glm else "t", "type": "number"})
        fecols.append({"key": "pval", "label": "p", "type": "pvalue"})
        if opts.vovk_sellke:
            fecols.append({"key": "vovkSellke", "label": "VS-MPR", "type": "number"})

        ferows: list[dict[str, Any]] = []
        for i, rname in enumerate(fe["rownames"]):
            r_fe: dict[str, Any] = {
                "term": format_coef_term(rname, prep.fixed_vars_safe, prep.safe_to_display),
                "estimate": float(fe["estimate"][i]),
                "se": float(fe["se"][i]),
                "stat": float(fe["stat"][i]),
                "pval": float(fe["pval"][i]),
            }
            if not is_glm:
                r_fe["df"] = float(fe["df"][i])
            if opts.vovk_sellke:
                r_fe["vovkSellke"] = vovk_sellke_mpr(float(fe["pval"][i]))
            ferows.append(r_fe)

        fefns = [msg_interpretability(opts.factor_contrast)]
        if opts.vovk_sellke:
            fefns.append(msg_vovk_sellke())
        report.table(
            "fixed_effects",
            "Fixed Effects Estimates",
            columns=fecols,
            rows=ferows,
            footnotes=make_footnotes(fefns, "fe"),
        )

    # 4. Variance / Correlation Estimates
    if opts.variance_correlation_estimate:
        emit_variance_tables(
            report,
            fit["var_corr"],
            fit["res_sigma"],
            prep.fixed_vars_safe,
            prep.safe_to_display,
            msg_interpretability(opts.factor_contrast),
            include_residual=(not is_glm) or math.isfinite(fit["res_sigma"]),
        )

    # 5. Random Effects Estimates
    if opts.random_effect_estimate:
        emit_random_effects_tables(
            report,
            fit["ranef_list"],
            prep.fixed_vars_safe,
            prep.safe_to_display,
        )

    # Reuse the already-fitted full model from `_fit_full_freq_grid_base_step` for EMMs, Trends, and Plots
    def _get_base_bundle() -> dict[str, Any]:
        return base_bundle

    # 6. Effects Plots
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
                kr_fit_plot: LmmFitResult | None = None
                plot_df_method = "asymptotic"
                if not is_glm:
                    plot_df_method = "kenwardRoger"
                    if not need_reml_full:
                        reml_b = _fit_full_freq_grid_base_step(
                            model_inputs,
                            kind=kind,
                            factor_contrast=opts.factor_contrast,
                            reml=True,
                            family=None,
                            link=None,
                        )
                        kr_fit_plot = reml_b["fit"]
                emm_p = _compute_freq_emm(
                    _get_base_bundle(),
                    vars_safe=plot_vars_safe,
                    sd_mult=1.0,
                    ci_level=opts.plot_ci_level,
                    df_method=plot_df_method,
                    force_df=False,
                    use_response=is_glm,
                    do_comp=False,
                    comp_null=0.0,
                    contrasts_list=[],
                    p_adj="none",
                    kr_fit=kr_fit_plot,
                )
                if emm_p["rows"]:
                    model_emm_df = pl.DataFrame(emm_p["rows"])
            except Exception:
                model_emm_df = None
        emit_effects_plots(report, prep, opts, model_emm_df=model_emm_df)

    # 7. Estimated Marginal Means & Custom Contrasts
    mm_safe = [prep.orig_to_safe[v] for v in (opts.marginal_means_terms or []) if v in prep.orig_to_safe]
    if mm_safe:
        contrs = parse_custom_contrasts(opts.contrasts) if opts.marginal_means_contrast else []
        emm_res = _compute_freq_emm(
            _get_base_bundle(),
            vars_safe=mm_safe,
            sd_mult=opts.marginal_means_sd,
            ci_level=opts.marginal_means_ci_level,
            df_method=opts.marginal_means_df if isinstance(opts, MixedModelsLMMOptions) else "asymptotic",
            force_df=opts.marginal_means_df_estimated if isinstance(opts, MixedModelsLMMOptions) else False,
            use_response=opts.marginal_means_response if isinstance(opts, MixedModelsGLMMOptions) else True,
            do_comp=opts.marginal_means_comparison,
            comp_null=opts.marginal_means_comparison_with,
            contrasts_list=contrs,
            p_adj=opts.marginal_means_p_adjustment,
        )
        emit_emm_tables(report, emm_res, prep, opts, is_freq=True, is_glm=is_glm)

    # 8. Estimated Trends & Custom Contrasts
    tr_v_orig = opts.trends_trend_variable
    tr_v_safe = prep.orig_to_safe.get(tr_v_orig, "") if tr_v_orig else ""
    tr_m_safe = [prep.orig_to_safe[v] for v in (opts.trends_variables or []) if v in prep.orig_to_safe]
    if tr_v_safe and tr_m_safe:
        t_contrs = parse_custom_contrasts(opts.trends_contrasts) if opts.trends_contrast else []
        tr_res = _compute_freq_trends(
            _get_base_bundle(),
            trend_var_safe=tr_v_safe,
            vars_safe=tr_m_safe,
            sd_mult=opts.trends_sd,
            ci_level=opts.trends_ci_level,
            df_method=opts.trends_df if isinstance(opts, MixedModelsLMMOptions) else "asymptotic",
            force_df=opts.trends_df_estimated if isinstance(opts, MixedModelsLMMOptions) else False,
            do_comp=opts.trends_comparison,
            comp_null=opts.trends_comparison_with,
            contrasts_list=t_contrs,
            p_adj=opts.trends_p_adjustment,
        )
        emit_trends_tables(report, tr_res, prep, opts, is_freq=True, is_glm=is_glm)

    return report


@jasp.analysis("MixedModelsLMM", options_model=MixedModelsLMMOptions)
def mixed_models_lmm(data: jasp.Dataset, opts: MixedModelsLMMOptions) -> jasp.Report:
    """Classical Linear Mixed Models (`MixedModelsLMM`)."""
    return _run_frequentist_mm(data, opts, kind="LMM")


@jasp.analysis("MixedModelsGLMM", options_model=MixedModelsGLMMOptions)
def mixed_models_glmm(data: jasp.Dataset, opts: MixedModelsGLMMOptions) -> jasp.Report:
    """Classical Generalized Linear Mixed Models (`MixedModelsGLMM`)."""
    return _run_frequentist_mm(data, opts, kind="GLMM")
