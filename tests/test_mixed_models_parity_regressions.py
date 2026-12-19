"""Permanent regression tests for Classic R (`lme4`/`lmerTest`/`afex`/`emmeans`/`rstanarm`/`stanova`) parity."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

import jasp.testing as jt
import jasp_mixed_models
from jasp_mixed_models._common import build_fixed_design_matrix, build_random_blocks, prepare_mixed_data
from jasp_mixed_models._glmm_engine import _data_loglik, fit_glmm
from jasp_mixed_models._options import MixedModelsGLMMOptions
from jasp_mixed_models.bayesian import _vehtari_rhat_bulk_ess

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def _load_fixture_csv(name: str) -> pl.DataFrame:
    return pl.read_csv(FIXTURES_DIR / name)


def _run(aname: str, df: pl.DataFrame, opts: dict[str, Any]) -> jt.TestRunResult:
    return jt.run(jasp_mixed_models.MODULE.analyses[aname], df, opts)


def test_expand_grid_ordering_and_inf_df() -> None:
    larks = _load_fixture_csv("larks_and_owls.csv").with_columns(
        [
            pl.col("Chronotype").cast(pl.Enum(["Morning", "Intermediate", "Evening"])),
            pl.col("TimeOfDay").cast(pl.Enum(["Morning", "Evening"])),
        ]
    )
    r_lo = _run(
        "MixedModelsGLMM",
        larks,
        {
            "dependent": "MWCount",
            "fixedVariables": ["Chronotype", "TimeOfDay", "Sleep"],
            "randomVariables": ["Subject"],
            "family": "poisson",
            "link": "log",
            "fixedEffects": [
                {"components": ["Chronotype"]},
                {"components": ["TimeOfDay"]},
                {"components": ["Chronotype", "TimeOfDay"]},
                {"components": ["Sleep"]},
            ],
            "randomEffects": [
                {
                    "value": "Subject",
                    "correlations": True,
                    "randomComponents": [{"value": "Intercept", "randomSlopes": True}],
                }
            ],
            "marginalMeansTerms": [{"variable": ["Chronotype"]}, {"variable": ["TimeOfDay"]}],
            "marginalMeansContrast": True,
            "marginalMeansPAdjustment": "none",
            "contrasts": [
                {"name": "Contrast 1", "isContrast": True, "values": [-1, 0, 0, 1, 0, 0]},
                {"name": "Contrast 2", "isContrast": True, "values": [0, -1, 0, 0, 1, 0]},
                {"name": "Contrast 3", "isContrast": True, "values": [0, 0, -1, 0, 0, 1]},
                {"name": "Contrast 4", "isContrast": True, "values": [0, -1, 1, 0, -1, 1]},
                {"name": "Contrast 5", "isContrast": True, "values": [-1, 0, 1, -1, 0, 1]},
                {"name": "Contrast 6", "isContrast": True, "values": [1, -1, 0, -1, 1, 0]},
                {"name": "Contrast 7", "isContrast": True, "values": [1, 0, -1, -1, 0, 1]},
            ],
        },
    )
    jt.assert_valid_document(r_lo.document)
    jt.assert_no_leaked_tokens(r_lo.document)

    emm_tbl = r_lo.table("marginal_means")
    ck_chrono = next(c.key for c in emm_tbl.columns if c.label == "Chronotype")
    ck_tod = next(c.key for c in emm_tbl.columns if c.label == "TimeOfDay")
    emm_rows = emm_tbl.rows
    assert [(r[ck_chrono], r[ck_tod]) for r in emm_rows] == [
        ("Morning", "Morning"),
        ("Intermediate", "Morning"),
        ("Evening", "Morning"),
        ("Morning", "Evening"),
        ("Intermediate", "Evening"),
        ("Evening", "Evening"),
    ]
    snap_emm = [14.04909, 17.85596, 23.01308, 19.69915, 17.39728, 19.88871]
    for g, w in zip(emm_rows, snap_emm):
        assert math.isclose(g["estimate"], w, rel_tol=5e-4)

    con_rows = r_lo.table("contrasts_means").rows
    snap_con = [5.65006, -0.45868, -3.12437, 7.64856, 9.15356, -6.10875, -8.77443]
    for g, w in zip(con_rows, snap_con):
        assert g["df"] == "Inf"
        assert math.isclose(g["estimate"], w, abs_tol=1e-2)

    dbg = _load_fixture_csv("debug.csv").with_columns(pl.col("contBinom").cast(pl.Utf8))
    r_g2 = _run(
        "MixedModelsGLMM",
        dbg,
        {
            "dependent": "contBinom",
            "fixedVariables": ["contNormal", "facGender"],
            "randomVariables": ["facFive"],
            "family": "bernoulli",
            "link": "probit",
            "fixedEffects": [
                {"components": ["contNormal"]},
                {"components": ["facGender"]},
                {"components": ["contNormal", "facGender"]},
            ],
            "randomEffects": [
                {
                    "value": "facFive",
                    "correlations": True,
                    "randomComponents": [{"value": "Intercept", "randomSlopes": True}],
                }
            ],
            "marginalMeansTerms": [{"variable": ["contNormal"]}, {"variable": ["facGender"]}],
            "marginalMeansResponse": False,
            "marginalMeansComparison": True,
            "marginalMeansContrast": True,
            "marginalMeansSd": 1.11,
            "contrasts": [
                {"name": "Contrast 1", "isContrast": True, "values": [1, -1, 0, 0, 0, 0]},
                {"name": "Contrast 2", "isContrast": True, "values": [0, 1, -1, 0, 0, 0]},
            ],
        },
    )
    jt.assert_valid_document(r_g2.document)
    g2_emm_tbl = r_g2.table("marginal_means")
    ck_gender = next(c.key for c in g2_emm_tbl.columns if c.label == "facGender")
    assert [r[ck_gender] for r in g2_emm_tbl.rows] == ["f", "f", "f", "m", "m", "m"]
    assert math.isclose(r_g2.table("contrasts_means").rows[0]["estimate"], 0.2518756, abs_tol=1e-4)
    assert r_g2.table("contrasts_means").rows[0]["df"] == "Inf"


def test_lmm_type3_treatment_missing_cell_mgs_and_invariance() -> None:
    dbg = _load_fixture_csv("debug.csv")

    r_trt = _run(
        "MixedModelsLMM",
        dbg,
        {
            "dependent": "contNormal",
            "fixedVariables": ["facGender", "facExperim"],
            "randomVariables": ["facFive"],
            "fixedEffects": [
                {"components": ["facGender"]},
                {"components": ["facExperim"]},
                {"components": ["facGender", "facExperim"]},
            ],
            "randomEffects": [
                {
                    "value": "facFive",
                    "correlations": True,
                    "randomComponents": [{"value": "Intercept", "randomSlopes": True}],
                }
            ],
            "factorContrast": "treatment",
            "type": "3",
            "testMethod": "satterthwaite",
        },
    )
    jt.assert_valid_document(r_trt.document)
    an_trt = r_trt.table("anova_summary").rows
    assert math.isclose(an_trt[0]["stat"], 4.8337, abs_tol=1e-3)
    assert math.isclose(an_trt[0]["pval"], 0.03034, abs_tol=5e-4)
    assert math.isclose(an_trt[1]["stat"], 0.0000, abs_tol=1e-3)

    # Missing cell (m, experimental): left-to-right MGS must keep facGender & drop interaction cleanly
    deb_miss = dbg.filter(~((pl.col("facGender") == "m") & (pl.col("facExperim") == "experimental")))
    r_miss = _run(
        "MixedModelsLMM",
        deb_miss,
        {
            "dependent": "contNormal",
            "fixedVariables": ["facGender", "facExperim"],
            "randomVariables": ["facFive"],
            "fixedEffects": [
                {"components": ["facGender"]},
                {"components": ["facExperim"]},
                {"components": ["facGender", "facExperim"]},
            ],
            "randomEffects": [
                {
                    "value": "facFive",
                    "correlations": True,
                    "randomComponents": [{"value": "Intercept", "randomSlopes": True}],
                }
            ],
            "factorContrast": "sum",
            "type": "3",
            "testMethod": "satterthwaite",
        },
    )
    jt.assert_valid_document(r_miss.document)
    an_miss = r_miss.table("anova_summary").rows
    assert len(an_miss) == 3
    assert an_miss[0]["effect"] == "facGender"
    assert an_miss[0]["df"] == "1, 68.00"
    assert math.isclose(an_miss[0]["stat"], 3.71955, abs_tol=1e-3)
    assert an_miss[1]["effect"] == "facExperim"
    assert math.isclose(an_miss[1]["stat"], 0.21524, abs_tol=1e-3)
    assert an_miss[2]["df"] == "0, NA"
    assert an_miss[2]["stat"] == "NaN"

    # Unbalanced missing-cell 3x2: Type III sum vs treatment must match identically
    rng = np.random.default_rng(7)
    rows_3x2 = []
    for i in range(90):
        a = ["1", "2", "3"][i % 3]
        b = ["X", "Y"][(i // 3) % 2]
        if a == "3" and b == "Y":
            continue
        rows_3x2.append(
            {
                "A": a,
                "B": b,
                "G": f"G{i % 10}",
                "y": float(rng.normal() + (1.0 if a == "2" else 0.0) + (0.5 if b == "Y" else 0.0)),
            }
        )
    df_3x2 = pl.DataFrame(rows_3x2)
    res_pair = []
    for fc in ("sum", "treatment"):
        res_pair.append(
            _run(
                "MixedModelsLMM",
                df_3x2,
                {
                    "dependent": "y",
                    "fixedVariables": ["A", "B"],
                    "randomVariables": ["G"],
                    "fixedEffects": [{"components": ["A"]}, {"components": ["B"]}, {"components": ["A", "B"]}],
                    "randomEffects": [
                        {
                            "value": "G",
                            "correlations": True,
                            "randomComponents": [{"value": "Intercept", "randomSlopes": True}],
                        }
                    ],
                    "factorContrast": fc,
                    "type": "3",
                    "testMethod": "satterthwaite",
                },
            ).table("anova_summary").rows
        )
    for r_s, r_t in zip(res_pair[0], res_pair[1]):
        assert r_s["df"] == r_t["df"]
        assert math.isclose(r_s["stat"], r_t["stat"], rel_tol=1e-5)


def test_lmm_type2_debmiss30_and_lmm_t3_lrt_fe_plot_ci() -> None:
    dbg = _load_fixture_csv("debug.csv")

    # LMM t5: Type II Satterthwaite debMiss30 (matches afex/lmerTest full-model containment)
    r_t5 = _run(
        "MixedModelsLMM",
        dbg,
        {
            "dependent": "contNormal",
            "fixedVariables": ["facGender", "debMiss30"],
            "randomVariables": ["facFive"],
            "fixedEffects": [
                {"components": ["facGender"]},
                {"components": ["debMiss30"]},
                {"components": ["facGender", "debMiss30"]},
            ],
            "randomEffects": [
                {
                    "value": "facFive",
                    "correlations": True,
                    "randomComponents": [{"value": "Intercept", "randomSlopes": True}],
                }
            ],
            "type": "2",
            "testMethod": "satterthwaite",
        },
    )
    jt.assert_valid_document(r_t5.document)
    an_t5 = r_t5.table("anova_summary").rows
    assert an_t5[0]["df"] == "1, 64.20"
    assert math.isclose(an_t5[0]["stat"], 1.331217, abs_tol=1e-4)
    assert math.isclose(an_t5[0]["pval"], 0.252866, abs_tol=1e-4)
    assert an_t5[1]["df"] == "1, 65.18"
    assert math.isclose(an_t5[1]["stat"], 1.678909, abs_tol=1e-4)
    assert an_t5[2]["df"] == "1, 62.40"
    assert math.isclose(an_t5[2]["stat"], 1.071082, abs_tol=1e-4)

    # LMM t3: Type II + LRT + interceptTest=True + plotCiType='model'
    r_t3 = _run(
        "MixedModelsLMM",
        dbg.with_columns(pl.col("contBinom").cast(pl.Utf8)),
        {
            "dependent": "contNormal",
            "fixedVariables": ["facGender"],
            "randomVariables": ["contBinom", "facFive"],
            "fixedEffects": [{"components": ["facGender"]}],
            "randomEffects": [
                {
                    "value": "contBinom",
                    "correlations": True,
                    "randomComponents": [
                        {"value": "facGender", "randomSlopes": True},
                        {"value": "Intercept", "randomSlopes": True},
                    ],
                },
                {
                    "value": "facFive",
                    "correlations": True,
                    "randomComponents": [
                        {"value": "facGender", "randomSlopes": True},
                        {"value": "Intercept", "randomSlopes": True},
                    ],
                },
            ],
            "type": "2",
            "testMethod": "likelihoodRatioTest",
            "interceptTest": True,
            "fixedEffectEstimate": True,
            "plotHorizontalAxis": ["facGender"],
            "plotBackgroundData": ["contBinom", "facFive"],
            "plotCiType": "model",
            "plotEstimatesTable": True,
        },
    )
    jt.assert_valid_document(r_t3.document)
    an_t3 = r_t3.table("anova_summary").rows
    assert len(an_t3) == 1
    assert an_t3[0]["effect"] == "facGender"
    assert math.isclose(an_t3[0]["stat"], 2.88755, abs_tol=5e-3)

    fe_t3 = r_t3.table("fixed_effects").rows
    assert math.isclose(fe_t3[0]["df"], 10.7325, abs_tol=5e-3)
    assert math.isclose(fe_t3[1]["df"], 7.3339, abs_tol=5e-3)

    est_t3 = r_t3.table("plots/estimates_table").rows
    assert math.isclose(est_t3[0]["mean"], -0.421706, abs_tol=1e-4)
    # KR CIs are much wider than asymptotic [-0.704, -0.139]
    assert est_t3[0]["lowerCI"] < -2.0
    assert est_t3[0]["upperCI"] > 1.2


def test_lmm_uncorrelated_split_ve_tables_trends_and_pr339() -> None:
    dbg = _load_fixture_csv("debug.csv").with_columns(pl.col("contBinom").cast(pl.Utf8))
    re_comps = [
        {"value": "contGamma", "randomSlopes": True},
        {"value": "contBinom", "randomSlopes": True},
        {"value": "facExperim", "randomSlopes": True},
        {"value": "facGender", "randomSlopes": True},
        {"value": "Intercept", "randomSlopes": True},
    ]
    fe = [
        {"components": ["contGamma"]},
        {"components": ["contBinom"]},
        {"components": ["facExperim"]},
        {"components": ["facGender"]},
        {"components": ["contGamma", "contBinom"]},
        {"components": ["contGamma", "facExperim"]},
        {"components": ["contBinom", "facExperim"]},
        {"components": ["contGamma", "facGender"]},
        {"components": ["contBinom", "facGender"]},
        {"components": ["facExperim", "facGender"]},
        {"components": ["contGamma", "contBinom", "facExperim"]},
        {"components": ["contGamma", "contBinom", "facGender"]},
        {"components": ["contGamma", "facExperim", "facGender"]},
        {"components": ["contBinom", "facExperim", "facGender"]},
        {"components": ["contGamma", "contBinom", "facExperim", "facGender"]},
    ]
    r_l2 = _run(
        "MixedModelsLMM",
        dbg,
        {
            "dependent": "contNormal",
            "fixedVariables": ["contGamma", "contBinom", "facExperim", "facGender"],
            "randomVariables": ["facFive"],
            "fixedEffects": fe,
            "randomEffects": [{"value": "facFive", "correlations": False, "randomComponents": re_comps}],
            "type": "3",
            "testMethod": "kenwardRoger",
            "fixedEffectEstimate": True,
            "varianceCorrelationEstimate": True,
            "trendsTrendVariable": "contGamma",
            "trendsVariables": ["facExperim", "facGender"],
            "trendsDf": "kenwardRoger",
            "trendsContrast": True,
            "trendsContrasts": [{"name": "Contrast 1", "isContrast": True, "values": [-1, 0, 1, 0]}],
        },
    )
    jt.assert_valid_document(r_l2.document)
    jt.assert_no_leaked_tokens(r_l2.document)
    assert [r_l2.table(f"variance_components/ve_{i}").title for i in range(1, 6)] == [
        "facFive: Variance Estimates",
        "facFive.1: Variance Estimates",
        "facFive.2: Variance Estimates",
        "facFive.3: Variance Estimates",
        "facFive.4: Variance Estimates",
    ]
    assert not any(nid.startswith("variance_components/ce_") for nid in r_l2.node_ids)
    tr_tbl = r_l2.table("trends")
    ck_exp = next(c.key for c in tr_tbl.columns if c.label == "facExperim")
    ck_gen = next(c.key for c in tr_tbl.columns if c.label == "facGender")
    assert [(r[ck_exp], r[ck_gen]) for r in tr_tbl.rows] == [
        ("control", "f"),
        ("experimental", "f"),
        ("control", "m"),
        ("experimental", "m"),
    ]
    assert math.isclose(r_l2.table("contrasts_trends").rows[0]["estimate"], -0.52924, abs_tol=2e-3)

    # PR #339: includeIntercept=False, correlations=False with factor random slope -> k indicator columns
    r_pr = _run(
        "MixedModelsLMM",
        dbg,
        {
            "dependent": "contNormal",
            "fixedVariables": ["facGender"],
            "randomVariables": ["facFive"],
            "fixedEffects": [{"components": ["facGender"]}],
            "randomEffects": [
                {
                    "value": "facFive",
                    "correlations": False,
                    "randomComponents": [{"value": "facGender", "randomSlopes": True}],
                }
            ],
            "varianceCorrelationEstimate": True,
        },
    )
    jt.assert_valid_document(r_pr.document)
    jt.assert_no_leaked_tokens(r_pr.document)
    v1 = r_pr.table("variance_components/ve_1").rows[0]
    v2 = r_pr.table("variance_components/ve_2").rows[0]
    assert v1["variable"] == "facGender (f)"
    assert v2["variable"] == "facGender (m)"
    assert math.isclose(v1["std"], 0.0, abs_tol=1e-4)
    assert math.isclose(v2["std"], 0.2794, abs_tol=2e-3)


def test_glmm_laplace_saddle_escape_varcorr_and_link_comparison(tmp_path: Path) -> None:
    # 1. Bernoulli seed=3 theta=0 saddle escape via Powell + L-BFGS-B
    rng = np.random.default_rng(3)
    n_id, n_rep = 10, 10
    n = n_id * n_rep
    ids = np.repeat(np.arange(1, n_id + 1), n_rep)
    trt = np.tile(["T1", "T2"], n // 2)
    x = rng.normal(0, 1, n)
    u_re = rng.normal(0, 0.45, n_id)[ids - 1]
    eta = -0.2 + 0.5 * (trt == "T2") + 0.6 * x + u_re
    yb = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-eta))).astype(np.float64)
    df_b = pl.DataFrame({"id": [str(i) for i in ids], "trt": trt, "x": x, "yb": [str(int(v)) for v in yb]})
    r_b = _run(
        "MixedModelsGLMM",
        df_b,
        {
            "dependent": "yb",
            "fixedVariables": ["trt", "x"],
            "randomVariables": ["id"],
            "family": "bernoulli",
            "link": "logit",
            "fixedEffects": [{"components": ["trt"]}, {"components": ["x"]}, {"components": ["trt", "x"]}],
            "randomEffects": [
                {
                    "value": "id",
                    "correlations": True,
                    "randomComponents": [{"value": "Intercept", "randomSlopes": True}],
                }
            ],
            "varianceCorrelationEstimate": True,
            "modelSummary": True,
            "marginalMeansTerms": ["trt"],
            "marginalMeansResponse": True,
            "marginalMeansComparison": True,
            "marginalMeansComparisonWith": 0.6,
        },
    )
    jt.assert_valid_document(r_b.document)
    vc_b = r_b.table("variance_components/ve_1").rows[0]["std"]
    assert 0.25 < vc_b < 0.55, f"Expected interior MLE escaping theta=0 saddle (~0.35), got {vc_b}"
    fs_b = r_b.table("fit_summary/fit_statistics").rows[0]
    assert -2.0 * fs_b["loglik"] < 125.3, (
        f"Expected Laplace -2*loglik strictly below theta=0 saddle (125.51), got {-2.0 * fs_b['loglik']}"
    )

    # Verify link-scale marginalMeansComparison when marginalMeansResponse=True
    for row in r_b.table("marginal_means").rows:
        mu = row["estimate"]
        eta_val = math.log(mu / (1.0 - mu))
        # stat sign must match sign(eta_val - 0.6), NOT sign(mu - 0.6)
        if (eta_val - 0.6) < -0.05 and (mu - 0.6) < -0.05:
            assert row["stat"] < 0
        # Test exact link-scale SE identity: se_eta = se_mu / (mu*(1-mu))
        se_eta = row["se"] / (mu * (1.0 - mu))
        assert math.isclose(row["stat"], (eta_val - 0.6) / se_eta, rel_tol=1e-6)

    # 2. _data_loglik includes +2 in AIC (-1 in ll) & drsum/n dispersion for continuous families
    mu_t = np.full(50, 2.0)
    y_t = np.linspace(1.0, 3.0, 50)
    w_t = np.ones(50)
    drsum = 20.0
    ll_g, sd_g = _data_loglik("gaussian", y_t, mu_t, w_t, drsum, 0.0)
    assert math.isclose(sd_g, math.sqrt(drsum / 50.0), rel_tol=1e-12)
    assert math.isclose(-2.0 * ll_g, 50 * (math.log(2.0 * math.pi * (drsum / 50.0)) + 1.0) + 2.0, rel_tol=1e-12)

    # 3. Gamma(log) VarCorr useSc=FALSE (std == theta, unscaled by disp) + Gaussian(identity) deviance == -2*ll
    y_pos = np.exp(1.0 + 0.3 * (trt == "T2") + rng.normal(0, 0.3, n_id)[ids - 1] + rng.normal(0, 0.25, n))
    df_p = pl.DataFrame({"id": [str(i) for i in ids], "trt": trt, "x": x, "y": y_pos})
    ds_p = jt.make_dataset(df_p, tmp_path / "glmm_fams.arrow")
    opts_gam = MixedModelsGLMMOptions(
        dependent="y",
        fixedVariables=["trt", "x"],
        randomVariables=["id"],
        family="gamma",
        link="log",
        fixedEffects=[{"components": ["trt"]}, {"components": ["x"]}],
        randomEffects=[{"value": "id", "correlations": True, "randomComponents": [{"value": "Intercept", "randomSlopes": True}]}],
    )
    prep_g = prepare_mixed_data(ds_p, opts_gam, kind="GLMM")
    des_g = build_fixed_design_matrix(prep_g, "sum")
    blk_g = build_random_blocks(prep_g, "sum")
    fit_gam = fit_glmm(des_g.X, prep_g.y, prep_g.trials, des_g.col_names, blk_g, family="gamma", link="log")
    assert math.isclose(fit_gam.var_corr[0]["std_devs"][0], abs(float(fit_gam.theta[0])), rel_tol=1e-10)

    r_gid = _run(
        "MixedModelsGLMM",
        df_p,
        {
            "dependent": "y",
            "fixedVariables": ["trt"],
            "randomVariables": ["id"],
            "family": "gaussian",
            "link": "identity",
            "fixedEffects": [{"components": ["trt"]}],
            "randomEffects": [
                {
                    "value": "id",
                    "correlations": True,
                    "randomComponents": [{"value": "Intercept", "randomSlopes": True}],
                }
            ],
            "type": "2",
            "interceptTest": True,
            "modelSummary": True,
        },
    )
    jt.assert_valid_document(r_gid.document)
    assert len(r_gid.table("anova_summary").rows) == 1  # Type II suppresses Intercept
    fs_gid = r_gid.table("fit_summary/fit_statistics").rows[0]
    assert math.isclose(fs_gid["deviance"], -2.0 * fs_gid["loglik"], rel_tol=1e-10)


def test_bayesian_loo_outlier_stanova_vehtari_ess_res_and_numeric_re() -> None:
    rng = np.random.default_rng(7)

    # 1. Outlier BLMM LOO Pareto k warning
    d_out = pl.DataFrame(
        {
            "id": [(i % 8) + 1 for i in range(40)],
            "x": rng.normal(0, 1, 40),
            "y": np.array([25.0] + rng.normal(0, 1, 39).tolist()),
        }
    )
    r_out = _run(
        "MixedModelsBLMM",
        d_out,
        {
            "dependent": "y",
            "fixedVariables": ["x"],
            "randomVariables": ["id"],
            "fixedEffects": [{"components": ["x"]}],
            "randomEffects": [
                {
                    "value": "id",
                    "correlations": True,
                    "randomComponents": [{"value": "Intercept", "randomSlopes": True}],
                }
            ],
            "modelSummary": True,
            "mcmcBurnin": 150,
            "mcmcSamples": 300,
            "mcmcChains": 2,
            "setSeed": True,
            "seed": 1,
        },
    )
    fit_fns = [fn.text for fn in (r_out.table("fit_summary/fit_statistics").footnotes or [])]
    assert any("Pareto k > 0.7" in txt for txt in fit_fns)

    # 2. cont*cont 3-row stanova + factor*cont un-subtracted stanova + numeric id 1..10 ordering
    d_cc = pl.DataFrame(
        {
            "id": [(i % 10) + 1 for i in range(80)],
            "trt": ["T1" if i % 2 == 0 else "T2" for i in range(80)],
            "x1": rng.normal(0, 1, 80),
            "x2": rng.normal(0, 1, 80),
            "y": rng.normal(0, 1, 80),
            "y_pos": np.exp(rng.normal(0, 0.3, 80)),
        }
    )
    r_cc = _run(
        "MixedModelsBLMM",
        d_cc,
        {
            "dependent": "y",
            "fixedVariables": ["x1", "x2"],
            "randomVariables": ["id"],
            "fixedEffects": [{"components": ["x1"]}, {"components": ["x2"]}, {"components": ["x1", "x2"]}],
            "randomEffects": [
                {
                    "value": "id",
                    "correlations": True,
                    "randomComponents": [{"value": "Intercept", "randomSlopes": True}],
                }
            ],
            "estimateType": "deviation",
            "randomEffectEstimate": True,
            "mcmcBurnin": 100,
            "mcmcSamples": 200,
            "mcmcChains": 2,
            "setSeed": True,
            "seed": 2,
        },
    )
    jt.assert_valid_document(r_cc.document)
    jt.assert_no_leaked_tokens(r_cc.document)
    t4_cc = r_cc.table("stanova/term_4")
    assert t4_cc.title == "x1 \u273B x2 (differences from intercept)"
    assert len(t4_cc.rows) == 3
    assert all(str(r["level"]).startswith("x2=") for r in t4_cc.rows)
    assert [r["level"] for r in r_cc.table("random_effects/re_1").rows] == [str(k) for k in range(1, 11)]

    # factor * continuous with estimateType='deviation'
    r_fc = _run(
        "MixedModelsBLMM",
        d_cc,
        {
            "dependent": "y",
            "fixedVariables": ["trt", "x1"],
            "randomVariables": ["id"],
            "fixedEffects": [{"components": ["trt"]}, {"components": ["x1"]}, {"components": ["trt", "x1"]}],
            "randomEffects": [
                {
                    "value": "id",
                    "correlations": True,
                    "randomComponents": [{"value": "Intercept", "randomSlopes": True}],
                }
            ],
            "estimateType": "deviation",
            "mcmcBurnin": 100,
            "mcmcSamples": 200,
            "mcmcChains": 2,
            "setSeed": True,
            "seed": 2,
        },
    )
    t4_fc = r_fc.table("stanova/term_4")
    assert t4_fc.title == "trt \u273B x1 (differences from intercept)"
    assert len(t4_fc.rows) == 2

    # 3. Vehtari Geyer initial positive sequence starting at t=0 gives ESS > total_draws on antithetic draws
    chains_anti = np.zeros((2, 150))
    for ch in range(2):
        z = rng.normal(0, 1, 150)
        for t in range(1, 150):
            z[t] = -0.35 * z[t - 1] + math.sqrt(1.0 - 0.35**2) * z[t]
        chains_anti[ch] = z
    _, ess_anti = _vehtari_rhat_bulk_ess(chains_anti)
    assert ess_anti > 300.0

    # 4. BGLMM non-Gaussian residual table (std=1, var=1) + Gaussian(log)
    for fam, lnk, dep in [("gamma", "log", "y_pos"), ("gaussian", "log", "y_pos")]:
        r_bg = _run(
            "MixedModelsBGLMM",
            d_cc,
            {
                "dependent": dep,
                "fixedVariables": ["trt"],
                "randomVariables": ["id"],
                "family": fam,
                "link": lnk,
                "fixedEffects": [{"components": ["trt"]}],
                "randomEffects": [
                    {
                        "value": "id",
                        "correlations": True,
                        "randomComponents": [{"value": "Intercept", "randomSlopes": True}],
                    }
                ],
                "varianceCorrelationEstimate": True,
                "mcmcBurnin": 80,
                "mcmcSamples": 160,
                "mcmcChains": 2,
                "setSeed": True,
                "seed": 2,
            },
        )
        jt.assert_valid_document(r_bg.document)
        assert "variance_components/residual" in r_bg.node_ids
        if fam == "gamma":
            res_row = r_bg.table("variance_components/residual").rows[0]
            assert res_row == {"std": 1.0, "var": 1.0}


def test_effects_plot_within_guard_and_global_morey() -> None:
    rng = np.random.default_rng(11)

    # Pure between-subjects design (multiple obs per id, but 1 cell per id) -> ValueError
    d_btw = pl.DataFrame(
        {
            "id": [f"S{i // 2}" for i in range(40)],
            "grp": ["A"] * 20 + ["B"] * 20,
            "y": np.linspace(8.0, 12.0, 40) + rng.normal(0, 0.2, 40),
        }
    )
    with pytest.raises(ValueError, match="within-subject factors present"):
        _run(
            "MixedModelsLMM",
            d_btw,
            {
                "dependent": "y",
                "fixedVariables": ["grp"],
                "randomVariables": ["id"],
                "fixedEffects": [{"components": ["grp"]}],
                "randomEffects": [
                    {
                        "value": "id",
                        "correlations": True,
                        "randomComponents": [{"value": "Intercept", "randomSlopes": True}],
                    }
                ],
                "plotHorizontalAxis": ["grp"],
                "plotBackgroundData": ["id"],
                "plotCiType": "within",
                "plotEstimatesTable": True,
            },
        )

    # Crossed 2x2x2 design with panel: global Morey over 8 cells (sqrt(8/7)), NOT per-panel (sqrt(4/3))
    rows_c = []
    for s in range(12):
        s_eff = float(rng.normal(0, 2.0))
        for p in ("P1", "P2"):
            for tr in ("T1", "T2"):
                for xv in ("X1", "X2"):
                    rows_c.append(
                        {
                            "id": f"S{s}",
                            "P": p,
                            "T": tr,
                            "X": xv,
                            "y": 10.0 + s_eff + (1.0 if xv == "X2" else 0.0) + float(rng.normal(0, 0.3)),
                        }
                    )
    df_c = pl.DataFrame(rows_c)
    r_w = _run(
        "MixedModelsLMM",
        df_c,
        {
            "dependent": "y",
            "fixedVariables": ["X", "T", "P"],
            "randomVariables": ["id"],
            "fixedEffects": [{"components": ["X"]}, {"components": ["T"]}, {"components": ["P"]}],
            "randomEffects": [
                {
                    "value": "id",
                    "correlations": True,
                    "randomComponents": [{"value": "Intercept", "randomSlopes": True}],
                }
            ],
            "plotHorizontalAxis": ["X"],
            "plotSeparateLines": ["T"],
            "plotSeparatePlots": ["P"],
            "plotBackgroundData": ["id"],
            "plotCiType": "within",
            "plotEstimatesTable": True,
        },
    )
    jt.assert_valid_document(r_w.document)
    est = r_w.table("plots/estimates_table").rows
    assert len(est) == 8
    # Verify X varies fastest inside (P, T)
    assert [(r["x_col"], r["t_col"], r["p_col"]) for r in est[:4]] == [
        ("X1", "T1", "P1"),
        ("X2", "T1", "P1"),
        ("X1", "T2", "P1"),
        ("X2", "T2", "P1"),
    ]
    # Compute exact analytical global Cousineau-Morey half-width for row 0
    grand_m = float(df_c["y"].mean())
    subj_m = df_c.group_by("id").agg(pl.col("y").mean().alias("sm"))
    adj = df_c.join(subj_m, on="id").with_columns((pl.col("y") - pl.col("sm") + grand_m).alias("ya"))
    sub0 = adj.filter((pl.col("X") == "X1") & (pl.col("T") == "T1") & (pl.col("P") == "P1"))["ya"].to_numpy()
    from scipy import stats as _st

    expected_hw = float(_st.t.ppf(0.975, df=11) * (np.std(sub0, ddof=1) * math.sqrt(8.0 / 7.0) / math.sqrt(12)))
    got_hw = 0.5 * (est[0]["upperCI"] - est[0]["lowerCI"])
    assert math.isclose(got_hw, expected_hw, rel_tol=1e-10)


def test_real_qml_wrapped_random_effects_and_categorical_float_cast(tmp_path: Path) -> None:
    """Replay the exact Qt QML ComponentsList envelope shape (`value: {types, value: [...]}`) on D11 data."""
    import jasp

    dbg = _load_fixture_csv("debug.csv")
    # Also simulate integer-inferred ordinal/categorical numeric column without Scale view
    dbg_mixed = dbg.with_columns(pl.col("contExpon").cast(pl.Utf8).cast(pl.Categorical))
    enc_ds, d2t = jt.make_encoded_dataset(dbg_mixed, tmp_path / "qml_re")

    real_qml_opts = {
        "dependent": {"types": ["nominal"], "value": d2t["contBinom"]},
        "fixedVariables": {
            "types": ["scale", "scale"],
            "value": [d2t["contNormal"], d2t["contExpon"]],
        },
        "randomVariables": {
            "types": ["nominal", "nominal"],
            "value": [d2t["facGender"], d2t["facExperim"]],
        },
        "fixedEffects": {
            "optionKey": "components",
            "types": ["scale", "scale"],
            "value": [
                {"components": [d2t["contNormal"]]},
                {"components": [d2t["contExpon"]]},
            ],
        },
        "randomEffects": [
            {
                "correlations": True,
                "randomComponents": {
                    "optionKey": "value",
                    "types": ["unknown", "scale", "scale"],
                    "value": [
                        {"randomSlopes": True, "value": ["Intercept"]},
                        {"randomSlopes": True, "value": [d2t["contNormal"]]},
                        {"randomSlopes": True, "value": [d2t["contExpon"]]},
                    ],
                },
                "value": {"types": ["nominal"], "value": [d2t["facGender"]]},
            },
            {
                "correlations": True,
                "randomComponents": {
                    "optionKey": "value",
                    "types": ["unknown", "scale", "scale"],
                    "value": [
                        {"randomSlopes": True, "value": ["Intercept"]},
                        {"randomSlopes": True, "value": [d2t["contNormal"]]},
                        {"randomSlopes": True, "value": [d2t["contExpon"]]},
                    ],
                },
                "value": {"types": ["nominal"], "value": [d2t["facExperim"]]},
            },
        ],
        "family": "bernoulli",
        "link": "logit",
        "includeIntercept": True,
        "mcmcSamples": 300,
        "mcmcBurnin": 150,
        "mcmcChains": 2,
        "setSeed": True,
        "seed": 1,
    }
    r_bglmm = jt.run(
        jasp_mixed_models.MODULE.analyses["MixedModelsBGLMM"],
        enc_ds,
        real_qml_opts,
    )
    jt.assert_valid_document(r_bglmm.document)
    jt.assert_no_leaked_tokens(r_bglmm.document)
    assert r_bglmm.document.status == "complete"
    assert len(r_bglmm.table("stanova/term_1").rows) >= 1
    assert "stanova/term_3" in r_bglmm.node_ids

    # Same real Qt QML shape on Linear Mixed Models (ordinal Categorical continuous fixed var)
    lmm_opts = {
        **real_qml_opts,
        "dependent": {"types": ["scale"], "value": d2t["contNormal"]},
        "fixedVariables": {"types": ["scale"], "value": [d2t["contExpon"]]},
        "fixedEffects": {
            "optionKey": "components",
            "types": ["scale"],
            "value": [{"components": [d2t["contExpon"]]}],
        },
        "randomEffects": [
            {
                "correlations": True,
                "randomComponents": {
                    "optionKey": "value",
                    "types": ["unknown", "scale"],
                    "value": [
                        {"randomSlopes": True, "value": ["Intercept"]},
                        {"randomSlopes": True, "value": [d2t["contExpon"]]},
                    ],
                },
                "value": {"types": ["nominal"], "value": [d2t["facGender"]]},
            }
        ],
        "randomVariables": {"types": ["nominal"], "value": [d2t["facGender"]]},
    }
    r_lmm = jt.run(jasp_mixed_models.MODULE.analyses["MixedModelsLMM"], enc_ds, lmm_opts)
    jt.assert_valid_document(r_lmm.document)
    jt.assert_no_leaked_tokens(r_lmm.document)
    assert len(r_lmm.table("anova_summary").rows) >= 1


def test_wave1c_3way_remediation_regressions() -> None:
    """Regression guard for MM-Py-P0-1..5, MM-Py-P1-1..4, and MM-Shared-P1-1."""
    rng = np.random.default_rng(1234)

    # 1. MM-Py-P0-1: Non-alphabetical pl.Enum order ('Zebra' < 'Alpha') must NOT invert BLMM/BGLMM signs
    n_grp = 8
    rows_e: list[dict[str, Any]] = []
    for g in range(n_grp):
        g_eff = float(rng.normal(0.0, 0.8))
        for arm in ("Zebra", "Alpha"):
            for rep in range(3):
                # True mean: Zebra ≈ 10, Alpha ≈ 20
                mu_y = (10.0 if arm == "Zebra" else 20.0) + g_eff
                rows_e.append(
                    {
                        "grp": f"G{g + 1}",
                        "arm": arm,
                        "y": float(mu_y + rng.normal(0.0, 0.7)),
                        "y_bin": int(1 if (arm == "Alpha") else (1 if rep == 0 else 0)),
                    }
                )
    df_enum = pl.DataFrame(rows_e).with_columns(
        pl.col("arm").cast(pl.Enum(["Zebra", "Alpha"])),
        pl.col("grp").cast(pl.Categorical),
    )
    r_blmm = _run(
        "MixedModelsBLMM",
        df_enum,
        {
            "dependent": "y",
            "fixedVariables": ["arm"],
            "randomVariables": ["grp"],
            "fixedEffects": [{"components": ["arm"]}],
            "randomEffects": [
                {
                    "value": "grp",
                    "correlations": True,
                    "randomComponents": [{"value": "Intercept", "randomSlopes": True}],
                }
            ],
            "marginalMeansTerms": [{"variable": ["arm"]}],
            "mcmcBurnin": 100,
            "mcmcSamples": 200,
            "mcmcChains": 2,
            "setSeed": True,
            "seed": 11,
        },
    )
    blmm_tbl = r_blmm.table("marginal_means")
    ck_arm_b = next(c.key for c in blmm_tbl.columns if c.label == "arm")
    mm_by_arm = {r[ck_arm_b]: r["estimate"] for r in blmm_tbl.rows}
    assert mm_by_arm["Zebra"] < 13.0 and mm_by_arm["Alpha"] > 17.0

    r_bglmm = _run(
        "MixedModelsBGLMM",
        df_enum,
        {
            "dependent": "y_bin",
            "fixedVariables": ["arm"],
            "randomVariables": ["grp"],
            "family": "bernoulli",
            "link": "logit",
            "fixedEffects": [{"components": ["arm"]}],
            "randomEffects": [
                {
                    "value": "grp",
                    "correlations": True,
                    "randomComponents": [{"value": "Intercept", "randomSlopes": True}],
                }
            ],
            "marginalMeansTerms": [{"variable": ["arm"]}],
            "marginalMeansResponse": True,
            "mcmcBurnin": 100,
            "mcmcSamples": 200,
            "mcmcChains": 2,
            "setSeed": True,
            "seed": 11,
        },
    )
    bglmm_tbl = r_bglmm.table("marginal_means")
    ck_arm_bg = next(c.key for c in bglmm_tbl.columns if c.label == "arm")
    p_by_arm = {r[ck_arm_bg]: r["estimate"] for r in bglmm_tbl.rows}
    assert p_by_arm["Alpha"] > p_by_arm["Zebra"] + 0.3

    # 2. MM-Py-P0-3 & MM-Py-P1-3: Gamma GLMM uses pwrss/n dispersion & Poisson emits Residual Variance = 1.0
    rows_g: list[dict[str, Any]] = []
    for g in range(8):
        u_g = float(rng.normal(0.0, 0.25))
        for arm in ("A", "B"):
            for _ in range(4):
                eta = 3.2 + (0.2 if arm == "A" else -0.2) + u_g
                rows_g.append(
                    {
                        "grp": f"C{g + 1}",
                        "arm": arm,
                        "y_pos": float(np.exp(eta) * rng.gamma(shape=100.0, scale=0.01)),
                        "cnt": int(rng.poisson(np.exp(1.2 + (0.3 if arm == "A" else -0.3) + u_g))),
                    }
                )
    df_glmm = pl.DataFrame(rows_g)
    r_gam = _run(
        "MixedModelsGLMM",
        df_glmm,
        {
            "dependent": "y_pos",
            "fixedVariables": ["arm"],
            "randomVariables": ["grp"],
            "family": "gamma",
            "link": "log",
            "fixedEffects": [{"components": ["arm"]}],
            "randomEffects": [
                {
                    "value": "grp",
                    "correlations": True,
                    "randomComponents": [{"value": "Intercept", "randomSlopes": True}],
                }
            ],
            "varianceCorrelationEstimate": True,
        },
    )
    res_gam = r_gam.table("variance_components/residual").rows[0]
    assert res_gam["var"] > 0.0 and res_gam["std"] > 0.0

    r_pois = _run(
        "MixedModelsGLMM",
        df_glmm,
        {
            "dependent": "cnt",
            "fixedVariables": ["arm"],
            "randomVariables": ["grp"],
            "family": "poisson",
            "link": "log",
            "fixedEffects": [{"components": ["arm"]}],
            "randomEffects": [
                {
                    "value": "grp",
                    "correlations": True,
                    "randomComponents": [{"value": "Intercept", "randomSlopes": True}],
                }
            ],
            "varianceCorrelationEstimate": True,
        },
    )
    res_pois = r_pois.table("variance_components/residual").rows[0]
    assert math.isclose(res_pois["var"], 1.0, rel_tol=1e-12)
    assert math.isclose(res_pois["std"], 1.0, rel_tol=1e-12)

    # 3. MM-Py-P0-5: Unidentifiable LMM (n_obs <= n_RE) fails fast with display grouping factor name
    rows_u: list[dict[str, Any]] = []
    for s in range(12):
        for t in ("A", "B"):
            for rep in range(2):
                rows_u.append(
                    {
                        "subj_name": f"S{s}",
                        "cond": t,
                        "x1": float(rng.normal()),
                        "x2": float(rng.normal()),
                        "y": float(rng.normal()),
                    }
                )
    df_unid = pl.DataFrame(rows_u)
    with pytest.raises(ValueError, match="unidentifiable") as exc_info:
        _run(
            "MixedModelsLMM",
            df_unid,
            {
                "dependent": "y",
                "fixedVariables": ["cond", "x1", "x2"],
                "randomVariables": ["subj_name"],
                "fixedEffects": [
                    {"components": ["cond"]},
                    {"components": ["x1"]},
                    {"components": ["x2"]},
                    {"components": ["x1", "x2"]},
                ],
                "randomEffects": [
                    {
                        "value": "subj_name",
                        "correlations": True,
                        "randomComponents": [
                            {"value": "Intercept", "randomSlopes": True},
                            {"value": "cond", "randomSlopes": True},
                            {"value": "x1", "randomSlopes": True},
                            {"value": "x2", "randomSlopes": True},
                            {"value": "x1*x2", "randomSlopes": True},
                        ],
                    }
                ],
            },
        )
    assert "subj_name" in str(exc_info.value)

    # 4. MM-Shared-P1-1: plotCiType='none' uses model EMMs (NOT raw cell means)
    # Create unbalanced covariate-adjusted data where model EMM != raw mean
    rows_p: list[dict[str, Any]] = []
    for g in range(6):
        for arm in ("A", "B"):
            x_shift = 2.0 if arm == "A" else -2.0
            for rep in range(4):
                xv = float(x_shift + 0.5 * rep)
                rows_p.append(
                    {
                        "grp": f"G{g}",
                        "arm": arm,
                        "x": xv,
                        "y": float(10.0 + (2.0 if arm == "A" else -2.0) + 3.0 * xv + 0.2 * g + rng.normal(0.0, 0.2)),
                    }
                )
    df_plot = pl.DataFrame(rows_p)
    r_none = _run(
        "MixedModelsLMM",
        df_plot,
        {
            "dependent": "y",
            "fixedVariables": ["arm", "x"],
            "randomVariables": ["grp"],
            "fixedEffects": [{"components": ["arm"]}, {"components": ["x"]}],
            "randomEffects": [
                {
                    "value": "grp",
                    "correlations": True,
                    "randomComponents": [{"value": "Intercept", "randomSlopes": True}],
                }
            ],
            "marginalMeansTerms": [{"variable": ["arm"]}],
            "plotHorizontalAxis": [{"variable": ["arm"]}],
            "plotBackgroundData": ["grp"],
            "plotCiType": "none",
            "plotEstimatesTable": True,
        },
    )
    none_tbl = r_none.table("marginal_means")
    ck_arm_n = next(c.key for c in none_tbl.columns if c.label == "arm")
    emm_map = {r[ck_arm_n]: r["estimate"] for r in none_tbl.rows}
    plt_map = {r["x_col"]: r["mean"] for r in r_none.table("plots/estimates_table").rows}
    for k in ("A", "B"):
        assert math.isclose(plt_map[k], emm_map[k], rel_tol=1e-6)
        raw_mean = float(df_plot.filter(pl.col("arm") == k)["y"].mean())
        assert abs(plt_map[k] - raw_mean) > 2.0
