"""4-layer test suite for `jasp_mixed_models` (`jaspMixedModelsNeo`)."""

from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

import jasp
import jasp.dev as jdev
import jasp.testing as jt
import jasp_mixed_models
import jaspbayes_rs as jb

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
ORACLE_PATH = FIXTURES_DIR / "classic_mixed_models_oracle.json"


def _load_oracle() -> dict[str, Any]:
    return json.loads(ORACLE_PATH.read_text(encoding="utf-8"))["cases"]


def _load_csv(name: str) -> pl.DataFrame:
    return pl.read_csv(FIXTURES_DIR / name)


def _assert_close(got: Any, want: Any, *, tol: float = 1e-4, msg: str = "") -> None:
    g = float(got)
    w = float(want)
    assert math.isfinite(g) and math.isfinite(w), f"{msg}: non-finite got={g}, want={w}"
    diff = abs(g - w)
    scale = max(1.0, abs(w))
    assert diff <= tol * scale, f"{msg}: got={g}, want={w}, diff={diff}, tol*scale={tol * scale}"


def _assert_abs(got: Any, want: Any, *, abs_tol: float, msg: str = "") -> None:
    g = float(got)
    w = float(want)
    assert math.isfinite(g) and math.isfinite(w), f"{msg}: non-finite got={g}, want={w}"
    diff = abs(g - w)
    assert diff < abs_tol, f"{msg}: got={g}, want={w}, |diff|={diff} >= {abs_tol}"


# ── Layer 0: Manifest, QML Binding Parity, Discovery & Default Hints ─────────


def test_layer0_manifest_qml_and_default_hints() -> None:
    warnings = jt.assert_valid_module(jasp_mixed_models.MODULE, check_qml_options=True)
    assert warnings == [], f"Manifest/QML option mismatches: {warnings}"

    pkg_root = Path(__file__).resolve().parents[1]
    discovered = jdev.resolve_dev_modules(module_paths=[pkg_root])
    assert "jaspMixedModelsNeo" in discovered

    df = _load_csv("larks_and_owls.csv")
    for aname in ("MixedModelsLMM", "MixedModelsGLMM", "MixedModelsBLMM", "MixedModelsBGLMM"):
        fn = jasp_mixed_models.MODULE.analyses[aname]
        res = jt.run(fn, df, {})
        jt.assert_valid_document(res.document)
        jt.assert_no_leaked_tokens(res.document)
        assert "hint" in res.node_ids


# ── Layer 1: Classic R Oracle Parity & `jaspbayes_rs` Post-Hoc Parity ─────────


def test_layer1_classic_r_oracle_lmm_and_glmm() -> None:
    oracle = _load_oracle()

    # 1. LMM Satterthwaite
    c1 = oracle["lmm_satterthwaite"]
    r1 = jt.run(jasp_mixed_models.MODULE.analyses[c1["analysis"]], _load_csv(c1["dataset"]), c1["options"])
    jt.assert_valid_document(r1.document)
    jt.assert_no_leaked_tokens(r1.document)

    t1_anova = r1.table("anova_summary").rows
    e1_anova = c1["tables"]["anovaSummary"]["rows"]
    assert len(t1_anova) == len(e1_anova)
    for g, e in zip(t1_anova, e1_anova):
        assert g["df"] == e["df"]
        _assert_close(g["stat"], e["F"], tol=1e-4, msg=f"lmm_satt F {e['effect']}")
        _assert_close(g["pval"], e["p"], tol=1e-4, msg=f"lmm_satt p {e['effect']}")

    t1_fit = r1.table("fit_summary/fit_statistics").rows[0]
    t1_sz = r1.table("fit_summary/sample_sizes").rows[0]
    e1_fit = c1["tables"]["fitStatistics"]["rows"][0]
    _assert_close(t1_fit["devianceREML"], e1_fit["devianceREML"], tol=1e-5, msg="lmm_satt devREML")
    _assert_close(t1_fit["loglik"], e1_fit["loglik"], tol=1e-5, msg="lmm_satt loglik")
    _assert_close(t1_fit["aic"], e1_fit["aic"], tol=1e-5, msg="lmm_satt aic")
    _assert_close(t1_fit["bic"], e1_fit["bic"], tol=1e-5, msg="lmm_satt bic")
    _assert_close(t1_fit["df"], e1_fit["df"], tol=1e-12, msg="lmm_satt df")
    _assert_close(t1_sz["observations"], e1_fit["nobs"], tol=1e-12, msg="lmm_satt nobs")
    _assert_close(t1_sz["grp_1"], e1_fit["ngrp_Subject"], tol=1e-12, msg="lmm_satt ngrp")

    t1_fe = r1.table("fixed_effects").rows
    e1_fe = c1["tables"]["fixedEffects"]["rows"]
    assert len(t1_fe) == len(e1_fe)
    for g, e in zip(t1_fe, e1_fe):
        _assert_close(g["estimate"], e["estimate"], tol=1e-5, msg=f"lmm FE est {e['term']}")
        _assert_close(g["se"], e["se"], tol=1e-5, msg=f"lmm FE se {e['term']}")
        _assert_close(g["df"], e["df"], tol=1e-3, msg=f"lmm FE df {e['term']}")
        _assert_close(g["stat"], e["t"], tol=1e-4, msg=f"lmm FE t {e['term']}")

    t1_ve = r1.table("variance_components/ve_1").rows[0]
    t1_res = r1.table("variance_components/residual").rows[0]
    e1_vc = c1["tables"]["varianceComponents"]["rows"]
    _assert_close(t1_ve["std"], e1_vc[0]["std"], tol=1e-4, msg="lmm VC subj std")
    _assert_close(t1_ve["var"], e1_vc[0]["var"], tol=1e-4, msg="lmm VC subj var")
    _assert_close(t1_res["std"], e1_vc[1]["std"], tol=1e-4, msg="lmm VC res std")
    _assert_close(t1_res["var"], e1_vc[1]["var"], tol=1e-4, msg="lmm VC res var")

    t1_emm_tbl = r1.table("marginal_means")
    t1_emm_k = next(c.key for c in t1_emm_tbl.columns if c.label == "Chronotype")
    t1_emm = t1_emm_tbl.rows
    e1_emm = c1["tables"]["marginalMeans"]["rows"]
    assert len(t1_emm) == len(e1_emm)
    for g, e in zip(t1_emm, e1_emm):
        assert g[t1_emm_k] == e["Chronotype"]
        _assert_close(g["estimate"], e["emmean"], tol=1e-5, msg="lmm EMM")
        _assert_close(g["se"], e["SE"], tol=1e-5, msg="lmm EMM SE")
        _assert_close(g["df"], e["df"], tol=1e-3, msg="lmm EMM df")
        _assert_close(g["lowerCI"], e["lower.CL"], tol=1e-4, msg="lmm EMM lo")
        _assert_close(g["upperCI"], e["upper.CL"], tol=1e-4, msg="lmm EMM hi")

    # 2. LMM Kenward-Roger
    c2 = oracle["lmm_kr"]
    r2 = jt.run(jasp_mixed_models.MODULE.analyses[c2["analysis"]], _load_csv(c2["dataset"]), c2["options"])
    jt.assert_valid_document(r2.document)
    jt.assert_no_leaked_tokens(r2.document)

    t2_anova = r2.table("anova_summary").rows
    e2_anova = c2["tables"]["anovaSummary"]["rows"]
    assert len(t2_anova) == len(e2_anova)
    for g, e in zip(t2_anova, e2_anova):
        assert g["df"] == e["df"]
        _assert_close(g["stat"], e["F"], tol=1e-4, msg=f"lmm_kr F {e['effect']}")
        _assert_close(g["pval"], e["p"], tol=1e-4, msg=f"lmm_kr p {e['effect']}")

    # 3. GLMM Poisson
    c3 = oracle["glmm_poisson"]
    r3 = jt.run(jasp_mixed_models.MODULE.analyses[c3["analysis"]], _load_csv(c3["dataset"]), c3["options"])
    jt.assert_valid_document(r3.document)
    jt.assert_no_leaked_tokens(r3.document)

    t3_anova = r3.table("anova_summary").rows
    e3_anova = c3["tables"]["anovaSummary"]["rows"]
    for g, e in zip(t3_anova, e3_anova):
        _assert_close(g["df"], e["df"], tol=1e-12, msg=f"glmm_p df {e['effect']}")
        _assert_close(g["stat"], e["Chisq"], tol=2e-3, msg=f"glmm_p Chi2 {e['effect']}")
        _assert_close(g["pval"], e["p"], tol=2e-3, msg=f"glmm_p p {e['effect']}")

    t3_fe = r3.table("fixed_effects").rows
    e3_fe = c3["tables"]["fixedEffects"]["rows"]
    for g, e in zip(t3_fe, e3_fe):
        _assert_close(g["estimate"], e["estimate"], tol=2e-3, msg=f"glmm_p FE est {e['term']}")
        _assert_close(g["se"], e["se"], tol=5e-3, msg=f"glmm_p FE se {e['term']}")

    t3_ve = r3.table("variance_components/ve_1").rows[0]
    e3_vc = c3["tables"]["varianceComponents"]["rows"][0]
    _assert_close(t3_ve["std"], e3_vc["std"], tol=5e-3, msg="glmm_p VC std")
    _assert_close(t3_ve["var"], e3_vc["var"], tol=1e-2, msg="glmm_p VC var")

    t3_fit = r3.table("fit_summary/fit_statistics").rows[0]
    t3_sz = r3.table("fit_summary/sample_sizes").rows[0]
    e3_fit = c3["tables"]["fitStatistics"]["rows"][0]
    _assert_close(t3_fit["loglik"], e3_fit["loglik"], tol=1e-3, msg="glmm_p loglik")
    _assert_close(t3_fit["aic"], e3_fit["aic"], tol=1e-3, msg="glmm_p aic")
    _assert_close(t3_fit["bic"], e3_fit["bic"], tol=1e-3, msg="glmm_p bic")
    _assert_close(t3_sz["observations"], e3_fit["nobs"], tol=1e-12, msg="glmm_p nobs")
    _assert_close(t3_sz["grp_1"], e3_fit["ngrp_Subject"], tol=1e-12, msg="glmm_p ngrp")

    # 4. GLMM Binomial (Bernoulli)
    c4 = oracle["glmm_binomial"]
    r4 = jt.run(jasp_mixed_models.MODULE.analyses[c4["analysis"]], _load_csv(c4["dataset"]), c4["options"])
    jt.assert_valid_document(r4.document)
    jt.assert_no_leaked_tokens(r4.document)

    t4_anova = r4.table("anova_summary").rows[0]
    e4_anova = c4["tables"]["anovaSummary"]["rows"][0]
    _assert_close(t4_anova["df"], e4_anova["df"], tol=1e-12, msg="glmm_b df")
    _assert_close(t4_anova["stat"], e4_anova["Chisq"], tol=1e-4, msg="glmm_b Chi2")
    _assert_close(t4_anova["pval"], e4_anova["p"], tol=1e-4, msg="glmm_b p")

    t4_fe = r4.table("fixed_effects").rows
    e4_fe = c4["tables"]["fixedEffects"]["rows"]
    for g, e in zip(t4_fe, e4_fe):
        _assert_close(g["estimate"], e["estimate"], tol=1e-4, msg=f"glmm_b FE est {e['term']}")
        _assert_close(g["se"], e["se"], tol=1e-4, msg=f"glmm_b FE se {e['term']}")
        _assert_close(g["stat"], e["z"], tol=1e-4, msg=f"glmm_b FE z {e['term']}")
        _assert_close(g["pval"], e["p"], tol=1e-4, msg=f"glmm_b FE p {e['term']}")


def test_layer1_classic_r_oracle_blmm_bglmm_and_rust_posthoc() -> None:
    oracle = _load_oracle()

    # 5. BLMM Sleep
    c5 = oracle["blmm_sleep"]
    r5 = jt.run(jasp_mixed_models.MODULE.analyses[c5["analysis"]], _load_csv(c5["dataset"]), c5["options"])
    jt.assert_valid_document(r5.document)
    jt.assert_no_leaked_tokens(r5.document)

    t5_fit = r5.table("fit_summary/fit_statistics").rows[0]
    t5_sz = r5.table("fit_summary/sample_sizes").rows[0]
    e5_fit = c5["tables"]["fitStatistics"]["rows"][0]
    _assert_abs(t5_fit["waic"], e5_fit["waic"], abs_tol=3.0, msg="blmm WAIC")
    _assert_abs(t5_fit["waicSE"], e5_fit["waicSE"], abs_tol=3.0, msg="blmm WAIC SE")
    _assert_abs(t5_fit["loo"], e5_fit["loo"], abs_tol=3.0, msg="blmm LOO")
    _assert_abs(t5_fit["looSE"], e5_fit["looSE"], abs_tol=3.0, msg="blmm LOO SE")
    assert t5_sz["observations"] == e5_fit["observations"]
    assert t5_sz["grp_1"] == e5_fit["ngrp_Subject"]

    t5_fe = r5.table("fixed_effects").rows
    e5_fe = c5["tables"]["fixedEffects"]["rows"]
    assert len(t5_fe) == len(e5_fe)
    for g, e in zip(t5_fe, e5_fe):
        _assert_abs(g["estimate"], e["estimate"], abs_tol=0.08, msg=f"blmm FE est {e['term']}")
        _assert_abs(g["se"], e["se"], abs_tol=0.05, msg=f"blmm FE se {e['term']}")

    t5_tod = r5.table("stanova/term_3").rows
    e5_tod = c5["tables"]["stanovaTimeOfDay"]["rows"]
    assert len(t5_tod) == len(e5_tod)
    for g, e in zip(t5_tod, e5_tod):
        _assert_abs(g["estimate"], e["Mean"], abs_tol=0.05, msg="blmm stanova TimeOfDay Mean")
        _assert_abs(g["se"], e["MAD_SD"], abs_tol=0.05, msg="blmm stanova TimeOfDay MAD_SD")

    # 6. BGLMM Poisson
    c6 = oracle["bglmm_poisson"]
    r6 = jt.run(jasp_mixed_models.MODULE.analyses[c6["analysis"]], _load_csv(c6["dataset"]), c6["options"])
    jt.assert_valid_document(r6.document)
    jt.assert_no_leaked_tokens(r6.document)

    t6_fit = r6.table("fit_summary/fit_statistics").rows[0]
    t6_sz = r6.table("fit_summary/sample_sizes").rows[0]
    e6_fit = c6["tables"]["fitStatistics"]["rows"][0]
    _assert_abs(t6_fit["waic"], e6_fit["waic"], abs_tol=10.0, msg="bglmm WAIC")
    _assert_abs(t6_fit["loo"], e6_fit["loo"], abs_tol=15.0, msg="bglmm LOO")
    assert t6_sz["observations"] == e6_fit["observations"]
    assert t6_sz["grp_1"] == e6_fit["ngrp_Subject"]

    t6_fe = r6.table("fixed_effects").rows
    e6_fe = c6["tables"]["fixedEffects"]["rows"]
    for g, e in zip(t6_fe, e6_fe):
        _assert_abs(g["estimate"], e["estimate"], abs_tol=0.08, msg=f"bglmm FE est {e['term']}")

    t6_tod = r6.table("stanova/term_2").rows
    e6_tod = c6["tables"]["stanovaTimeOfDay"]["rows"]
    for g, e in zip(t6_tod, e6_tod):
        _assert_abs(g["estimate"], e["Mean"], abs_tol=0.05, msg="bglmm stanova TimeOfDay Mean")

    # 7. Exact numeric parity of BLMM EMM / contrasts / emtrends against `jaspbayes_rs.MixedFit`
    df_l = _load_csv("larks_and_owls.csv")
    rng = np.random.default_rng(42)
    df_l = df_l.with_columns(pl.Series("Age", np.round(rng.normal(0.0, 1.0, df_l.height), 3)))
    opts_post = {
        "dependent": "Sleep",
        "fixedVariables": ["Chronotype", "Age"],
        "randomVariables": ["Subject"],
        "fixedEffects": [
            {"components": ["Chronotype"]},
            {"components": ["Age"]},
            {"components": ["Chronotype", "Age"]},
        ],
        "randomEffects": [
            {
                "value": "Subject",
                "correlations": True,
                "randomComponents": [{"value": "Intercept", "randomSlopes": True}],
            }
        ],
        "mcmcBurnin": 100,
        "mcmcSamples": 200,
        "mcmcChains": 2,
        "ciLevel": 0.90,
        "marginalMeansTerms": [{"variable": ["Chronotype"]}],
        "marginalMeansCiLevel": 0.90,
        "marginalMeansContrast": True,
        "contrasts": [{"name": "C1", "values": [-1.0, 0.5, 0.5], "isContrast": True}],
        "trendsTrendVariable": "Age",
        "trendsVariables": ["Chronotype"],
        "trendsCiLevel": 0.90,
        "trendsContrast": True,
        "trendsContrasts": [{"name": "T1", "values": [-1.0, 1.0, 0.0], "isContrast": True}],
        "setSeed": True,
        "seed": 7,
    }
    res_post = jt.run(jasp_mixed_models.MODULE.analyses["MixedModelsBLMM"], df_l, opts_post)
    jt.assert_valid_document(res_post.document)

    fit_rs = jb.fit_blmm(
        y=df_l["Sleep"].to_list(),
        random_effects=[
            {"group_var": "Subject", "include_intercept": True, "slope_terms": [], "correlated": True}
        ],
        fixed_factors={"Chronotype": df_l["Chronotype"].to_list()},
        random_factors={"Subject": [str(x) for x in df_l["Subject"].to_list()]},
        covariates={"Age": df_l["Age"].to_list()},
        fixed_terms=[["Chronotype"], ["Age"], ["Chronotype", "Age"]],
        include_intercept=True,
        chains=2,
        iter=200,
        warmup=100,
        seed=7,
        factor_levels={
            "Chronotype": jasp.factor_levels(df_l["Chronotype"]),
            "Subject": jasp.factor_levels(df_l["Subject"]),
        },
    )
    em_rs = fit_rs.emmeans(["Chronotype"], ci_level=0.90, response_scale=True)
    tr_rs = fit_rs.emtrends("Age", ["Chronotype"], ci_level=0.90)
    ec_rs = em_rs.contrasts({"C1": [-1.0, 0.5, 0.5]}, ci_level=0.90)[0]
    tc_rs = tr_rs.contrasts({"T1": [-1.0, 1.0, 0.0]}, ci_level=0.90)[0]

    for g, e in zip(res_post.table("marginal_means").rows, em_rs.rows):
        _assert_close(g["estimate"], e["median"], tol=1e-10, msg="BLMM vs Rust EMM median")
        _assert_close(g["lowerCI"], e["hpd_lower"], tol=1e-10, msg="BLMM vs Rust EMM HPD lo")
        _assert_close(g["upperCI"], e["hpd_upper"], tol=1e-10, msg="BLMM vs Rust EMM HPD hi")
    c_got = res_post.table("contrasts_means").rows[0]
    _assert_close(c_got["estimate"], ec_rs["median"], tol=1e-10, msg="BLMM vs Rust EMM contrast")
    _assert_close(c_got["lowerCI"], ec_rs["hpd_lower"], tol=1e-10, msg="BLMM vs Rust EMM contrast lo")

    for g, e in zip(res_post.table("trends").rows, tr_rs.rows):
        _assert_close(g["slope"], e["median"], tol=1e-10, msg="BLMM vs Rust emtrends")
        _assert_close(g["lowerCI"], e["hpd_lower"], tol=1e-10, msg="BLMM vs Rust emtrends lo")
    tc_got = res_post.table("contrasts_trends").rows[0]
    _assert_close(tc_got["estimate"], tc_rs["median"], tol=1e-10, msg="BLMM vs Rust trend contrast")


# ── Layer 2: Content-Addressed Step Cache (`LocalDiskCas`) Hits ──────────────


def test_layer2_cas_cache_hits_all_four_analyses(tmp_path: Path) -> None:
    cas = jasp.LocalDiskCas(tmp_path / "cas")
    larks_df = _load_csv("larks_and_owls.csv")
    ds, _ = jt.make_encoded_dataset(larks_df, tmp_path / "larks_ds")
    # Also test plain dataframe on CAS for LMM, GLMM, BLMM, BGLMM
    # 1. LMM CAS
    lmm1 = {
        "dependent": "Sleep",
        "fixedVariables": ["Chronotype", "TimeOfDay"],
        "randomVariables": ["Subject"],
        "fixedEffects": [
            {"components": ["Chronotype"]},
            {"components": ["TimeOfDay"]},
            {"components": ["Chronotype", "TimeOfDay"]},
        ],
        "randomEffects": [
            {
                "value": "Subject",
                "correlations": True,
                "randomComponents": [{"value": "Intercept", "randomSlopes": True}],
            }
        ],
        "testMethod": "satterthwaite",
        "marginalMeansTerms": ["Chronotype"],
        "marginalMeansDf": "satterthwaite",
    }
    r_lmm1 = jt.run(jasp_mixed_models.MODULE.analyses["MixedModelsLMM"], larks_df, lmm1, cache=cas, cas_threshold_ms=0)
    assert r_lmm1.stats.misses_persisted >= 1

    lmm2 = {
        **lmm1,
        "fixedEffectEstimate": True,
        "varianceCorrelationEstimate": True,
        "randomEffectEstimate": True,
        "modelSummary": True,
        "vovkSellke": True,
        "plotHorizontalAxis": ["Chronotype"],
        "plotSeparateLines": ["TimeOfDay"],
        "plotBackgroundData": ["Subject"],
        "plotBackgroundElement": "boxplot",
        "plotEstimatesTable": True,
    }
    r_lmm2 = jt.run(jasp_mixed_models.MODULE.analyses["MixedModelsLMM"], larks_df, lmm2, cache=cas, cas_threshold_ms=0)
    assert r_lmm2.stats.hits >= 1
    assert r_lmm2.stats.misses_persisted == 0
    assert "random_effects/re_1" in r_lmm2.node_ids
    assert "plots/estimates_table" in r_lmm2.node_ids

    # 2. GLMM CAS
    glmm1 = {
        "dependent": "MWCount",
        "fixedVariables": ["Chronotype", "TimeOfDay"],
        "randomVariables": ["Subject"],
        "family": "poisson",
        "link": "log",
        "fixedEffects": [
            {"components": ["Chronotype"]},
            {"components": ["TimeOfDay"]},
        ],
        "testMethod": "likelihoodRatioTest",
    }
    r_glmm1 = jt.run(jasp_mixed_models.MODULE.analyses["MixedModelsGLMM"], larks_df, glmm1, cache=cas, cas_threshold_ms=0)
    assert r_glmm1.stats.misses_persisted >= 1

    glmm2 = {
        **glmm1,
        "modelSummary": True,
        "fixedEffectEstimate": True,
        "varianceCorrelationEstimate": True,
        "randomEffectEstimate": True,
        "marginalMeansTerms": ["Chronotype"],
    }
    r_glmm2 = jt.run(jasp_mixed_models.MODULE.analyses["MixedModelsGLMM"], larks_df, glmm2, cache=cas, cas_threshold_ms=0)
    assert r_glmm2.stats.hits >= 1
    assert "marginal_means" in r_glmm2.node_ids

    # 3a. Unseeded BLMM (setSeed=False) MUST bypass CAS so random entropy is never frozen
    blmm_unseeded = {
        "dependent": "Sleep",
        "fixedVariables": ["Chronotype", "TimeOfDay"],
        "randomVariables": ["Subject"],
        "fixedEffects": [
            {"components": ["Chronotype"]},
            {"components": ["TimeOfDay"]},
        ],
        "mcmcBurnin": 100,
        "mcmcSamples": 200,
        "mcmcChains": 2,
        "setSeed": False,
        "seed": 7,
        "estimateType": "deviation",
        "ciLevel": 0.95,
    }
    r_blmm_u1 = jt.run(jasp_mixed_models.MODULE.analyses["MixedModelsBLMM"], larks_df, blmm_unseeded, cache=cas, cas_threshold_ms=0)
    assert r_blmm_u1.stats.hits == 0
    assert r_blmm_u1.stats.misses_persisted == 0
    r_blmm_u2 = jt.run(jasp_mixed_models.MODULE.analyses["MixedModelsBLMM"], larks_df, blmm_unseeded, cache=cas, cas_threshold_ms=0)
    assert r_blmm_u2.stats.hits == 0
    assert r_blmm_u2.stats.misses_persisted == 0

    # 3b. Seeded BLMM caches with cache="always" across estimateType, ciLevel, EMMs, plots & variable reorder
    blmm1 = {**blmm_unseeded, "setSeed": True, "seed": 7}
    r_blmm1 = jt.run(jasp_mixed_models.MODULE.analyses["MixedModelsBLMM"], larks_df, blmm1, cache=cas, cas_threshold_ms=0)
    assert r_blmm1.stats.misses_persisted >= 1

    blmm2 = {
        **blmm1,
        "fixedVariables": ["TimeOfDay", "Chronotype"],  # reordered UI list
        "estimateType": "marginalMeans",
        "ciLevel": 0.90,
        "modelSummary": True,
        "fixedEffectEstimate": True,
        "varianceCorrelationEstimate": True,
        "randomEffectEstimate": True,
        "marginalMeansTerms": ["Chronotype"],
        "plotHorizontalAxis": ["Chronotype"],
        "plotSeparateLines": ["TimeOfDay"],
        "plotBackgroundData": ["Subject"],
        "plotLevelsByColor": True,
        "plotLegendPosition": "bottom",
    }
    r_blmm2 = jt.run(jasp_mixed_models.MODULE.analyses["MixedModelsBLMM"], larks_df, blmm2, cache=cas, cas_threshold_ms=0)
    assert r_blmm2.stats.hits >= 1
    assert r_blmm2.stats.misses_persisted == 0
    assert "fixed_effects" in r_blmm2.node_ids
    assert "marginal_means" in r_blmm2.node_ids
    assert "plots/effects_1" in r_blmm2.node_ids

    # 3c. LMM variable reorder + LRT -> parametric bootstrap reuse + unseeded PB bypass
    lmm_reord = {**lmm1, "fixedVariables": ["TimeOfDay", "Chronotype"]}
    r_lmm_reord = jt.run(jasp_mixed_models.MODULE.analyses["MixedModelsLMM"], larks_df, lmm_reord, cache=cas, cas_threshold_ms=0)
    assert r_lmm_reord.stats.hits >= 2
    assert r_lmm_reord.stats.misses_persisted == 0

    lmm_lrt = {**lmm1, "testMethod": "likelihoodRatioTest"}
    r_lmm_lrt = jt.run(jasp_mixed_models.MODULE.analyses["MixedModelsLMM"], larks_df, lmm_lrt, cache=cas, cas_threshold_ms=0)
    assert r_lmm_lrt.stats.misses_persisted >= 1

    lmm_pb_unseeded = {**lmm_lrt, "testMethod": "parametricBootstrap", "bootstrapSamples": 5, "setSeed": False, "seed": 11}
    r_lmm_pbu = jt.run(jasp_mixed_models.MODULE.analyses["MixedModelsLMM"], larks_df, lmm_pb_unseeded, cache=cas, cas_threshold_ms=0)
    assert r_lmm_pbu.stats.hits >= 2  # base ML fit + LRT step reused!
    assert r_lmm_pbu.stats.misses_persisted == 0  # unseeded PB NOT persisted!

    lmm_pb_seeded = {**lmm_pb_unseeded, "setSeed": True, "seed": 11}
    r_lmm_pbs1 = jt.run(jasp_mixed_models.MODULE.analyses["MixedModelsLMM"], larks_df, lmm_pb_seeded, cache=cas, cas_threshold_ms=0)
    assert r_lmm_pbs1.stats.hits >= 2
    assert r_lmm_pbs1.stats.misses_persisted == 1  # only PB step persisted!
    r_lmm_pbs2 = jt.run(jasp_mixed_models.MODULE.analyses["MixedModelsLMM"], larks_df, lmm_pb_seeded, cache=cas, cas_threshold_ms=0)
    assert r_lmm_pbs2.stats.hits >= 3
    assert r_lmm_pbs2.stats.misses_persisted == 0

    # 4. BGLMM CAS
    bglmm1 = {
        "dependent": "MWCount",
        "fixedVariables": ["TimeOfDay"],
        "randomVariables": ["Subject"],
        "family": "poisson",
        "link": "log",
        "fixedEffects": [{"components": ["TimeOfDay"]}],
        "mcmcBurnin": 80,
        "mcmcSamples": 160,
        "mcmcChains": 2,
        "setSeed": True,
        "seed": 3,
    }
    r_bglmm1 = jt.run(jasp_mixed_models.MODULE.analyses["MixedModelsBGLMM"], larks_df, bglmm1, cache=cas, cas_threshold_ms=0)
    assert r_bglmm1.stats.misses_persisted >= 1
    bglmm2 = {
        **bglmm1,
        "ciLevel": 0.90,
        "estimateType": "marginalMeans",
        "modelSummary": True,
        "fixedEffectEstimate": True,
        "marginalMeansTerms": ["TimeOfDay"],
        "marginalMeansResponse": False,
    }
    r_bglmm2 = jt.run(jasp_mixed_models.MODULE.analyses["MixedModelsBGLMM"], larks_df, bglmm2, cache=cas, cas_threshold_ms=0)
    assert r_bglmm2.stats.hits >= 1
    assert "marginal_means" in r_bglmm2.node_ids
    assert ds is not None


# ── Layer 3: D11 _end Safety, All Plots, Families, Trends, Pruning, Cancel ─


def test_layer3_d11_end_tokens_numeric_factors_and_all_effects_plots(tmp_path: Path) -> None:
    cas = jasp.LocalDiskCas(tmp_path / "cas")
    larks_df = _load_csv("larks_and_owls.csv")

    # D11 encoded dataset with Unicode, punctuation, AND integer 0/1 nominal factor!
    enc_df = pl.DataFrame(
        {
            "Sleep (hrs) — Ø": larks_df["Sleep"].cast(pl.Float64),
            "Chrono / Type": larks_df["Chronotype"].cast(pl.String),
            "Time [0/1]": pl.Series(
                [0 if v == "Evening" else 1 for v in larks_df["TimeOfDay"].to_list()],
                dtype=pl.Int64,
            ),
            "MEQ Score!": larks_df["MEQScore"].cast(pl.Float64),
            "Gender (M/F)": larks_df["Gender"].cast(pl.String),
            "Subj #ID": larks_df["Subject"].cast(pl.String),
        }
    )
    enc_ds, d2t = jt.make_encoded_dataset(enc_df, tmp_path / "enc_v3")

    base_lmm_qml = {
        "dependent": {"types": ["scale"], "value": d2t["Sleep (hrs) — Ø"]},
        "fixedVariables": {
            "types": ["nominal", "nominal", "scale", "nominal"],
            "value": [
                d2t["Chrono / Type"],
                d2t["Time [0/1]"],
                d2t["MEQ Score!"],
                d2t["Gender (M/F)"],
            ],
        },
        "randomVariables": {"types": ["nominal"], "value": [d2t["Subj #ID"]]},
        "fixedEffects": {
            "optionKey": "components",
            "value": [
                {"components": [d2t["Chrono / Type"]]},
                {"components": [d2t["Time [0/1]"]]},
                {"components": [d2t["MEQ Score!"]]},
                {"components": [d2t["Gender (M/F)"]]},
                {"components": [d2t["Chrono / Type"], d2t["MEQ Score!"]]},
            ],
        },
        "randomEffects": [
            {
                "value": d2t["Subj #ID"],
                "correlations": False,
                "randomComponents": [
                    {"value": "Intercept", "randomSlopes": True},
                    {"value": [d2t["Time [0/1]"]], "randomSlopes": True},
                ],
            }
        ],
        "type": "3",
        "testMethod": "satterthwaite",
        "factorContrast": "sum",
        "modelSummary": True,
        "fixedEffectEstimate": True,
        "varianceCorrelationEstimate": True,
        "randomEffectEstimate": True,
        "vovkSellke": True,
        "marginalMeansTerms": {
            "optionKey": "variable",
            "value": [{"variable": [d2t["Time [0/1]"]]}],
        },
        "marginalMeansDf": "satterthwaite",
        "marginalMeansComparison": True,
        "marginalMeansComparisonWith": 7.0,
        "marginalMeansContrast": True,
        "marginalMeansPAdjustment": "holm",
        "contrasts": [{"name": "Contrast 1", "isContrast": True, "values": ["-1", "1"]}],
        "trendsTrendVariable": {"optionKey": "variable", "value": [d2t["MEQ Score!"]]},
        "trendsVariables": {
            "optionKey": "variable",
            "value": [{"variable": [d2t["Chrono / Type"]]}],
        },
        "trendsDf": "satterthwaite",
        "trendsComparison": True,
        "trendsContrast": True,
        "trendsContrasts": [{"name": "Trend Contrast 1", "isContrast": True, "values": ["-1", "0", "1"]}],
        "plotHorizontalAxis": [d2t["Chrono / Type"]],
        "plotSeparateLines": [d2t["Time [0/1]"]],
        "plotSeparatePlots": [d2t["Gender (M/F)"]],
        "plotBackgroundData": [d2t["Subj #ID"]],
        "plotLevelsByColor": True,
        "plotLevelsByShape": True,
        "plotLevelsByLinetype": True,
        "plotLegendPosition": "bottom",
        "plotCiType": "model",
        "plotEstimatesTable": True,
    }

    for geom, ci in [
        ("jitter", "model"),
        ("boxplot", "within"),
        ("violin", "between"),
        ("count", "mean"),
        ("boxjitter", "none"),
        ("beeswarm", "model"),
    ]:
        opts_g = {**base_lmm_qml, "plotBackgroundElement": geom, "plotCiType": ci}
        r_g = jt.run(jasp_mixed_models.MODULE.analyses["MixedModelsLMM"], enc_ds, opts_g, cache=cas, cas_threshold_ms=0)
        jt.assert_valid_document(r_g.document)
        jt.assert_no_leaked_tokens(r_g.document)
        plots = [n for n in r_g.document.nodes if getattr(n, "type", None) == "plot"]
        assert len(plots) == 3, f"Expected 3 separate panel plots by Gender for geom={geom}"

    # Verify clean numeric-level 0/1 factor EMM + contrasts + trends + random slope pruning footnote
    r_lmm = jt.run(jasp_mixed_models.MODULE.analyses["MixedModelsLMM"], enc_ds, base_lmm_qml, cache=cas, cas_threshold_ms=0)
    jt.assert_no_leaked_tokens(r_lmm.document)
    assert "marginal_means" in r_lmm.node_ids
    assert "contrasts_means" in r_lmm.node_ids
    assert "trends" in r_lmm.node_ids
    assert "contrasts_trends" in r_lmm.node_ids
    emm_tbl = r_lmm.table("marginal_means")
    time_k = next(c.key for c in emm_tbl.columns if c.label == "Time [0/1]")
    assert [r[time_k] for r in emm_tbl.rows] == ["0", "1"]

    # Invalid continuous variable on plot axis -> clean warning callout (never hangs)
    r_bad_plot = jt.run(
        jasp_mixed_models.MODULE.analyses["MixedModelsLMM"],
        enc_ds,
        {
            **base_lmm_qml,
            "plotSeparateLines": [d2t["MEQ Score!"]],
            "plotSeparatePlots": [],
        },
        cache=cas,
        cas_threshold_ms=0,
    )
    jt.assert_valid_document(r_bad_plot.document)
    jt.assert_no_leaked_tokens(r_bad_plot.document)
    assert "plots/callout_continuous_axis" in r_bad_plot.node_ids


def test_layer3_d11_bayesian_diagnostics_and_families(tmp_path: Path) -> None:
    cas = jasp.LocalDiskCas(tmp_path / "cas")
    larks_df = _load_csv("larks_and_owls.csv")
    enc_df = pl.DataFrame(
        {
            "Sleep (hrs) — Ø": larks_df["Sleep"].cast(pl.Float64),
            "Chrono / Type": larks_df["Chronotype"].cast(pl.String),
            "Time [0/1]": pl.Series(
                [0 if v == "Evening" else 1 for v in larks_df["TimeOfDay"].to_list()],
                dtype=pl.Int64,
            ),
            "Subj #ID": larks_df["Subject"].cast(pl.String),
        }
    )
    enc_ds, d2t = jt.make_encoded_dataset(enc_df, tmp_path / "enc_v3_b")

    blmm_enc = {
        "dependent": {"types": ["scale"], "value": d2t["Sleep (hrs) — Ø"]},
        "fixedVariables": {
            "types": ["nominal", "nominal"],
            "value": [d2t["Chrono / Type"], d2t["Time [0/1]"]],
        },
        "randomVariables": {"types": ["nominal"], "value": [d2t["Subj #ID"]]},
        "fixedEffects": [
            {"components": [d2t["Chrono / Type"]]},
            {"components": [d2t["Time [0/1]"]]},
        ],
        "mcmcBurnin": 100,
        "mcmcSamples": 200,
        "mcmcChains": 2,
        "setSeed": True,
        "seed": 11,
        "modelSummary": True,
        "fixedEffectEstimate": True,
        "varianceCorrelationEstimate": True,
        "randomEffectEstimate": True,
        "mcmcDiagnosticsHorizontal": [d2t["Chrono / Type"]],
        "mcmcDiagnosticsVertical": [d2t["Time [0/1]"]],
        "plotHorizontalAxis": [d2t["Chrono / Type"]],
        "plotSeparateLines": [d2t["Time [0/1]"]],
        "plotBackgroundData": [d2t["Subj #ID"]],
        "plotLevelsByColor": True,
        "plotLegendPosition": "right",
    }
    for pt in ("traceplot", "histogram", "density", "autocorrelation", "scatterplot"):
        r_pt = jt.run(
            jasp_mixed_models.MODULE.analyses["MixedModelsBLMM"],
            enc_ds,
            {**blmm_enc, "mcmcDiagnosticsType": pt},
            cache=cas,
            cas_threshold_ms=0,
        )
        jt.assert_valid_document(r_pt.document)
        jt.assert_no_leaked_tokens(r_pt.document)
        if pt != "traceplot":
            assert r_pt.stats.hits >= 1
        assert "diagnostics" in r_pt.node_ids

    # GLMM Aggregated Binomial + Type II LRT + Response EMMs & Contrasts
    bin_agg_df = pl.DataFrame(
        {
            "Success (k)": [2, 5, 7, 1, 8, 4, 6, 3, 9, 2, 5, 7],
            "Trials (N)": [10] * 12,
            "Condition": ["Ctrl", "Trt"] * 6,
            "Cluster": [f"C{i // 2 + 1}" for i in range(12)],
        }
    )
    bin_ds, b2t = jt.make_encoded_dataset(bin_agg_df, tmp_path / "bin_agg")
    r_bin_agg = jt.run(
        jasp_mixed_models.MODULE.analyses["MixedModelsGLMM"],
        bin_ds,
        {
            "dependent": b2t["Success (k)"],
            "dependentAggregation": b2t["Trials (N)"],
            "fixedVariables": [b2t["Condition"]],
            "randomVariables": [b2t["Cluster"]],
            "family": "binomial",
            "link": "logit",
            "fixedEffects": [{"components": [b2t["Condition"]]}],
            "testMethod": "likelihoodRatioTest",
            "type": "2",
            "modelSummary": True,
            "fixedEffectEstimate": True,
            "marginalMeansTerms": [b2t["Condition"]],
            "marginalMeansResponse": True,
            "marginalMeansContrast": True,
            "contrasts": [{"name": "Trt vs Ctrl", "isContrast": True, "values": ["-1", "1"]}],
        },
        cache=cas,
        cas_threshold_ms=0,
    )
    jt.assert_valid_document(r_bin_agg.document)
    jt.assert_no_leaked_tokens(r_bin_agg.document)
    assert "anova_summary" in r_bin_agg.node_ids
    assert "contrasts_means" in r_bin_agg.node_ids

    # Extra GLMM families: Gamma (log), Inverse Gaussian (log), Gaussian + PB
    rng = np.random.default_rng(99)
    n = 60
    grp = [f"G{i // 3}" for i in range(n)]
    grp_eff = np.repeat(rng.normal(0.0, 0.25, n // 3), 3)
    trt = ["A", "B", "C"] * 20
    x_eff = np.array([0.0 if t == "A" else (0.3 if t == "B" else 0.6) for t in trt])
    eta = 1.0 + x_eff + grp_eff
    fam_df = pl.DataFrame(
        {
            "y_pos": np.exp(eta + rng.normal(0.0, 0.2, n)),
            "y_nb": rng.negative_binomial(5.0, 5.0 / (5.0 + np.exp(eta))).astype(np.float64),
            "y_beta": np.clip(1.0 / (1.0 + np.exp(-(x_eff - 0.3 + grp_eff + rng.normal(0.0, 0.25, n)))), 0.02, 0.98),
            "Treatment": trt,
            "Group": grp,
        }
    )
    for y_col, fam, lnk, tm in [
        ("y_pos", "gamma", "log", "likelihoodRatioTest"),
        ("y_pos", "inverseGaussian", "log", "likelihoodRatioTest"),
        ("y_pos", "gaussian", "identity", "parametricBootstrap"),
    ]:
        rf = jt.run(
            jasp_mixed_models.MODULE.analyses["MixedModelsGLMM"],
            fam_df,
            {
                "dependent": y_col,
                "fixedVariables": ["Treatment"],
                "randomVariables": ["Group"],
                "family": fam,
                "link": lnk,
                "fixedEffects": [{"components": ["Treatment"]}],
                "testMethod": tm,
                "bootstrapSamples": 20,
                "fixedEffectEstimate": True,
                "setSeed": True,
                "seed": 5,
            },
        )
        jt.assert_valid_document(rf.document)
        assert "anova_summary" in rf.node_ids

    # Extra BGLMM families: Negative Binomial, Beta, and Binomial aggregated
    for y_col, fam, lnk in [
        ("y_nb", "negativeBinomial", "log"),
        ("y_beta", "beta", "logit"),
    ]:
        rb_f = jt.run(
            jasp_mixed_models.MODULE.analyses["MixedModelsBGLMM"],
            fam_df,
            {
                "dependent": y_col,
                "fixedVariables": ["Treatment"],
                "randomVariables": ["Group"],
                "family": fam,
                "link": lnk,
                "fixedEffects": [{"components": ["Treatment"]}],
                "mcmcBurnin": 50,
                "mcmcSamples": 100,
                "mcmcChains": 2,
                "setSeed": True,
                "seed": 5,
                "fixedEffectEstimate": True,
            },
        )
        jt.assert_valid_document(rb_f.document)
        assert "fixed_effects" in rb_f.node_ids

    rb_agg = jt.run(
        jasp_mixed_models.MODULE.analyses["MixedModelsBGLMM"],
        bin_ds,
        {
            "dependent": b2t["Success (k)"],
            "dependentAggregation": b2t["Trials (N)"],
            "fixedVariables": [b2t["Condition"]],
            "randomVariables": [b2t["Cluster"]],
            "family": "binomial",
            "link": "logit",
            "fixedEffects": [{"components": [b2t["Condition"]]}],
            "mcmcBurnin": 50,
            "mcmcSamples": 100,
            "mcmcChains": 2,
            "setSeed": True,
            "seed": 5,
            "fixedEffectEstimate": True,
            "marginalMeansTerms": [b2t["Condition"]],
            "marginalMeansResponse": True,
        },
    )
    jt.assert_valid_document(rb_agg.document)
    jt.assert_no_leaked_tokens(rb_agg.document)
    assert "marginal_means" in rb_agg.node_ids

    # BGLMM Bernoulli on encoded mixed_binary
    bin_df = _load_csv("mixed_binary.csv")
    bds, m2t = jt.make_encoded_dataset(bin_df, tmp_path / "mbin")
    r_bglmm = jt.run(
        jasp_mixed_models.MODULE.analyses["MixedModelsBGLMM"],
        bds,
        {
            "dependent": m2t["Outcome_bin"],
            "fixedVariables": [m2t["Cond"]],
            "randomVariables": [m2t["Subject"]],
            "family": "bernoulli",
            "link": "logit",
            "fixedEffects": [{"components": [m2t["Cond"]]}],
            "mcmcBurnin": 100,
            "mcmcSamples": 200,
            "mcmcChains": 2,
            "setSeed": True,
            "seed": 1,
            "modelSummary": True,
            "fixedEffectEstimate": True,
            "marginalMeansTerms": [m2t["Cond"]],
            "marginalMeansResponse": True,
        },
    )
    jt.assert_valid_document(r_bglmm.document)
    jt.assert_no_leaked_tokens(r_bglmm.document)
    assert "marginal_means" in r_bglmm.node_ids

    # Cooperative cancellation
    ev = threading.Event()
    ev.set()
    with pytest.raises(jasp.CancelledError):
        jt.run(
            jasp_mixed_models.MODULE.analyses["MixedModelsLMM"],
            larks_df,
            {
                "dependent": "Sleep",
                "fixedVariables": ["Chronotype"],
                "randomVariables": ["Subject"],
                "fixedEffects": [{"components": ["Chronotype"]}],
            },
            cancel_event=ev,
        )


def test_blmm_row_limit_progress_and_mid_nuts_cancellation(tmp_path: Path) -> None:
    """Verify BLMM soft row guardrail (150k) & BGLMM (25k), live NUTS/LOO progress ticks, and mid-run cancellation."""
    from jasp_mixed_models.bayesian import BAYESIAN_GLMM_MAX_ROWS, BAYESIAN_LMM_MAX_ROWS

    # 1. Soft row guardrail (> 150k rows for BLMM) returns overridable warning callout without running MCMC.
    n_big = BAYESIAN_LMM_MAX_ROWS + 5
    rng = np.random.default_rng(42)
    big_df = pl.DataFrame(
        {
            "y": rng.normal(0.0, 1.0, size=n_big).tolist(),
            "g": (["A", "B"] * ((n_big // 2) + 1))[:n_big],
            "grp": (["G1", "G2", "G3"] * ((n_big // 3) + 1))[:n_big],
        }
    )
    res_lim = jt.run(
        jasp_mixed_models.MODULE.analyses["MixedModelsBLMM"],
        big_df,
        {
            "dependent": "y",
            "fixedVariables": ["g"],
            "randomVariables": ["grp"],
            "fixedEffects": [{"components": ["g"]}],
            "mcmcChains": 2,
            "mcmcBurnin": 50,
            "mcmcSamples": 100,
            "setSeed": True,
            "seed": 1,
        },
    )
    jt.assert_valid_document(res_lim.document)
    limit_nodes = [
        n
        for n in res_lim.document.nodes
        if getattr(n, "type", None) == "callout" and getattr(n, "limitInfo", None) is not None
    ]
    assert len(limit_nodes) == 1
    li = limit_nodes[0].limitInfo
    assert li is not None
    assert li.stepId == "bayesian_mixed_model"
    assert li.metric == "rows"
    assert li.actual == n_big
    assert li.limit == BAYESIAN_LMM_MAX_ROWS
    assert li.overridable is True

    # 1b. BGLMM retains the tighter 25k-row soft guardrail.
    n_glm_big = BAYESIAN_GLMM_MAX_ROWS + 5
    glm_big_df = pl.DataFrame(
        {
            "y": ([0, 1] * ((n_glm_big // 2) + 1))[:n_glm_big],
            "g": (["A", "B"] * ((n_glm_big // 2) + 1))[:n_glm_big],
            "grp": (["G1", "G2", "G3"] * ((n_glm_big // 3) + 1))[:n_glm_big],
        }
    )
    res_glm_lim = jt.run(
        jasp_mixed_models.MODULE.analyses["MixedModelsBGLMM"],
        glm_big_df,
        {
            "dependent": "y",
            "fixedVariables": ["g"],
            "randomVariables": ["grp"],
            "family": "bernoulli",
            "link": "logit",
            "fixedEffects": [{"components": ["g"]}],
            "mcmcChains": 2,
            "mcmcBurnin": 50,
            "mcmcSamples": 100,
            "setSeed": True,
            "seed": 1,
        },
    )
    jt.assert_valid_document(res_glm_lim.document)
    glm_lim_nodes = [
        n
        for n in res_glm_lim.document.nodes
        if getattr(n, "type", None) == "callout" and getattr(n, "limitInfo", None) is not None
    ]
    assert len(glm_lim_nodes) == 1
    assert glm_lim_nodes[0].limitInfo is not None
    assert glm_lim_nodes[0].limitInfo.limit == BAYESIAN_GLMM_MAX_ROWS

    # 2. Progress ticks stream across NUTS sampling and WAIC/PSIS-LOO phases.
    small_df = big_df.head(180)
    res_prog = jt.run(
        jasp_mixed_models.MODULE.analyses["MixedModelsBLMM"],
        small_df,
        {
            "dependent": "y",
            "fixedVariables": ["g"],
            "randomVariables": ["grp"],
            "fixedEffects": [{"components": ["g"]}],
            "mcmcChains": 2,
            "mcmcBurnin": 150,
            "mcmcSamples": 300,
            "setSeed": True,
            "seed": 1,
            "modelSummary": True,
        },
    )
    jt.assert_valid_document(res_prog.document)
    assert len(res_prog.progress_events) >= 2
    assert any("Sampling NUTS" in ev.message for ev in res_prog.progress_events)

    # 3. Cooperative mid-run cancellation raises CancelledError promptly via Rust progress callback.
    cancel_ds = jt.make_dataset(big_df.head(40_000), tmp_path / "big_cancel.arrow")
    cancel_ev = threading.Event()
    ticks_seen: list[str] = []

    def _cancel_on_first_tick(ev: jasp.ProgressEvent) -> None:
        ticks_seen.append(ev.message)
        cancel_ev.set()

    with pytest.raises(jasp.CancelledError):
        jasp.run_analysis(
            jasp_mixed_models.MODULE.analyses["MixedModelsBLMM"],
            cancel_ds,
            {
                "dependent": "y",
                "fixedVariables": ["g"],
                "randomVariables": ["grp"],
                "fixedEffects": [{"components": ["g"]}],
                "mcmcChains": 3,
                "mcmcBurnin": 1000,
                "mcmcSamples": 2000,
                "setSeed": True,
                "seed": 1,
            },
            cancel_event=cancel_ev,
            on_progress=_cancel_on_first_tick,
        )
    assert len(ticks_seen) >= 1
