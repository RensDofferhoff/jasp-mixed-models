"""Pydantic QML options schemas and unwrapping validators for `jasp_mixed_models`."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, model_validator

import jasp

FAMILY_DEFAULT_LINKS: dict[str, str] = {
    "bernoulli": "logit",
    "binomial": "logit",
    "gaussian": "identity",
    "gamma": "log",
    "inverseGaussian": "log",
    "poisson": "log",
    "negativeBinomial": "log",
    "beta": "logit",
}

FAMILY_ALLOWED_LINKS: dict[str, tuple[str, ...]] = {
    "bernoulli": ("logit", "probit", "cauchit", "cloglog", "log"),
    "binomial": ("logit", "probit", "cauchit", "cloglog", "log"),
    "gaussian": ("identity", "log", "inverse"),
    "gamma": ("identity", "log", "inverse"),
    "inverseGaussian": ("identity", "log", "inverse"),
    "poisson": ("identity", "log", "sqrt"),
    "negativeBinomial": ("identity", "log", "sqrt"),
    "beta": ("logit", "probit", "cauchit", "cloglog"),
}


def unwrap_qml(val: Any) -> Any:
    """Unwrap JASP QML `{value, types}` or `{value, optionKey}` envelopes."""
    if isinstance(val, dict) and "value" in val and (
        "types" in val or "optionKey" in val
    ):
        return val["value"]
    return val


def coerce_var_list(val: Any) -> list[str]:
    """Coerce JASP QML variable lists (including nested `{'variable': [...]}` dicts)."""
    v = unwrap_qml(val)
    if v is None:
        return []
    if isinstance(v, str):
        return [v] if v else []
    if not isinstance(v, list):
        return []
    out: list[str] = []
    for item in v:
        u = unwrap_qml(item)
        if isinstance(u, dict):
            inner = (
                u.get("variable")
                if "variable" in u
                else u.get("components")
                if "components" in u
                else u.get("value")
            )
            inner = unwrap_qml(inner)
            if isinstance(inner, str) and inner:
                out.append(inner)
            elif isinstance(inner, list):
                for x in inner:
                    ux = unwrap_qml(x)
                    if isinstance(ux, str) and ux:
                        out.append(ux)
        elif isinstance(u, str) and u:
            out.append(u)
        elif isinstance(u, list):
            for x in u:
                ux = unwrap_qml(x)
                if isinstance(ux, str) and ux:
                    out.append(ux)
    return out


def coerce_single_var(val: Any) -> str:
    vs = coerce_var_list(val)
    return vs[0] if vs else ""


def coerce_float(val: Any, default: float | None = None) -> float | None:
    v = unwrap_qml(val)
    if v is None or v == "":
        return default
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        try:
            return float(v.strip())
        except ValueError:
            return default
    return default


def coerce_int(val: Any, default: int | None = None) -> int | None:
    fv = coerce_float(val, None)
    if fv is None:
        return default
    return int(round(fv))


def normalize_ci_level(val: Any, default: float = 0.95) -> float:
    fv = coerce_float(val, default)
    if fv is None:
        return default
    if 1.0 < fv <= 100.0:
        fv = fv / 100.0
    return min(max(fv, 0.001), 0.9999)


def _normalize_base_fields(data: Any) -> Any:
    if not isinstance(data, dict):
        return data
    out = dict(data)

    for single_key in ("dependent", "dependentAggregation", "trendsTrendVariable"):
        if single_key in out:
            out[single_key] = coerce_single_var(out[single_key])

    raw_fv = out.get("fixedVariables")
    if isinstance(raw_fv, dict) and "types" in raw_fv and "value" in raw_fv:
        vals = coerce_var_list(raw_fv)
        types_raw = raw_fv.get("types")
        if isinstance(types_raw, list) and len(types_raw) == len(vals):
            out["fixedVariableTypes"] = {
                str(v): str(t) for v, t in zip(vals, types_raw) if v and t
            }

    for list_key in (
        "fixedVariables",
        "randomVariables",
        "plotHorizontalAxis",
        "plotSeparateLines",
        "plotSeparatePlots",
        "plotBackgroundData",
        "marginalMeansTerms",
        "trendsVariables",
    ):
        if list_key in out:
            out[list_key] = coerce_var_list(out[list_key])

    for raw_list_key in (
        "fixedEffects",
        "randomEffects",
        "randomComponents",
        "contrasts",
        "trendsContrasts",
        "mcmcDiagnosticsHorizontal",
        "mcmcDiagnosticsVertical",
    ):
        if raw_list_key in out:
            v = unwrap_qml(out[raw_list_key])
            if v is None:
                out[raw_list_key] = []
            elif not isinstance(v, list):
                out[raw_list_key] = [v] if v else []
            else:
                out[raw_list_key] = v

    for ci_key in ("plotCiLevel", "marginalMeansCiLevel", "trendsCiLevel", "ciLevel"):
        if ci_key in out:
            out[ci_key] = normalize_ci_level(out[ci_key])

    for int_key in (
        "seed",
        "bootstrapSamples",
        "mcmcBurnin",
        "mcmcSamples",
        "mcmcChains",
        "mcmcMaxTreedepth",
        "plotWidth",
        "plotHeight",
    ):
        if int_key in out:
            iv = coerce_int(out[int_key])
            if iv is not None:
                out[int_key] = iv

    for flt_key in (
        "plotTransparency",
        "plotJitterWidth",
        "plotJitterHeight",
        "plotElementWidth",
        "plotDodge",
        "plotRelativeSizeText",
        "plotRelativeSizeData",
        "marginalMeansSd",
        "marginalMeansComparisonWith",
        "trendsSd",
        "trendsComparisonWith",
        "mcmcAdaptDelta",
    ):
        if flt_key in out:
            fv = coerce_float(out[flt_key])
            if fv is not None:
                out[flt_key] = fv

    if "type" in out and not isinstance(out["type"], str):
        out["type"] = str(out["type"])

    if "family" in out and "link" not in out:
        fam = str(out["family"])
        if fam in FAMILY_DEFAULT_LINKS:
            out["link"] = FAMILY_DEFAULT_LINKS[fam]

    return out


class _BaseMixedModelsOptions(jasp.OptionsModel):
    dependent: str = ""
    fixed_variables: list[str] = Field(default_factory=list)
    fixed_variable_types: dict[str, str] = Field(default_factory=dict)
    random_variables: list[str] = Field(default_factory=list)

    # MixedModelsModel.qml
    fixed_effects: list[Any] = Field(default_factory=list)
    include_intercept: bool = True
    random_effects: list[Any] = Field(default_factory=list)
    correlations: bool = True
    random_components: list[Any] = Field(default_factory=list)
    random_slopes: bool = True

    # MixedModelsPlots.qml
    plot_horizontal_axis: list[str] = Field(default_factory=list)
    plot_separate_lines: list[str] = Field(default_factory=list)
    plot_separate_plots: list[str] = Field(default_factory=list)
    plot_background_data: list[str] = Field(default_factory=list)
    plot_ci_level: float = Field(default=0.95, ge=0.001, le=0.9999)
    plot_levels_by_color: bool = False
    plot_levels_by_shape: bool = True
    plot_levels_by_linetype: bool = True
    plot_levels_by_fill: bool = False
    plot_background_element: Literal[
        "jitter", "violin", "boxplot", "count", "beeswarm", "boxjitter"
    ] = "jitter"
    plot_transparency: float = Field(default=0.7, ge=0.0, le=1.0)
    plot_jitter_width: float = Field(default=0.1, ge=0.0)
    plot_jitter_height: float = Field(default=0.0, ge=0.0)
    plot_element_width: float = Field(default=1.0, gt=0.0)
    plot_dodge: float = Field(default=0.3, ge=0.0)
    plot_theme: Literal[
        "jasp", "whiteBackground", "light", "minimal", "apa", "pubr"
    ] = "jasp"
    plot_legend_position: Literal["none", "bottom", "right", "top", "left"] = "none"
    plot_background_color: Literal[
        "darkgrey", "none", "black", "lightgrey", "blue", "red", "violet"
    ] = "darkgrey"
    plot_relative_size_text: float = Field(default=1.5, gt=0.0)
    plot_relative_size_data: float = Field(default=1.0, gt=0.0)
    plot_estimates_table: bool = False
    plot_width: int = Field(default=480, ge=50, le=4000)
    plot_height: int = Field(default=320, ge=50, le=4000)

    # Common display & seed
    model_summary: bool = False
    fixed_effect_estimate: bool = False
    variance_correlation_estimate: bool = False
    random_effect_estimate: bool = False
    set_seed: bool = False
    seed: int = 1

    # Estimated marginal means
    marginal_means_terms: list[str] = Field(default_factory=list)
    marginal_means_ci_level: float = Field(default=0.95, ge=0.001, le=0.9999)
    marginal_means_sd: float = Field(default=1.0, ge=0.0)
    marginal_means_contrast: bool = False
    contrasts: list[Any] = Field(default_factory=list)

    # Estimated trends
    trends_trend_variable: str = ""
    trends_variables: list[str] = Field(default_factory=list)
    trends_ci_level: float = Field(default=0.95, ge=0.001, le=0.9999)
    trends_sd: float = Field(default=1.0, ge=0.0)
    trends_contrast: bool = False
    trends_contrasts: list[Any] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _coerce_qml(cls, data: Any) -> Any:
        return _normalize_base_fields(data)


class MixedModelsLMMOptions(_BaseMixedModelsOptions):
    type: Literal["2", "3"] = "3"
    intercept_test: bool = False
    test_method: Literal[
        "satterthwaite", "kenwardRoger", "likelihoodRatioTest", "parametricBootstrap"
    ] = "satterthwaite"
    factor_contrast: Literal["sum", "treatment"] = "sum"
    bootstrap_samples: int = Field(default=500, ge=1, le=100000)
    vovk_sellke: bool = False
    plot_ci_type: Literal["model", "none", "mean", "within", "between"] = "model"

    marginal_means_df: Literal["asymptotic", "satterthwaite", "kenwardRoger"] = "asymptotic"
    marginal_means_df_estimated: bool = False
    marginal_means_comparison: bool = False
    marginal_means_comparison_with: float = 0.0
    marginal_means_p_adjustment: Literal[
        "holm", "mvt", "scheffe", "tukey", "none", "bonferroni", "hommel"
    ] = "holm"

    trends_df: Literal["asymptotic", "satterthwaite", "kenwardRoger"] = "asymptotic"
    trends_df_estimated: bool = False
    trends_comparison: bool = False
    trends_comparison_with: float = 0.0
    trends_p_adjustment: Literal[
        "holm", "mvt", "scheffe", "tukey", "none", "bonferroni", "hommel"
    ] = "holm"


class MixedModelsGLMMOptions(_BaseMixedModelsOptions):
    dependent_aggregation: str = ""
    family: Literal[
        "bernoulli", "binomial", "gaussian", "gamma", "inverseGaussian", "poisson"
    ] = "bernoulli"
    link: Literal[
        "logit", "probit", "cauchit", "cloglog", "identity", "log", "sqrt", "inverse"
    ] = "logit"
    marginal_means_response: bool = True

    type: Literal["2", "3"] = "3"
    intercept_test: bool = False
    test_method: Literal["likelihoodRatioTest", "parametricBootstrap"] = "likelihoodRatioTest"
    factor_contrast: Literal["sum", "treatment"] = "sum"
    bootstrap_samples: int = Field(default=500, ge=1, le=100000)
    vovk_sellke: bool = False
    plot_ci_type: Literal["model", "none", "mean", "within", "between"] = "model"

    marginal_means_comparison: bool = False
    marginal_means_comparison_with: float = 0.0
    marginal_means_p_adjustment: Literal[
        "holm", "mvt", "scheffe", "tukey", "none", "bonferroni", "hommel"
    ] = "holm"

    trends_comparison: bool = False
    trends_comparison_with: float = 0.0
    trends_p_adjustment: Literal[
        "holm", "mvt", "scheffe", "tukey", "none", "bonferroni", "hommel"
    ] = "holm"


class MixedModelsBLMMOptions(_BaseMixedModelsOptions):
    mcmc_burnin: int = Field(default=2000, ge=1, le=1000000)
    mcmc_samples: int = Field(default=4000, ge=2, le=1000000)
    mcmc_chains: int = Field(default=3, ge=1, le=64)
    mcmc_adapt_delta: float = Field(default=0.80, ge=0.5, le=1.0)
    mcmc_max_treedepth: int = Field(default=10, ge=5, le=30)
    estimate_type: Literal["deviation", "marginalMeans"] = "deviation"
    ci_level: float = Field(default=0.95, ge=0.001, le=0.9999)
    plot_ci_type: Literal["model", "none", "mean"] = "model"

    mcmc_diagnostics_horizontal: list[Any] = Field(default_factory=list)
    mcmc_diagnostics_vertical: list[Any] = Field(default_factory=list)
    mcmc_diagnostics_type: Literal[
        "traceplot", "scatterplot", "histogram", "density", "autocorrelation"
    ] = "traceplot"


class MixedModelsBGLMMOptions(_BaseMixedModelsOptions):
    dependent_aggregation: str = ""
    family: Literal[
        "bernoulli",
        "binomial",
        "gaussian",
        "gamma",
        "inverseGaussian",
        "poisson",
        "negativeBinomial",
        "beta",
    ] = "bernoulli"
    link: Literal[
        "logit", "probit", "cauchit", "cloglog", "identity", "log", "sqrt", "inverse"
    ] = "logit"
    marginal_means_response: bool = True

    mcmc_burnin: int = Field(default=2000, ge=1, le=1000000)
    mcmc_samples: int = Field(default=4000, ge=2, le=1000000)
    mcmc_chains: int = Field(default=3, ge=1, le=64)
    mcmc_adapt_delta: float = Field(default=0.80, ge=0.5, le=1.0)
    mcmc_max_treedepth: int = Field(default=10, ge=5, le=30)
    estimate_type: Literal["deviation", "marginalMeans"] = "deviation"
    ci_level: float = Field(default=0.95, ge=0.001, le=0.9999)
    plot_ci_type: Literal["model", "none", "mean"] = "model"

    mcmc_diagnostics_horizontal: list[Any] = Field(default_factory=list)
    mcmc_diagnostics_vertical: list[Any] = Field(default_factory=list)
    mcmc_diagnostics_type: Literal[
        "traceplot", "scatterplot", "histogram", "density", "autocorrelation"
    ] = "traceplot"
