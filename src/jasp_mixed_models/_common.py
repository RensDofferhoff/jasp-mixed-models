"""Shared helpers, D11-safe variable aliasing, design matrices, EMMs/trends, and table emitters."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import hashlib
import itertools
import math
import operator
from typing import Any, Mapping, Sequence

import numpy as np
import polars as pl
from scipy import stats

import jasp
import jasp_graphs as jg

from ._options import FAMILY_ALLOWED_LINKS, coerce_single_var, coerce_var_list, unwrap_qml


def _series_to_float64(series: pl.Series) -> np.ndarray:
    """Cast numeric, string, or integer-ordinal Categorical/Enum Polars Series to float64 safely."""
    if isinstance(series.dtype, (pl.Categorical, pl.Enum)):
        casted = series.cast(pl.String).cast(pl.Float64, strict=False)
    else:
        casted = series.cast(pl.Float64, strict=False)
    return np.asarray(casted.to_numpy(), dtype=np.float64)

INTERACTION_SEP = " \u273B "  # " ✻ "

_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _safe_eval_arithmetic(expr: str) -> float | None:
    """Safely evaluate basic arithmetic literals like `-1/2` or `0.5` without `eval`."""
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError:
        return None

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return float(_UNARY_OPS[type(node.op)](_eval(node.operand)))
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            right = _eval(node.right)
            if isinstance(node.op, ast.Div) and right == 0.0:
                raise ZeroDivisionError
            return float(_BIN_OPS[type(node.op)](_eval(node.left), right))
        raise ValueError("Unsupported AST node")

    try:
        val = _eval(tree)
        return val if math.isfinite(val) else None
    except Exception:
        return None


def norm_ci(val: Any, default: float = 0.95) -> float:
    try:
        v = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(v):
        return default
    if 1.0 < v <= 100.0:
        v /= 100.0
    return min(max(v, 0.001), 0.9999)


def vovk_sellke_mpr(p: float) -> float:
    if not math.isfinite(p) or p < 0.0:
        return float("nan")
    if p <= 0.0:
        return float("inf")
    inv_e = 1.0 / math.e
    if p >= inv_e:
        return 1.0
    return 1.0 / (-math.e * p * math.log(p))


def is_wholenumber(arr: np.ndarray, tol: float = 0.01) -> np.ndarray:
    return np.abs(arr - np.round(arr)) < tol


def format_level_value(val: Any) -> str:
    """Format factor levels cleanly (`0`/`1` ints without `.0`, strings intact)."""
    if val is None:
        return ""
    if isinstance(val, bool):
        return "TRUE" if val else "FALSE"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        if math.isfinite(fv) and fv.is_integer():
            return str(int(fv))
        return str(fv)
    return str(val)


def make_footnotes(texts: Sequence[str], prefix: str = "fn") -> list[dict[str, Any]]:
    clean = [str(t) for t in texts if t and str(t).strip()]
    return [{"id": f"{prefix}_{i}", "text": txt} for i, txt in enumerate(clean, start=1)]


# ── QML Term / Random-Effects / Contrasts Parsers ─────────────────────────────


def parse_fixed_terms(raw: Any) -> list[list[str]]:
    val = unwrap_qml(raw)
    out: list[list[str]] = []
    if val is None:
        return out
    if isinstance(val, str):
        for piece in [val]:
            comps = [c.strip() for c in piece.replace("*", ":").split(":") if c.strip()]
            if comps:
                out.append(comps)
        return out
    if not isinstance(val, list):
        return out
    for item in val:
        u = unwrap_qml(item)
        if isinstance(u, dict):
            comps_raw = (
                u.get("components")
                if "components" in u
                else u.get("variable")
                if "variable" in u
                else u.get("value")
                if "value" in u
                else None
            )
            comps_raw = unwrap_qml(comps_raw)
        else:
            comps_raw = u
        if isinstance(comps_raw, str):
            comps = [c.strip() for c in comps_raw.replace("*", ":").split(":") if c.strip()]
        elif isinstance(comps_raw, list):
            comps = []
            for x in comps_raw:
                for piece in coerce_var_list(x):
                    comps.extend(c.strip() for c in piece.replace("*", ":").split(":") if c.strip())
        else:
            comps = []
        if comps:
            out.append(comps)
    return out


def parse_term_entries(raw: Any) -> list[list[str]]:
    return parse_fixed_terms(raw)


def parse_random_effects(
    raw: Any,
    random_vars: Sequence[str],
    fixed_terms: Sequence[Sequence[str]],
) -> list[dict[str, Any]]:
    val = unwrap_qml(raw)
    out: list[dict[str, Any]] = []
    if isinstance(val, list) and len(val) > 0:
        for re_item in val:
            u = unwrap_qml(re_item)
            if not isinstance(u, dict):
                continue
            grp = coerce_single_var(u.get("value")).strip()
            if not grp:
                continue
            corrs = bool(u["correlations"]) if "correlations" in u and u["correlations"] is not None else True
            comps_raw = unwrap_qml(u.get("randomComponents"))
            comps: list[dict[str, Any]] = []
            if isinstance(comps_raw, list):
                for rc in comps_raw:
                    urc = unwrap_qml(rc)
                    if not isinstance(urc, dict):
                        continue
                    rv_raw = unwrap_qml(urc.get("value"))
                    if isinstance(rv_raw, str):
                        rv = [c.strip() for c in rv_raw.replace("*", ":").split(":") if c.strip()]
                    else:
                        rv = []
                        for piece in coerce_var_list(rv_raw):
                            rv.extend(
                                c.strip()
                                for c in piece.replace("*", ":").split(":")
                                if c.strip()
                            )
                    if rv:
                        rs = (
                            bool(urc["randomSlopes"])
                            if "randomSlopes" in urc and urc["randomSlopes"] is not None
                            else True
                        )
                        comps.append({"value": rv, "randomSlopes": rs})
            if not comps:
                comps = [{"value": ["Intercept"], "randomSlopes": True}]
            out.append({"value": grp, "correlations": corrs, "randomComponents": comps})
        if out:
            return out

    # Default maximal random effects structure when randomEffects is omitted
    default_out: list[dict[str, Any]] = []
    for rv in random_vars:
        comps = [{"value": ["Intercept"], "randomSlopes": True}]
        for ft in fixed_terms:
            comps.append({"value": list(ft), "randomSlopes": True})
        default_out.append({"value": rv, "correlations": True, "randomComponents": comps})
    return default_out


def parse_custom_contrasts(raw: Any) -> list[tuple[str, list[float]]]:
    val = unwrap_qml(raw)
    if not isinstance(val, list) or not val:
        return []
    out: list[tuple[str, list[float]]] = []
    for idx, item in enumerate(val, start=1):
        if not isinstance(item, dict) or not bool(item.get("isContrast")):
            continue
        vals_raw = item.get("values")
        if not isinstance(vals_raw, list) or not vals_raw:
            continue
        weights: list[float] = []
        valid = True
        for x in vals_raw:
            if isinstance(x, (int, float)):
                fv = float(x)
                if not math.isfinite(fv):
                    valid = False
                    break
                weights.append(fv)
            else:
                s = str(x or "").strip()
                if not s:
                    weights.append(0.0)
                else:
                    fv = _safe_eval_arithmetic(s)
                    if fv is None:
                        valid = False
                        break
                    weights.append(fv)
        if not valid or all(w == 0.0 for w in weights):
            continue
        nm = str(item.get("name") or f"Contrast {len(out) + 1}")
        out.append((nm, weights))
    return out


# ── Classic-Parity Messages ──────────────────────────────────────────────────


def msg_re_grouping(disp_names: Sequence[str]) -> str:
    if len(disp_names) == 1:
        return f"The following variable is used as a random effects grouping factor: '{disp_names[0]}'."
    joined = ", ".join(f"'{d}'" for d in disp_names)
    return f"The following variables are used as random effects grouping factors: {joined}."


def msg_omitted_1(terms: Sequence[str], grp: str) -> str:
    if len(terms) == 1:
        t = terms[0]
        return (
            f"All random slopes involving '{t}' have been removed for the random effects grouping "
            f"factor '{grp}'. -- Factor '{t}' does not vary within the levels of random effects "
            f"grouping factor '{grp}'."
        )
    ts = ", ".join(f"'{t}'" for t in terms)
    return (
        f"All random slopes involving {ts} have been removed for the random effects grouping "
        f"factor '{grp}'. -- Factors {ts} do not vary within the levels of random effects "
        f"grouping factor '{grp}'."
    )


def msg_omitted_2(terms: Sequence[str], grp: str) -> str:
    ts = ", ".join(f"'{t}'" for t in terms)
    if len(terms) == 1:
        return (
            f"Random slope of {ts} for the random effects grouping factor '{grp}' removed -- "
            f"Too few observations to estimate random slope of {ts} for random effects "
            f"grouping factor '{grp}'."
        )
    return (
        f"Random slopes of {ts} for the random effects grouping factor '{grp}' removed -- "
        f"Too few observations to estimate random slopes of {ts} for random effects "
        f"grouping factor '{grp}'."
    )


def msg_added_re(terms: Sequence[str], grp: str) -> str:
    ts = ", ".join(f"'{t}'" for t in terms)
    noun = "term was" if len(terms) == 1 else "terms were"
    return (
        "Lower order random effects terms need to be specified in presence of the higher order "
        f"random effects terms. Therefore, the following random effects {noun} added to the "
        f"'{grp}' random effects grouping factor: {ts}."
    )


def msg_missing_rows(n: int) -> str:
    if n == 1:
        return "1 observation was removed due to missing values."
    return f"{n} observations were removed due to missing values."


def msg_glmm_type(family: str, link: str) -> str:
    fam_map = {
        "bernoulli": "Bernoulli",
        "binomial": "binomial",
        "gaussian": "Gaussian",
        "gamma": "gamma",
        "inverseGaussian": "inverseGaussian",
        "poisson": "poisson",
        "negativeBinomial": "negative binomial",
        "beta": "beta",
    }
    fam_lbl = fam_map.get(family, family)
    return f"Generalized linear mixed model with {fam_lbl} family and {link} link function."


def msg_interpretability(contrast: str) -> str:
    if contrast == "treatment":
        return (
            "The intercept corresponds to the mean in the default factor category (factor level "
            "parameters are estimated with treatment contrast coding). Consequently, the estimates "
            "cannot be easily interpreted in the presence of interactions. Use estimated marginal "
            "means for obtaining estimates for each factor level/design cell or their differences."
        )
    return (
        "The intercept corresponds to the (unweighted) grand mean; for each factor with k levels, "
        "k - 1 parameters are estimated with sum contrast coding. Consequently, the estimates "
        "cannot be directly mapped to factor levels. Use estimated marginal means for obtaining "
        "estimates for each factor level/design cell or their differences."
    )


def msg_interpretability_bayesian() -> str:
    return (
        "The intercept corresponds to the (unweighted) grand mean; for each factor with k levels, "
        "k - 1 parameters are estimated with orthonormal coding proposed by Rouder et al. (2012). "
        "Consequently, the estimates cannot be directly mapped to factor levels. Use estimated "
        "marginal means for obtaining estimates for each factor level/design cell or their differences."
    )


def msg_vovk_sellke() -> str:
    return (
        "Vovk-Sellke Maximum p-Ratio: Based on a two-sided p-value, the maximum possible odds "
        "in favor of H\u2081 over H\u2080 equals 1/(-e p log(p)) for p \u2264 .37 "
        "(Sellke, Bayarri, & Berger, 2001)."
    )


def msg_p_adj(adj: str) -> str:
    if adj == "none":
        return "P-values are not adjusted."
    lbl_map = {
        "holm": "Holm",
        "hommel": "Hommel",
        "hochberg": "Hochberg",
        "mvt": "Multivariate-t",
        "tukey": "Tukey",
        "scheffe": "Scheff\u00E9",
        "bonferroni": "Bonferroni",
    }
    return f"P-values are adjusted using {lbl_map.get(adj, adj)} adjustment."


# ── Contrast Matrices & Design Matrix Helpers ─────────────────────────────────


def contr_sum(k: int) -> np.ndarray:
    """R `stats::contr.sum(k)` coding (`k x (k - 1)`)."""
    c = np.zeros((k, k - 1), dtype=np.float64)
    for j in range(k - 1):
        c[j, j] = 1.0
    c[k - 1, :] = -1.0
    return c


def contr_treatment(k: int) -> np.ndarray:
    """R `stats::contr.treatment(k)` coding (`k x (k - 1)`)."""
    c = np.zeros((k, k - 1), dtype=np.float64)
    for j in range(1, k):
        c[j, j - 1] = 1.0
    return c


def contr_bayes(k: int) -> np.ndarray:
    """Exact `BayesFactor`/`stanova` orthonormal sum-to-zero contrast (`k x (k - 1)`)."""
    q = np.zeros((k, k - 1), dtype=np.float64)
    for col in range(k - 1):
        m = float(col + 1)
        denom = math.sqrt(m * (m + 1.0))
        q[: col + 1, col] = 1.0 / denom
        q[col + 1, col] = -m / denom
    return q


def get_contrast_matrix(k: int, coding: str) -> np.ndarray:
    if coding == "treatment":
        return contr_treatment(k)
    if coding == "bayes":
        return contr_bayes(k)
    return contr_sum(k)


# ── Data Preparation, Pruning & D11 Safe Aliasing ─────────────────────────────


@dataclass
class PreparedMixedData:
    ready: bool
    hint: str = ""
    y: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    trials: np.ndarray = field(default_factory=lambda: np.ones(0, dtype=np.float64))
    rids: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    n_obs: int = 0
    n_missing: int = 0
    binomial_success: str | None = None
    orig_to_safe: dict[str, str] = field(default_factory=dict)
    safe_to_orig: dict[str, str] = field(default_factory=dict)
    safe_to_display: dict[str, str] = field(default_factory=dict)
    is_num_safe: dict[str, bool] = field(default_factory=dict)
    factor_levels_safe: dict[str, list[str]] = field(default_factory=dict)
    factor_codes_safe: dict[str, np.ndarray] = field(default_factory=dict)
    cont_vals_safe: dict[str, np.ndarray] = field(default_factory=dict)
    fixed_vars_safe: list[str] = field(default_factory=list)
    random_vars_safe: list[str] = field(default_factory=list)
    fixed_terms_safe: list[list[str]] = field(default_factory=list)
    include_intercept: bool = True
    random_specs_safe: list[dict[str, Any]] = field(default_factory=list)
    formula_notes: list[str] = field(default_factory=list)


def _dedup_and_order_terms(terms: Sequence[Sequence[str]]) -> list[list[str]]:
    seen: set[tuple[str, ...]] = set()
    unique_terms: list[tuple[int, int, list[str]]] = []
    for idx, t in enumerate(terms):
        # Preserve component order within term, canonicalize only for dedup
        key = tuple(t)
        if key not in seen and len(key) > 0:
            seen.add(key)
            unique_terms.append((len(key), idx, list(t)))
    unique_terms.sort(key=lambda item: (item[0], item[1]))
    return [t for _, _, t in unique_terms]


def _prune_random_effects(
    random_effects_safe: list[dict[str, Any]],
    *,
    factor_codes_safe: dict[str, np.ndarray],
    cont_vals_safe: dict[str, np.ndarray],
    is_num_safe: dict[str, bool],
    safe_to_display: dict[str, str],
) -> tuple[list[dict[str, Any]], list[str]]:
    specs_out: list[dict[str, Any]] = []
    notes: list[str] = []

    for re_item in random_effects_safe:
        grp = re_item["value"]
        grp_disp = safe_to_display.get(grp, grp)
        g_codes = factor_codes_safe[grp]
        n_groups = int(g_codes.max()) + 1

        temp_vars: list[list[str]] = []
        temp_rem: list[list[str]] = []
        has_int = False
        for rc in re_item["randomComponents"]:
            rv = rc["value"]
            if len(rv) == 1 and rv[0] == "Intercept":
                if rc["randomSlopes"]:
                    has_int = True
                continue
            if rc["randomSlopes"]:
                temp_vars.append(list(rv))
            else:
                temp_rem.append(list(rv))

        # Check #1: main effects that do not vary within any level of the grouping factor
        me_to_remove: list[str] = []
        for tv in temp_vars:
            if len(tv) == 1:
                me = tv[0]
                if is_num_safe.get(me, False):
                    vals = cont_vals_safe[me]
                    varies = False
                    for g in range(n_groups):
                        sub_v = vals[g_codes == g]
                        if len(sub_v) > 1 and float(np.ptp(sub_v)) > 1e-12:
                            varies = True
                            break
                else:
                    codes = factor_codes_safe[me]
                    varies = False
                    for g in range(n_groups):
                        sub_c = codes[g_codes == g]
                        if len(sub_c) > 1 and np.any(sub_c != sub_c[0]):
                            varies = True
                            break
                if not varies and me not in me_to_remove:
                    me_to_remove.append(me)

        if me_to_remove:
            rem_set = set(me_to_remove)
            temp_vars = [tv for tv in temp_vars if rem_set.isdisjoint(tv)]

        # Check #2: purely categorical random slope terms with <= 1 obs per (group, cell)
        te_to_remove: list[list[str]] = []
        for tv in temp_vars:
            if any(is_num_safe.get(p, False) for p in tv):
                continue
            # Check if any (group, *tv) cell has count > 1
            keys = [g_codes] + [factor_codes_safe[p] for p in tv]
            # Stack columns and count unique rows
            mat = np.column_stack(keys)
            _, counts = np.unique(mat, axis=0, return_counts=True)
            if np.all(counts <= 1):
                te_to_remove.append(tv)

        removed_te_final: list[list[str]] = []
        if te_to_remove:
            te_sets = [set(x) for x in te_to_remove]
            kept_after_2: list[list[str]] = []
            for tv in temp_vars:
                tv_set = set(tv)
                if any(ts.issubset(tv_set) for ts in te_sets):
                    if tv not in removed_te_final:
                        removed_te_final.append(tv)
                else:
                    kept_after_2.append(tv)
            temp_vars = kept_after_2

        # Check if lower-order terms unchecked by user must be restored because higher-order term stays
        re_added: list[list[str]] = []
        if len(temp_vars) >= 1 and temp_rem:
            kept_sets = [set(tv) for tv in temp_vars]
            for rem_t in temp_rem:
                rs = set(rem_t)
                if any(rs < ks for ks in kept_sets):
                    re_added.append(rem_t)
                    temp_vars.append(rem_t)

        re_terms = _dedup_and_order_terms(temp_vars)

        if not has_int and not re_terms:
            removed_all = [[m] for m in me_to_remove] + removed_te_final
            removed_disp = [term_disp_from_comps(t, safe_to_display) for t in removed_all]
            extra = (
                " Note that the following random effects were removed because they could not "
                f"be estimated from the data: {', '.join(repr(x) for x in removed_disp)}."
                if removed_disp
                else ""
            )
            raise ValueError(
                f"At least one random effect needs to be specified for the '{grp_disp}' "
                f"random effect grouping factor.{extra}"
            )

        if me_to_remove:
            disp_m = [term_disp_from_comps([m], safe_to_display) for m in me_to_remove]
            notes.append(msg_omitted_1(disp_m, grp_disp))
        if removed_te_final:
            disp_t = [term_disp_from_comps(t, safe_to_display) for t in removed_te_final]
            notes.append(msg_omitted_2(disp_t, grp_disp))
        if re_added:
            disp_a = [term_disp_from_comps(t, safe_to_display) for t in re_added]
            notes.append(msg_added_re(disp_a, grp_disp))

        specs_out.append(
            {
                "group_var": grp,
                "include_intercept": has_int,
                "slope_terms": re_terms,
                "correlated": bool(re_item.get("correlations", True)),
            }
        )

    return specs_out, notes


def prepare_mixed_data(
    data: jasp.Dataset,
    opts: Any,
    *,
    kind: str,
) -> PreparedMixedData:
    is_glm = kind in ("GLMM", "BGLMM")
    is_freq = kind in ("LMM", "GLMM")

    fixed_terms = parse_fixed_terms(opts.fixed_effects)
    dep_col = str(opts.dependent or "").strip()
    agg_col = str(getattr(opts, "dependent_aggregation", "") or "").strip() if is_glm else ""
    random_vars = [v for v in (opts.random_variables or []) if v]
    include_intercept = bool(opts.include_intercept) if is_freq else True

    ready = (
        bool(dep_col)
        and len(random_vars) > 0
        and (len(fixed_terms) > 0 or include_intercept)
        and (not is_glm or opts.family != "binomial" or bool(agg_col))
    )
    if not ready:
        extra: list[str] = []
        if dep_col and len(opts.fixed_variables or []) > 0 and len(random_vars) == 0:
            extra.append("This analysis requires at least one random effects grouping factor to run.")
        if is_glm and opts.family == "binomial" and not agg_col:
            extra.append(
                "The 'Binomial (aggregated)' family requires the 'Number of trials' to be specified to run."
            )
        hint = (
            " ".join(extra)
            if extra
            else "Assign a Dependent Variable, Random Effects Grouping Factor(s), and Fixed Effects to run Mixed Models."
        )
        return PreparedMixedData(ready=False, hint=hint)

    if is_glm:
        allowed_links = FAMILY_ALLOWED_LINKS.get(opts.family, ())
        if opts.link not in allowed_links:
            raise ValueError(
                f"Link '{opts.link}' is not supported for family '{opts.family}'. "
                f"Allowed links: {', '.join(allowed_links)}."
            )

    if not is_freq and (opts.mcmc_samples - 1 <= opts.mcmc_burnin):
        raise ValueError("The number of iterations must be at least 2 iterations higher than the burnin.")

    fixed_vars = list(
        dict.fromkeys(
            [v for v in (opts.fixed_variables or []) if v]
            + [c for term in fixed_terms for c in term if c]
        )
    )
    req_cols = list(
        dict.fromkeys(
            [dep_col] + ([agg_col] if agg_col else []) + fixed_vars + random_vars
        )
    )

    sub = data.select(req_cols)
    df_raw = sub.to_polars()
    base_ids = sub.base_row_ids()
    if base_ids is not None and len(base_ids) == df_raw.height:
        rids_raw = np.asarray(base_ids, dtype=np.int64)
    else:
        rids_raw = np.arange(df_raw.height, dtype=np.int64)

    # Complete-case listwise deletion (nulls and non-finite numeric values)
    df_idx = df_raw.with_columns(pl.Series("__rid_tmp", rids_raw))
    n_total = df_idx.height
    df_idx = df_idx.drop_nulls(subset=req_cols)
    finite_exprs = [
        pl.col(c).cast(pl.Float64).is_finite()
        for c in req_cols
        if df_idx.schema[c].is_numeric()
    ]
    if finite_exprs:
        df_idx = df_idx.filter(pl.all_horizontal(finite_exprs))
    rids = df_idx.get_column("__rid_tmp").to_numpy().astype(np.int64)
    df = df_idx.drop("__rid_tmp")
    n_obs = df.height
    n_missing = n_total - n_obs

    if n_obs < max(2, len(fixed_terms)):
        raise ValueError(
            "The dataset contains fewer observations than predictors (after excluding NAs/NaN/Inf)."
        )

    def _disp(col: str) -> str:
        try:
            d = data.display_name(col)
            return d if d else jg.decode_label(col)
        except Exception:
            return jg.decode_label(col)

    var_types = dict(getattr(opts, "fixed_variable_types", {}) or {})
    # Plot axes in QML only accept nominal/ordinal factors
    for pc in (
        list(opts.plot_horizontal_axis or [])
        + list(opts.plot_separate_lines or [])
        + list(opts.plot_separate_plots or [])
    ):
        if pc and pc not in var_types:
            var_types[pc] = "nominal"

    def _is_categorical_col(col: str) -> bool:
        if col in random_vars:
            return True
        vt = var_types.get(col)
        if vt in ("nominal", "ordinal"):
            return True
        if vt == "scale":
            return False
        dt = df.schema[col]
        return not dt.is_numeric()

    # Check zero-variance / single-level variables (excluding dependentAggregation)
    for cn in req_cols:
        if cn == agg_col:
            continue
        if cn == dep_col:
            if is_glm and opts.family == "bernoulli":
                u_cnt = len({format_level_value(v) for v in df.get_column(cn).to_list()})
                if u_cnt < 2:
                    raise ValueError(f"Variable '{_disp(cn)}' must have at least 2 levels.")
            else:
                arr = _series_to_float64(df.get_column(cn))
                if not np.all(np.isfinite(arr)) or float(np.var(arr, ddof=1)) == 0.0:
                    raise ValueError(f"Variable '{_disp(cn)}' has zero variance.")
            continue
        if _is_categorical_col(cn):
            u_cnt = len({format_level_value(v) for v in df.get_column(cn).to_list()})
            if u_cnt < 2:
                raise ValueError(f"Variable '{_disp(cn)}' must have at least 2 levels.")
        else:
            arr = _series_to_float64(df.get_column(cn))
            if not np.all(np.isfinite(arr)) or float(np.var(arr, ddof=1)) == 0.0:
                raise ValueError(f"Variable '{_disp(cn)}' has zero variance.")

    for fv in fixed_vars:
        if _is_categorical_col(fv):
            u_cnt = len({format_level_value(v) for v in df.get_column(fv).to_list()})
            if u_cnt >= n_obs:
                raise ValueError(
                    f"The categorical fixed effect '{_disp(fv)}' must have fewer levels than the overall number of observations."
                )

    for rv in random_vars:
        u_cnt = len({format_level_value(v) for v in df.get_column(rv).to_list()})
        if u_cnt >= n_obs:
            raise ValueError(
                f"The random effects grouping factor '{_disp(rv)}' must have fewer levels than the overall number of observations."
            )

    # Family checks & transformations
    binomial_success: str | None = None
    trials = np.ones(n_obs, dtype=np.float64)
    if is_glm:
        fam_txt = msg_glmm_type(opts.family, opts.link).rstrip(".")
        if opts.family in ("gamma", "inverseGaussian"):
            y_arr = _series_to_float64(df.get_column(dep_col))
            if np.any(y_arr <= 0.0):
                raise ValueError(f"{fam_txt} requires that the dependent variable is positive.")
        elif opts.family in ("negativeBinomial", "poisson"):
            y_arr = _series_to_float64(df.get_column(dep_col))
            if not np.all(np.isfinite(y_arr)) or np.any(y_arr < 0.0) or not np.all(is_wholenumber(y_arr)):
                raise ValueError(f"{fam_txt} requires that the dependent variable is an integer.")
            y_arr = np.round(y_arr)
        elif opts.family == "bernoulli":
            dep_s = df.get_column(dep_col)
            raw_strs = [format_level_value(v) for v in dep_s.to_list()]
            if isinstance(dep_s.dtype, pl.Enum):
                u_lvls = [lv for lv in dep_s.dtype.categories if lv in set(raw_strs)]
            elif dep_s.dtype.is_numeric():
                u_lvls = list(dict.fromkeys(format_level_value(v) for v in sorted(set(dep_s.to_list()))))
            else:
                u_lvls = sorted(set(raw_strs))
            if len(u_lvls) != 2:
                raise ValueError(
                    f"{fam_txt} requires that the dependent variable contains only two levels."
                )
            binomial_success = u_lvls[1]
            y_arr = np.array([1.0 if s == binomial_success else 0.0 for s in raw_strs], dtype=np.float64)
        elif opts.family == "binomial":
            w_arr = _series_to_float64(df.get_column(agg_col))
            y_arr = _series_to_float64(df.get_column(dep_col))
            if not np.all(np.isfinite(w_arr)) or np.any(w_arr <= 0.0) or not np.all(is_wholenumber(w_arr)):
                raise ValueError(
                    f"{fam_txt} requires that the number of trials variable is a positive integer."
                )
            if np.all(is_wholenumber(y_arr)) and np.any(y_arr > 1.0):
                if np.any(y_arr > w_arr) or np.any(y_arr < 0.0):
                    raise ValueError(
                        f"{fam_txt} requires that the number of successes is lower than the number of trials."
                    )
                y_arr = y_arr / w_arr
            if np.any((y_arr < 0.0) | (y_arr > 1.0)):
                raise ValueError(f"{fam_txt} requires that the dependent variable is between 0 and 1.")
            if not np.all(is_wholenumber(y_arr * w_arr)):
                raise ValueError(
                    f"{fam_txt} requires that the dependent variable is either the number or proportion of successes out of the number of trials."
                )
            trials = np.round(w_arr)
        elif opts.family == "beta":
            y_arr = _series_to_float64(df.get_column(dep_col))
            if not np.all(np.isfinite(y_arr)) or np.any((y_arr <= 0.0) | (y_arr >= 1.0)):
                raise ValueError(
                    f"{fam_txt} requires that the dependent variable is strictly between 0 and 1."
                )
        else:
            y_arr = _series_to_float64(df.get_column(dep_col))
    else:
        y_arr = _series_to_float64(df.get_column(dep_col))

    # Deterministic order-independent ASCII safe variable aliases (`v_<hash>`) — zero D11 tokens ever reach models!
    other_cols = [c for c in req_cols if c not in (dep_col, agg_col)]
    orig_to_safe: dict[str, str] = {dep_col: "y"}
    if agg_col:
        orig_to_safe[agg_col] = "w"
    used_safe: set[str] = set(orig_to_safe.values())
    for oc in sorted(other_cols):
        digest = hashlib.blake2b(oc.encode("utf-8"), digest_size=4).hexdigest()
        cand = f"v_{digest}"
        suffix = 1
        while cand in used_safe:
            cand = f"v_{digest}_{suffix}"
            suffix += 1
        orig_to_safe[oc] = cand
        used_safe.add(cand)

    safe_to_orig = {s: o for o, s in orig_to_safe.items()}
    safe_to_display = {s: _disp(o) for o, s in orig_to_safe.items()}

    is_num_safe: dict[str, bool] = {}
    factor_levels_safe: dict[str, list[str]] = {}
    factor_codes_safe: dict[str, np.ndarray] = {}
    cont_vals_safe: dict[str, np.ndarray] = {}

    for oc in other_cols:
        sc = orig_to_safe[oc]
        s_col = df.get_column(oc)
        if _is_categorical_col(oc):
            is_num_safe[sc] = False
            str_vals = [format_level_value(v) for v in s_col.to_list()]
            if isinstance(s_col.dtype, pl.Enum):
                lvls = list(s_col.dtype.categories)
            elif s_col.dtype.is_numeric():
                lvls = list(dict.fromkeys(format_level_value(v) for v in sorted(set(s_col.to_list()))))
            else:
                lvls = sorted(set(str_vals))
            idx_map = {lv: i for i, lv in enumerate(lvls)}
            codes = np.array([idx_map[s] for s in str_vals], dtype=np.int64)
            factor_levels_safe[sc] = lvls
            factor_codes_safe[sc] = codes
        else:
            is_num_safe[sc] = True
            cont_vals_safe[sc] = _series_to_float64(s_col)

    fixed_terms_safe = _dedup_and_order_terms(
        [[orig_to_safe[c] for c in term if c in orig_to_safe] for term in fixed_terms]
    )

    raw_re = parse_random_effects(opts.random_effects, random_vars, fixed_terms)
    random_effects_safe: list[dict[str, Any]] = []
    for re_item in raw_re:
        grp_safe = orig_to_safe.get(re_item["value"], "")
        if not grp_safe:
            continue
        rc_safe: list[dict[str, Any]] = []
        for rc in re_item["randomComponents"]:
            rv = rc["value"]
            if len(rv) == 1 and rv[0] == "Intercept":
                rc_safe.append({"value": ["Intercept"], "randomSlopes": rc["randomSlopes"]})
            else:
                sv = [orig_to_safe[c] for c in rv if c in orig_to_safe]
                if sv:
                    rc_safe.append({"value": sv, "randomSlopes": rc["randomSlopes"]})
        random_effects_safe.append(
            {
                "value": grp_safe,
                "correlations": re_item["correlations"],
                "randomComponents": rc_safe,
            }
        )

    random_specs_safe, formula_notes = _prune_random_effects(
        random_effects_safe,
        factor_codes_safe=factor_codes_safe,
        cont_vals_safe=cont_vals_safe,
        is_num_safe=is_num_safe,
        safe_to_display=safe_to_display,
    )

    return PreparedMixedData(
        ready=True,
        y=np.ascontiguousarray(y_arr, dtype=np.float64),
        trials=np.ascontiguousarray(trials, dtype=np.float64),
        rids=rids,
        n_obs=n_obs,
        n_missing=n_missing,
        binomial_success=binomial_success,
        orig_to_safe=orig_to_safe,
        safe_to_orig=safe_to_orig,
        safe_to_display=safe_to_display,
        is_num_safe=is_num_safe,
        factor_levels_safe=factor_levels_safe,
        factor_codes_safe=factor_codes_safe,
        cont_vals_safe=cont_vals_safe,
        fixed_vars_safe=[orig_to_safe[v] for v in fixed_vars if v in orig_to_safe],
        random_vars_safe=[orig_to_safe[v] for v in random_vars if v in orig_to_safe],
        fixed_terms_safe=fixed_terms_safe,
        include_intercept=include_intercept,
        random_specs_safe=random_specs_safe,
        formula_notes=formula_notes,
    )


# ── Display Label Formatters (Zero Raw Tokens / Safe Aliases) ────────────────


def term_disp_from_comps(comps: Sequence[str], safe_to_display: Mapping[str, str]) -> str:
    return INTERACTION_SEP.join(safe_to_display.get(c, c) for c in comps)


def format_effect_term(term_raw: str, safe_to_display: Mapping[str, str]) -> str:
    if term_raw in ("(Intercept)", "Intercept"):
        return "Intercept"
    parts = [p.strip() for p in term_raw.replace("*", ":").split(":") if p.strip()]
    return INTERACTION_SEP.join(safe_to_display.get(p, p) for p in parts)


def format_coef_term(
    coef_raw: str,
    safe_vars: Sequence[str],
    safe_to_display: Mapping[str, str],
) -> str:
    if coef_raw in ("(Intercept)", "Intercept"):
        return "Intercept"
    ord_vars = sorted(safe_vars, key=len, reverse=True)
    parts = coef_raw.split(":")
    formatted: list[str] = []
    for p in parts:
        matched = False
        for sv in ord_vars:
            if p == sv:
                formatted.append(safe_to_display.get(sv, sv))
                matched = True
                break
            if p.startswith(sv):
                lvl = p[len(sv) :]
                lbl = safe_to_display.get(sv, sv)
                formatted.append(f"{lbl} ({lvl})" if lvl else lbl)
                matched = True
                break
        if not matched:
            formatted.append(p)
    return INTERACTION_SEP.join(formatted)


def format_stanova_level(
    raw_var_str: str,
    safe_vars: Sequence[str],
    safe_to_display: Mapping[str, str],
) -> str:
    parts = [p.strip() for p in str(raw_var_str).split(":") if p.strip()]
    if len(parts) == 1 and "," in str(raw_var_str):
        parts = [p.strip() for p in str(raw_var_str).split(",") if p.strip()]
    ord_vars = sorted(safe_vars, key=len, reverse=True)
    cleaned: list[str] = []
    for p in parts:
        matched = False
        for sv in ord_vars:
            pref_eq = f"{sv}="
            if p.startswith(pref_eq):
                disp = safe_to_display.get(sv, sv)
                cleaned.append(f"{disp}={p[len(pref_eq) :].strip()}")
                matched = True
                break
            pref = f"{sv} "
            if p.startswith(pref):
                cleaned.append(p[len(pref) :].strip())
                matched = True
                break
            if p == sv:
                cleaned.append(safe_to_display.get(sv, sv))
                matched = True
                break
        if not matched:
            cleaned.append(p)
    return INTERACTION_SEP.join(cleaned)


def format_stanova_param_title(
    param_raw: str,
    safe_vars: Sequence[str],
    safe_to_display: Mapping[str, str],
) -> str:
    if param_raw in ("(Intercept)", "Intercept"):
        return "Intercept"
    parts = [p.strip() for p in str(param_raw).split(":") if p.strip()]
    if len(parts) == 1 and "," in str(param_raw):
        parts = [p.strip() for p in str(param_raw).split(",") if p.strip()]
    ord_vars = sorted(safe_vars, key=len, reverse=True)
    cleaned: list[str] = []
    for p in parts:
        matched = False
        for sv in ord_vars:
            pref_eq = f"{sv}="
            if p.startswith(pref_eq):
                lvl = p[len(pref_eq) :].strip()
                cleaned.append(f"{safe_to_display.get(sv, sv)}={lvl}")
                matched = True
                break
            pref = f"{sv} "
            if p.startswith(pref):
                lvl = p[len(pref) :].strip()
                cleaned.append(f"{safe_to_display.get(sv, sv)} ({lvl})")
                matched = True
                break
            if p == sv:
                cleaned.append(safe_to_display.get(sv, sv))
                matched = True
                break
        if not matched:
            cleaned.append(p)
    return INTERACTION_SEP.join(cleaned)


# ── Design Matrix & Random Block Construction (Exact Parity Across Engines) ───


@dataclass
class CompiledFixedDesign:
    X: np.ndarray
    col_names: list[str]
    term_labels: list[str]
    term_comps: list[list[str]]
    term_col_slices: list[slice]
    include_intercept: bool
    contrast_coding: str
    factor_levels: dict[str, list[str]]
    factor_contrasts: dict[str, np.ndarray]
    cont_means: dict[str, float]
    cont_sds: dict[str, float]


def build_fixed_design_matrix(
    prep: PreparedMixedData,
    contrast_coding: str = "sum",
) -> CompiledFixedDesign:
    n = prep.n_obs
    factor_contrasts: dict[str, np.ndarray] = {}
    for sv, lvls in prep.factor_levels_safe.items():
        factor_contrasts[sv] = get_contrast_matrix(len(lvls), contrast_coding)

    cont_means: dict[str, float] = {}
    cont_sds: dict[str, float] = {}
    for sv, arr in prep.cont_vals_safe.items():
        cont_means[sv] = float(np.mean(arr))
        cont_sds[sv] = float(np.std(arr, ddof=1))

    cols: list[np.ndarray] = []
    col_names: list[str] = []
    term_labels: list[str] = []
    term_comps: list[list[str]] = []
    term_col_slices: list[slice] = []

    if prep.include_intercept:
        cols.append(np.ones(n, dtype=np.float64))
        col_names.append("(Intercept)")

    for comps in prep.fixed_terms_safe:
        start_idx = len(cols)
        comp_blocks: list[list[tuple[np.ndarray, str]]] = []
        for comp in comps:
            if not prep.is_num_safe.get(comp, False):
                cmat = factor_contrasts[comp]
                codes = prep.factor_codes_safe[comp]
                lvls = prep.factor_levels_safe[comp]
                nc = cmat.shape[1]
                blk = []
                for j in range(nc):
                    cname = (
                        f"{comp}{lvls[j + 1]}" if contrast_coding == "treatment" else f"{comp}{j + 1}"
                    )
                    blk.append((cmat[codes, j], cname))
                comp_blocks.append(blk)
            else:
                comp_blocks.append([(prep.cont_vals_safe[comp], comp)])

        for combo in itertools.product(*comp_blocks):
            vec = np.ones(n, dtype=np.float64)
            names_c: list[str] = []
            for arr, cname in combo:
                vec = vec * arr
                names_c.append(cname)
            cols.append(vec)
            col_names.append(":".join(names_c))

        end_idx = len(cols)
        term_labels.append(":".join(comps))
        term_comps.append(list(comps))
        term_col_slices.append(slice(start_idx, end_idx))

    X = np.column_stack(cols) if cols else np.empty((n, 0), dtype=np.float64)
    return CompiledFixedDesign(
        X=np.ascontiguousarray(X, dtype=np.float64),
        col_names=col_names,
        term_labels=term_labels,
        term_comps=term_comps,
        term_col_slices=term_col_slices,
        include_intercept=prep.include_intercept,
        contrast_coding=contrast_coding,
        factor_levels=dict(prep.factor_levels_safe),
        factor_contrasts=factor_contrasts,
        cont_means=cont_means,
        cont_sds=cont_sds,
    )


def design_row_for_cell(
    design: CompiledFixedDesign,
    factor_levels_idx: Mapping[str, int],
    cont_values: Mapping[str, float],
) -> np.ndarray:
    """Evaluate fixed-effect design row `[1 (if intercept), ...]` for an EMM grid cell.

    Unmentioned factors average equally across all their levels; unmentioned covariates
    are fixed at their sample mean.
    """
    vals: list[float] = []
    if design.include_intercept:
        vals.append(1.0)
    for comps in design.term_comps:
        comp_vecs: list[list[float]] = []
        for comp in comps:
            if comp in design.factor_contrasts:
                cmat = design.factor_contrasts[comp]
                if comp in factor_levels_idx:
                    comp_vecs.append(cmat[factor_levels_idx[comp], :].tolist())
                else:
                    comp_vecs.append(np.mean(cmat, axis=0).tolist())
            else:
                comp_vecs.append([float(cont_values.get(comp, design.cont_means[comp]))])
        cur = [1.0]
        for cv in comp_vecs:
            cur = [a * b for a in cur for b in cv]
        vals.extend(cur)
    return np.array(vals, dtype=np.float64)


def trend_row_for_cell(
    design: CompiledFixedDesign,
    trend_var: str,
    factor_levels_idx: Mapping[str, int],
    cont_values: Mapping[str, float],
) -> np.ndarray:
    if trend_var not in design.cont_means:
        raise ValueError(f"Trend variable '{trend_var}' must be a continuous predictor in the model.")
    base = design.cont_means[trend_var]
    c0 = dict(cont_values)
    c0[trend_var] = base
    c1 = dict(cont_values)
    c1[trend_var] = base + 1.0
    r0 = design_row_for_cell(design, factor_levels_idx, c0)
    r1 = design_row_for_cell(design, factor_levels_idx, c1)
    return r1 - r0


@dataclass
class CompiledRandomBlock:
    group_var: str
    group_levels: list[str]
    group_idx: np.ndarray
    n_groups: int
    q: int
    term_names: list[str]
    z_rows: np.ndarray  # (N, q)
    correlated: bool
    parent_spec_idx: int


def build_random_blocks(
    prep: PreparedMixedData,
    contrast_coding: str = "sum",
) -> list[CompiledRandomBlock]:
    blocks: list[CompiledRandomBlock] = []
    n = prep.n_obs
    for spec_idx, spec in enumerate(prep.random_specs_safe):
        grp = spec["group_var"]
        g_levels = prep.factor_levels_safe[grp]
        g_codes = prep.factor_codes_safe[grp]
        n_groups = len(g_levels)
        correlated = bool(spec["correlated"])

        col_pairs: list[tuple[str, np.ndarray]] = []
        if spec["include_intercept"]:
            col_pairs.append(("(Intercept)", np.ones(n, dtype=np.float64)))
        # Match R `model.matrix(~ 0 + ...)` / PR #339: when intercept is omitted, the first
        # factor in the formula expands to k full indicator columns rather than k-1 contrasts.
        expanded_zero_factor = False
        for comps in spec["slope_terms"]:
            comp_blocks: list[list[tuple[np.ndarray, str]]] = []
            term_all_factors = all(not prep.is_num_safe.get(c, False) for c in comps)
            for comp in comps:
                if not prep.is_num_safe.get(comp, False):
                    codes = prep.factor_codes_safe[comp]
                    lvls = prep.factor_levels_safe[comp]
                    if (not spec["include_intercept"]) and (not expanded_zero_factor) and term_all_factors:
                        expanded_zero_factor = True
                        blk = [
                            (np.where(codes == j, 1.0, 0.0).astype(np.float64), f"{comp}{lvls[j]}")
                            for j in range(len(lvls))
                        ]
                    else:
                        cmat = get_contrast_matrix(len(lvls), contrast_coding)
                        blk = []
                        for j in range(cmat.shape[1]):
                            cname = (
                                f"{comp}{lvls[j + 1]}"
                                if contrast_coding == "treatment"
                                else f"{comp}{j + 1}"
                            )
                            blk.append((cmat[codes, j], cname))
                    comp_blocks.append(blk)
                else:
                    comp_blocks.append([(prep.cont_vals_safe[comp], comp)])
            for combo in itertools.product(*comp_blocks):
                vec = np.ones(n, dtype=np.float64)
                names_c: list[str] = []
                for arr, cname in combo:
                    vec = vec * arr
                    names_c.append(cname)
                col_pairs.append((":".join(names_c), vec))

        if correlated or len(col_pairs) == 1:
            z_mat = np.column_stack([arr for _, arr in col_pairs])
            blocks.append(
                CompiledRandomBlock(
                    group_var=grp,
                    group_levels=g_levels,
                    group_idx=g_codes,
                    n_groups=n_groups,
                    q=len(col_pairs),
                    term_names=[nm for nm, _ in col_pairs],
                    z_rows=np.ascontiguousarray(z_mat, dtype=np.float64),
                    correlated=correlated,
                    parent_spec_idx=spec_idx,
                )
            )
        else:
            for nm, arr in col_pairs:
                blocks.append(
                    CompiledRandomBlock(
                        group_var=grp,
                        group_levels=g_levels,
                        group_idx=g_codes,
                        n_groups=n_groups,
                        q=1,
                        term_names=[nm],
                        z_rows=np.ascontiguousarray(arr[:, None], dtype=np.float64),
                        correlated=False,
                        parent_spec_idx=spec_idx,
                    )
                )
    return blocks


# ── P-Value Adjustments & Inverse Links ──────────────────────────────────────


def adjust_p_values(
    pvals: np.ndarray,
    method: str,
    *,
    t_stats: np.ndarray | None = None,
    dfs: np.ndarray | None = None,
    cov_mat: np.ndarray | None = None,
    n_grid_means: int | None = None,
) -> np.ndarray:
    m = len(pvals)
    p = np.asarray(pvals, dtype=np.float64)
    if m <= 1 or method == "none":
        return np.clip(p, 0.0, 1.0)
    if method == "bonferroni":
        return np.clip(p * m, 0.0, 1.0)
    if method == "holm":
        order = np.argsort(p)
        adj = np.empty(m, dtype=np.float64)
        running_max = 0.0
        for rank, idx in enumerate(order):
            val = p[idx] * (m - rank)
            running_max = max(running_max, val)
            adj[idx] = min(running_max, 1.0)
        return adj
    if method == "hommel":
        order = np.argsort(p)
        p_s = p[order]
        if np.any(np.isnan(p_s)):
            return p.copy()
        pa = np.full(m, float(np.min(m * p_s / np.arange(1, m + 1))))
        q = pa.copy()
        for j in range(m - 1, 1, -1):
            ij = np.arange(0, m - j + 1)
            i2 = np.arange(m - j + 1, m)
            q1 = float(np.min(j * p_s[i2] / (2 + np.arange(len(i2)))))
            q[ij] = np.minimum(j * p_s[ij], q1)
            q[i2] = q[m - j]
            pa = np.maximum(pa, q)
        pa = np.maximum(pa, p_s)
        out = np.empty(m, dtype=np.float64)
        out[order] = np.clip(pa, 0.0, 1.0)
        return out
    if method == "scheffe" and t_stats is not None:
        r = max(1, (n_grid_means - 1) if (n_grid_means and n_grid_means > 1) else m)
        adj = np.empty(m, dtype=np.float64)
        for i in range(m):
            ti = abs(float(t_stats[i]))
            df_i = float(dfs[i]) if dfs is not None and math.isfinite(float(dfs[i])) else math.inf
            if math.isfinite(df_i) and df_i > 0:
                adj[i] = float(stats.f.sf((ti * ti) / r, dfn=r, dfd=df_i))
            else:
                adj[i] = float(stats.chi2.sf(ti * ti, df=r))
        return np.clip(adj, 0.0, 1.0)
    if method == "tukey" and t_stats is not None:
        k = max(2, n_grid_means if n_grid_means and n_grid_means >= 2 else m)
        adj = np.empty(m, dtype=np.float64)
        for i in range(m):
            q_val = abs(float(t_stats[i])) * math.sqrt(2.0)
            df_i = float(dfs[i]) if dfs is not None and math.isfinite(float(dfs[i])) else 1e6
            adj[i] = float(stats.studentized_range.sf(q_val, k=k, df=max(df_i, 1.0)))
        return np.clip(adj, 0.0, 1.0)
    if method == "mvt" and t_stats is not None and cov_mat is not None and cov_mat.shape == (m, m):
        # Multivariate-t probability P(max_j |T_j| >= |t_i|) via QMC Sobol sequence
        d = np.sqrt(np.maximum(np.diag(cov_mat), 1e-18))
        corr = cov_mat / np.outer(d, d)
        np.fill_diagonal(corr, 1.0)
        corr = 0.5 * (corr + corr.T)
        evals, evecs = np.linalg.eigh(corr)
        evals = np.maximum(evals, 0.0)
        sqrt_corr = evecs @ np.diag(np.sqrt(evals))
        sobol = stats.qmc.Sobol(d=m, scramble=True, seed=12345)
        u = np.clip(sobol.random_base2(m=11), 1e-6, 1.0 - 1e-6)  # 2048 QMC points
        z = stats.norm.ppf(u) @ sqrt_corr.T
        df_med = float(np.nanmedian(dfs)) if dfs is not None and np.any(np.isfinite(dfs)) else math.inf
        if math.isfinite(df_med) and df_med > 0:
            u_chi = np.clip(stats.qmc.Sobol(d=1, scramble=True, seed=54321).random_base2(m=11)[:, 0], 1e-6, 1.0 - 1e-6)
            chi = np.sqrt(stats.chi2.ppf(u_chi, df=df_med) / df_med)
            z = z / chi[:, None]
        max_abs = np.max(np.abs(z), axis=1)
        adj = np.array([float(np.mean(max_abs >= abs(float(t)))) for t in t_stats], dtype=np.float64)
        return np.clip(adj, 0.0, 1.0)

    # Fallback: Holm
    return adjust_p_values(p, "holm")


def inverse_link(link: str, eta: np.ndarray | float) -> np.ndarray | float:
    is_scalar = np.isscalar(eta)
    arr = np.asarray(eta, dtype=np.float64)
    if link == "identity":
        out = arr
    elif link == "log":
        out = np.exp(np.clip(arr, -30.0, 30.0))
    elif link == "sqrt":
        out = np.maximum(arr, 1e-8) ** 2
    elif link == "inverse":
        safe = np.where(np.abs(arr) > 1e-12, arr, 1e-12)
        out = 1.0 / safe
    elif link == "logit":
        from scipy import special
        out = special.expit(np.clip(arr, -30.0, 30.0))
    elif link == "probit":
        out = np.clip(stats.norm.cdf(np.clip(arr, -30.0, 30.0)), 1e-15, 1.0 - 1e-15)
    elif link == "cauchit":
        out = np.clip(stats.cauchy.cdf(np.clip(arr, -30.0, 30.0)), 1e-15, 1.0 - 1e-15)
    elif link == "cloglog":
        out = np.clip(-np.expm1(-np.exp(np.clip(arr, -30.0, 7.0))), 1e-15, 1.0 - 1e-15)
    else:
        raise ValueError(f"Unsupported link '{link}'")
    return float(out) if is_scalar else out


def dmu_deta(link: str, eta: np.ndarray, mu: np.ndarray) -> np.ndarray:
    if link == "identity":
        return np.ones_like(eta)
    if link == "log":
        return np.maximum(mu, 1e-15)
    if link == "sqrt":
        return 2.0 * np.sqrt(np.maximum(mu, 1e-15))
    if link == "inverse":
        return -(mu ** 2)
    if link == "logit":
        return np.maximum(mu * (1.0 - mu), 1e-15)
    if link == "probit":
        return np.maximum(stats.norm.pdf(np.clip(eta, -30.0, 30.0)), 1e-15)
    if link == "cauchit":
        return np.maximum(stats.cauchy.pdf(np.clip(eta, -30.0, 30.0)), 1e-15)
    if link == "cloglog":
        e_eta = np.exp(np.clip(eta, -30.0, 7.0))
        return np.maximum((1.0 - mu) * e_eta, 1e-15)
    raise ValueError(f"Unsupported link '{link}'")


# ── Shared Reference Grid Builder ────────────────────────────────────────────


def build_reference_grid(
    design: CompiledFixedDesign,
    focal_vars: Sequence[str],
    sd_mult: float,
) -> tuple[list[dict[str, Any]], np.ndarray, list[str]]:
    """Build `(cell_dicts, X_grid, averaged_over)` matching JASP & `jaspbayes-rs`."""
    axes: list[list[tuple[str, Any, dict[str, int], dict[str, float]]]] = []
    for v in focal_vars:
        if v in design.factor_levels:
            lvls = design.factor_levels[v]
            axes.append([(v, lv, {v: idx}, {}) for idx, lv in enumerate(lvls)])
        elif v in design.cont_means:
            m = design.cont_means[v]
            sd = design.cont_sds[v]
            vals = [m - sd_mult * sd, m, m + sd_mult * sd] if sd_mult > 0.0 else [m]
            axes.append([(v, float(x), {}, {v: float(x)}) for x in vals])
        else:
            raise ValueError(f"Variable '{v}' is not a fixed predictor in the model.")

    cells: list[dict[str, Any]] = []
    rows_x: list[np.ndarray] = []
    # Match R `expand.grid` / `emmeans` ordering: first focal variable varies fastest.
    for rev_combo in itertools.product(*axes[::-1]):
        combo = rev_combo[::-1]
        cell: dict[str, Any] = {}
        fmap: dict[str, int] = {}
        cmap: dict[str, float] = {}
        for var, val, fm, cm in combo:
            cell[var] = val
            fmap.update(fm)
            cmap.update(cm)
        cells.append(cell)
        rows_x.append(design_row_for_cell(design, fmap, cmap))

    focal_set = set(focal_vars)
    all_model_vars = list(dict.fromkeys([c for comps in design.term_comps for c in comps]))
    averaged_over = [v for v in all_model_vars if v not in focal_set]
    return cells, np.vstack(rows_x), averaged_over


def build_trend_grid(
    design: CompiledFixedDesign,
    trend_var: str,
    by_vars: Sequence[str],
    sd_mult: float,
) -> tuple[list[dict[str, Any]], np.ndarray, list[str]]:
    if trend_var not in design.cont_means:
        raise ValueError(f"Trend variable '{trend_var}' must be a continuous predictor in the model.")
    axes: list[list[tuple[str, Any, dict[str, int], dict[str, float]]]] = []
    for v in by_vars:
        if v in design.factor_levels:
            lvls = design.factor_levels[v]
            axes.append([(v, lv, {v: idx}, {}) for idx, lv in enumerate(lvls)])
        elif v in design.cont_means:
            m = design.cont_means[v]
            sd = design.cont_sds[v]
            vals = [m - sd_mult * sd, m, m + sd_mult * sd] if sd_mult > 0.0 else [m]
            axes.append([(v, float(x), {}, {v: float(x)}) for x in vals])
        else:
            raise ValueError(f"Variable '{v}' is not a fixed predictor in the model.")

    cells: list[dict[str, Any]] = []
    rows_x: list[np.ndarray] = []
    # Match R `expand.grid` / `emmeans::emtrends` ordering: first conditioning variable varies fastest.
    for rev_combo in itertools.product(*axes[::-1]):
        combo = rev_combo[::-1]
        cell: dict[str, Any] = {}
        fmap: dict[str, int] = {}
        cmap: dict[str, float] = {}
        for var, val, fm, cm in combo:
            cell[var] = val
            fmap.update(fm)
            cmap.update(cm)
        cells.append(cell)
        rows_x.append(trend_row_for_cell(design, trend_var, fmap, cmap))

    excl = set(by_vars) | {trend_var}
    all_model_vars = list(dict.fromkeys([c for comps in design.term_comps for c in comps]))
    averaged_over = [v for v in all_model_vars if v not in excl]
    return cells, np.vstack(rows_x), averaged_over


# ── Shared ResultNode Table Emitters ───────────────────────────────────────────


def emit_variance_tables(
    report: jasp.Report,
    var_corr_list: Sequence[Mapping[str, Any]],
    res_sigma: float,
    safe_vars: Sequence[str],
    safe_to_display: Mapping[str, str],
    interp_note: str,
    *,
    include_residual: bool = True,
) -> None:
    nodes: list[Any] = []
    seen_grp: dict[str, int] = {}
    for gi, vc in enumerate(var_corr_list, start=1):
        grp_disp = safe_to_display.get(vc["group_var"], vc["group_var"])
        occ = seen_grp.get(grp_disp, 0)
        seen_grp[grp_disp] = occ + 1
        grp_title_pfx = grp_disp if occ == 0 else f"{grp_disp}.{occ}"
        stds = list(vc["std_devs"])
        variances = list(vc["variances"])
        term_names = [
            format_coef_term(tn, safe_vars, safe_to_display) for tn in vc["term_names"]
        ]
        ve_rows = [
            {"variable": tn, "std": float(sd), "var": float(vr)}
            for tn, sd, vr in zip(term_names, stds, variances)
        ]
        ve_node = jasp.TableNode(
            id=f"variance_components/ve_{gi}",
            title=f"{grp_title_pfx}: Variance Estimates",
            columns=[
                jasp.TableColumn(key="variable", label="Term", type="string"),
                jasp.TableColumn(key="std", label="Std. Deviation", type="number"),
                jasp.TableColumn(key="var", label="Variance", type="number"),
            ],
            rows=ve_rows,
            footnotes=[jasp.Footnote(id=f"ve{gi}_1", text=interp_note)],
        )
        nodes.append(ve_node)

        corr = vc.get("correlations")
        if len(stds) > 1 and corr is not None and bool(vc.get("correlated", True)):
            ce_cols = [jasp.TableColumn(key="variable", label="Term", type="string")] + [
                jasp.TableColumn(key=f"v{j}", label=term_names[j - 1], type="number")
                for j in range(1, len(stds) + 1)
            ]
            ce_rows: list[dict[str, Any]] = []
            for i in range(len(stds)):
                r: dict[str, Any] = {"variable": term_names[i]}
                for j in range(len(stds)):
                    r[f"v{j + 1}"] = float(corr[i][j]) if j <= i else None
                ce_rows.append(r)
            ce_node = jasp.TableNode(
                id=f"variance_components/ce_{gi}",
                title=f"{grp_title_pfx}: Correlation Estimates",
                columns=ce_cols,
                rows=ce_rows,
                footnotes=[jasp.Footnote(id=f"ce{gi}_1", text=interp_note)],
            )
            nodes.append(ce_node)

    if include_residual and math.isfinite(res_sigma):
        nodes.append(
            jasp.TableNode(
                id="variance_components/residual",
                title="Residual Variance Estimates",
                columns=[
                    jasp.TableColumn(key="std", label="Std. Deviation", type="number"),
                    jasp.TableColumn(key="var", label="Variance", type="number"),
                ],
                rows=[{"std": float(res_sigma), "var": float(res_sigma * res_sigma)}],
            )
        )

    if nodes:
        report.section("variance_components", "Variance/Correlation Estimates", nodes)


def emit_random_effects_tables(
    report: jasp.Report,
    ranef_list: Sequence[Mapping[str, Any]],
    safe_vars: Sequence[str],
    safe_to_display: Mapping[str, str],
) -> None:
    if not ranef_list:
        return
    nodes: list[Any] = []
    for gi, item in enumerate(ranef_list, start=1):
        grp_disp = safe_to_display.get(item["group_var"], item["group_var"])
        col_lbls = [
            format_coef_term(tn, safe_vars, safe_to_display) for tn in item["term_names"]
        ]
        cols = [jasp.TableColumn(key="level", label=grp_disp, type="string")] + [
            jasp.TableColumn(key=f"col{j}", label=col_lbls[j - 1], type="number")
            for j in range(1, len(col_lbls) + 1)
        ]
        rows: list[dict[str, Any]] = []
        for lvl, vals in zip(item["group_levels"], item["estimates"]):
            row_d: dict[str, Any] = {"level": str(lvl)}
            for j, val in enumerate(vals, start=1):
                row_d[f"col{j}"] = float(val)
            rows.append(row_d)
        nodes.append(
            jasp.TableNode(
                id=f"random_effects/re_{gi}",
                title=f"{grp_disp}: Random Effect Estimates",
                columns=cols,
                rows=rows,
            )
        )
    if nodes:
        report.section("random_effects", "Random Effect Estimates", nodes)


def emit_emm_tables(
    report: jasp.Report,
    emm_res: Mapping[str, Any] | None,
    prep: PreparedMixedData,
    opts: Any,
    *,
    is_freq: bool,
    is_glm: bool,
) -> None:
    if not emm_res or not emm_res.get("rows"):
        return
    ci_lvl = norm_ci(opts.marginal_means_ci_level)
    ci_pct = f"{100.0 * ci_lvl:g}"
    ci_ot = f"{ci_pct}% CI" if is_freq else f"{ci_pct}% HPD"
    vars_safe: list[str] = list(emm_res["vars_safe"])
    rows_in: list[dict[str, Any]] = list(emm_res["rows"])
    has_contrast = bool(opts.marginal_means_contrast)
    do_comp = is_freq and bool(getattr(opts, "marginal_means_comparison", False))
    vovk = is_freq and bool(getattr(opts, "vovk_sellke", False))

    cols: list[dict[str, Any]] = []
    if has_contrast:
        cols.append({"key": "number", "label": "Row", "type": "int"})
    for v in vars_safe:
        cols.append(
            {
                "key": v,
                "label": prep.safe_to_display.get(v, v),
                "type": "number" if prep.is_num_safe.get(v, False) else "string",
            }
        )
    cols.append({"key": "estimate", "label": "Estimate" if is_freq else "Median", "type": "number"})
    if is_freq:
        cols.append({"key": "se", "label": "SE", "type": "number"})
        if not is_glm and getattr(opts, "marginal_means_df", "asymptotic") != "asymptotic":
            cols.append({"key": "df", "label": "df", "type": "number"})
    cols.append({"key": "lowerCI", "label": "Lower", "type": "number", "overtitle": ci_ot})
    cols.append({"key": "upperCI", "label": "Upper", "type": "number", "overtitle": ci_ot})
    if do_comp:
        cols.append({"key": "stat", "label": "t" if emm_res.get("stat_is_t") else "z", "type": "number"})
        cols.append({"key": "pval", "label": "p", "type": "pvalue"})
        if vovk:
            cols.append({"key": "vovkSellke", "label": "VS-MPR", "type": "number"})

    out_rows: list[dict[str, Any]] = []
    for i, r in enumerate(rows_in, start=1):
        row_d: dict[str, Any] = {}
        if has_contrast:
            row_d["number"] = i
        for v in vars_safe:
            row_d[v] = float(r[v]) if prep.is_num_safe.get(v, False) else str(r[v])
        row_d["estimate"] = float(r["estimate"])
        if is_freq:
            row_d["se"] = float(r["se"])
            if not is_glm and getattr(opts, "marginal_means_df", "asymptotic") != "asymptotic":
                row_d["df"] = float(r["df"])
        row_d["lowerCI"] = float(r["lower"])
        row_d["upperCI"] = float(r["upper"])
        if do_comp:
            row_d["stat"] = float(r["stat"])
            row_d["pval"] = float(r["pval"])
            if vovk:
                row_d["vovkSellke"] = vovk_sellke_mpr(float(r["pval"]))
        out_rows.append(row_d)

    fns: list[str] = []
    avg_over = emm_res.get("avgd_over") or []
    if avg_over:
        ao_disp = [prep.safe_to_display.get(a, a) for a in avg_over]
        fns.append(f"Results are averaged over the levels of: {', '.join(ao_disp)}.")
    if emm_res.get("df_disabled"):
        fns.append(
            "Estimation of degrees of freedom disabled (i.e., asymptotic results shown), because "
            "the number of observations is large. To force estimation, check corresponding option."
        )
    if is_glm:
        if bool(getattr(opts, "marginal_means_response", True)):
            fns.append("Results are on the response scale.")
        else:
            fns.append("Results are not on the response scale and might be misleading.")
    if do_comp:
        fns.append(
            f"P-values correspond to test of null hypothesis against {opts.marginal_means_comparison_with}."
        )
        if vovk:
            fns.append(msg_vovk_sellke())

    report.table(
        "marginal_means",
        "Estimated Marginal Means",
        columns=cols,
        rows=out_rows,
        footnotes=make_footnotes(fns, "emm"),
    )

    c_rows_in = emm_res.get("contrast_rows") or []
    if has_contrast and c_rows_in:
        est_lbl = {
            "odds.ratio": "Odds Ratio",
            "ratio": "Ratio",
        }.get(str(emm_res.get("contrast_est_name") or "estimate"), "Estimate")
        ccols: list[dict[str, Any]] = [
            {"key": "contrast", "label": "", "type": "string"},
            {"key": "estimate", "label": est_lbl, "type": "number"},
        ]
        if is_freq:
            ccols.append({"key": "se", "label": "SE", "type": "number"})
            ccols.append({"key": "df", "label": "df", "type": "number"})
        ccols.extend(
            [
                {"key": "lowerCI", "label": "Lower", "type": "number", "overtitle": ci_ot},
                {"key": "upperCI", "label": "Upper", "type": "number", "overtitle": ci_ot},
            ]
        )
        if is_freq:
            ccols.append(
                {
                    "key": "stat",
                    "label": "t" if emm_res.get("contrast_stat_is_t") else "z",
                    "type": "number",
                }
            )
            ccols.append({"key": "pval", "label": "p", "type": "pvalue"})
            if vovk:
                ccols.append({"key": "vovkSellke", "label": "VS-MPR", "type": "number"})

        c_out: list[dict[str, Any]] = []
        for cr in c_rows_in:
            rd: dict[str, Any] = {
                "contrast": str(cr["contrast"]),
                "estimate": float(cr["estimate"]),
                "lowerCI": float(cr["lower"]),
                "upperCI": float(cr["upper"]),
            }
            if is_freq:
                rd["se"] = float(cr["se"])
                rd["df"] = float(cr["df"])
                rd["stat"] = float(cr["stat"])
                rd["pval"] = float(cr["pval"])
                if vovk:
                    rd["vovkSellke"] = vovk_sellke_mpr(float(cr["pval"]))
            c_out.append(rd)

        cfns: list[str] = []
        if is_freq:
            cfns.append(msg_p_adj(opts.marginal_means_p_adjustment))
            if vovk:
                cfns.append(msg_vovk_sellke())
        if is_glm:
            cfns.append(
                "Results are on the response scale."
                if bool(getattr(opts, "marginal_means_response", True))
                else "Results are not on the response scale and might be misleading."
            )
        report.table(
            "contrasts_means",
            "Contrasts",
            columns=ccols,
            rows=c_out,
            footnotes=make_footnotes(cfns, "emmc"),
        )


def emit_trends_tables(
    report: jasp.Report,
    tr_res: Mapping[str, Any] | None,
    prep: PreparedMixedData,
    opts: Any,
    *,
    is_freq: bool,
    is_glm: bool,
) -> None:
    if not tr_res or not tr_res.get("rows"):
        return
    ci_lvl = norm_ci(opts.trends_ci_level)
    ci_pct = f"{100.0 * ci_lvl:g}"
    ci_ot = f"{ci_pct}% CI" if is_freq else f"{ci_pct}% HPD"
    vars_safe: list[str] = list(tr_res["vars_safe"])
    tr_lbl = prep.safe_to_display.get(tr_res["trend_var_safe"], tr_res["trend_var_safe"])
    rows_in: list[dict[str, Any]] = list(tr_res["rows"])
    has_contrast = bool(opts.trends_contrast)
    do_comp = is_freq and bool(getattr(opts, "trends_comparison", False))
    vovk = is_freq and bool(getattr(opts, "vovk_sellke", False))

    cols: list[dict[str, Any]] = []
    if has_contrast:
        cols.append({"key": "number", "label": "Row", "type": "int"})
    for v in vars_safe:
        cols.append(
            {
                "key": v,
                "label": prep.safe_to_display.get(v, v),
                "type": "number" if prep.is_num_safe.get(v, False) else "string",
            }
        )
    cols.append({"key": "slope", "label": f"{tr_lbl} (slope)", "type": "number"})
    if is_freq:
        cols.append({"key": "se", "label": "SE", "type": "number"})
        if not is_glm and getattr(opts, "trends_df", "asymptotic") != "asymptotic":
            cols.append({"key": "df", "label": "df", "type": "number"})
    cols.append({"key": "lowerCI", "label": "Lower", "type": "number", "overtitle": ci_ot})
    cols.append({"key": "upperCI", "label": "Upper", "type": "number", "overtitle": ci_ot})
    if do_comp:
        cols.append({"key": "stat", "label": "t" if tr_res.get("stat_is_t") else "z", "type": "number"})
        cols.append({"key": "pval", "label": "p", "type": "pvalue"})
        if vovk:
            cols.append({"key": "vovkSellke", "label": "VS-MPR", "type": "number"})

    out_rows: list[dict[str, Any]] = []
    for i, r in enumerate(rows_in, start=1):
        row_d: dict[str, Any] = {}
        if has_contrast:
            row_d["number"] = i
        for v in vars_safe:
            row_d[v] = float(r[v]) if prep.is_num_safe.get(v, False) else str(r[v])
        row_d["slope"] = float(r["slope"])
        if is_freq:
            row_d["se"] = float(r["se"])
            if not is_glm and getattr(opts, "trends_df", "asymptotic") != "asymptotic":
                row_d["df"] = float(r["df"])
        row_d["lowerCI"] = float(r["lower"])
        row_d["upperCI"] = float(r["upper"])
        if do_comp:
            row_d["stat"] = float(r["stat"])
            row_d["pval"] = float(r["pval"])
            if vovk:
                row_d["vovkSellke"] = vovk_sellke_mpr(float(r["pval"]))
        out_rows.append(row_d)

    fns: list[str] = []
    avg_over = tr_res.get("avgd_over") or []
    if avg_over:
        ao_disp = [prep.safe_to_display.get(a, a) for a in avg_over]
        fns.append(f"Results are averaged over the levels of: {', '.join(ao_disp)}.")
    if tr_res.get("df_disabled"):
        fns.append(
            "Estimation of degrees of freedom disabled (i.e., asymptotic results shown), because "
            "the number of observations is large. To force estimation, check corresponding option."
        )
    if is_glm:
        fns.append("Results are not on the response scale and might be misleading.")
    if do_comp:
        fns.append(
            f"P-values correspond to test of null hypothesis against {opts.trends_comparison_with}."
        )
        if vovk:
            fns.append(msg_vovk_sellke())

    report.table(
        "trends",
        "Estimated Trends",
        columns=cols,
        rows=out_rows,
        footnotes=make_footnotes(fns, "tr"),
    )

    c_rows_in = tr_res.get("contrast_rows") or []
    if has_contrast and c_rows_in:
        ccols: list[dict[str, Any]] = [
            {"key": "contrast", "label": "", "type": "string"},
            {"key": "estimate", "label": "Estimate", "type": "number"},
        ]
        if is_freq:
            ccols.append({"key": "se", "label": "SE", "type": "number"})
            ccols.append({"key": "df", "label": "df", "type": "number"})
        ccols.extend(
            [
                {"key": "lowerCI", "label": "Lower", "type": "number", "overtitle": ci_ot},
                {"key": "upperCI", "label": "Upper", "type": "number", "overtitle": ci_ot},
            ]
        )
        if is_freq:
            ccols.append(
                {
                    "key": "stat",
                    "label": "t" if tr_res.get("contrast_stat_is_t") else "z",
                    "type": "number",
                }
            )
            ccols.append({"key": "pval", "label": "p", "type": "pvalue"})
            if vovk:
                ccols.append({"key": "vovkSellke", "label": "VS-MPR", "type": "number"})

        c_out: list[dict[str, Any]] = []
        for cr in c_rows_in:
            rd: dict[str, Any] = {
                "contrast": str(cr["contrast"]),
                "estimate": float(cr["estimate"]),
                "lowerCI": float(cr["lower"]),
                "upperCI": float(cr["upper"]),
            }
            if is_freq:
                rd["se"] = float(cr["se"])
                rd["df"] = float(cr["df"])
                rd["stat"] = float(cr["stat"])
                rd["pval"] = float(cr["pval"])
                if vovk:
                    rd["vovkSellke"] = vovk_sellke_mpr(float(cr["pval"]))
            c_out.append(rd)

        cfns: list[str] = []
        if is_freq:
            cfns.append(msg_p_adj(opts.trends_p_adjustment))
            if vovk:
                cfns.append(msg_vovk_sellke())
        report.table(
            "contrasts_trends",
            "Contrasts (Trends)",
            columns=ccols,
            rows=c_out,
            footnotes=make_footnotes(cfns, "trc"),
        )
