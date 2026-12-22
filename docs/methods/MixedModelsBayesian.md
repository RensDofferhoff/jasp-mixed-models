# Methods Card: Bayesian Linear & Generalized Linear Mixed Models (`MixedModelsBLMM`, `MixedModelsBGLMM`)

> **Tier 2 Analysis Specification** — Maps JASP UI options, preprocessing, guardrails, tables, plots, and footnotes in `jasp-mixed-models` (`src/jasp_mixed_models/{bayesian.py, _options.py, _common.py, plots.py}`) onto the mathematical derivations in **`jaspBayesCore`** ([Chapter 06: Bayesian Linear & Generalized Linear Mixed Models](../../../../../tmp/jaspbayes-rs/docs/methods/06-mixed-models.md) and [Chapter 07: Bayesian Model Averaging & Posterior Summarization](../../../../../tmp/jaspbayes-rs/docs/methods/07-bma-posteriors.md)) and shared workflows in **`jasp-bayes`** ([`WORKFLOWS.md`](../../../../packages/jasp-bayes/docs/WORKFLOWS.md)).

- **Analysis IDs:** `MixedModelsBLMM`, `MixedModelsBGLMM`
- **Source:** `python/modules/jasp-mixed-models/src/jasp_mixed_models/{bayesian.py, _options.py, _common.py, plots.py}`
- **Core Engine:** `jaspBayesCore` (`jaspbayes_rs`) — Chapter 06 Equations `(0.1)`–`(0.3)`, `(1.1)`–`(1.3)`, `(2.1)`–`(2.4)`, `(3.1)`–`(3.3)`, `(4.1)`–`(4.3)`, `(5.1)`–`(5.5)`; Chapter 07 Equations `(5.1)`–`(5.4)` (HPD / draw summaries via `jasp_bayes`)
- **Shared Workflows:** `jasp-bayes` (`WORKFLOWS.md` Sections 1–2)
- **Reference R Implementation:** `jaspMixedModels` + `rstanarm` (`stan_lmer`, `stan_glmer`, `decov`, `VarCorr`, `ranef`), `stanova` (`stanova_lmer`, `stanova_glmer`, `contr.bayes`), `Stan`, `loo`, `posterior`, `emmeans`, `coda`, `afex` (`afex_plot`)

---

## 1. Statistical Model & Analysis Scope

Both `MixedModelsBLMM` and `MixedModelsBGLMM` fit hierarchical (generalized) linear mixed models with $G \ge 1$ random-effect grouping blocks ($g = 1, \dots, G$) in non-centered `decov` coordinates (Chapter 06, Eqs. `(0.1)`–`(0.3)`, `(1.1)`–`(1.3)`, `(2.1)`–`(2.4)`):

```math
y_i \mid \eta_i, \phi_{\mathrm{aux}} \sim \mathcal{F}\!\bigl(g^{-1}(\eta_i),\, \phi_{\mathrm{aux}}\bigr),
\qquad
\eta_i = \gamma + (x_i - \bar{x})^\top \beta + \sum_{g=1}^{G} z_{g,i}^\top b_{g, j_g(i)},
\qquad
b_{g,j} = \Theta_{L,g}\, z_{g,j},
\qquad
z_{g,j} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, I_{q_g}).
```

- **Parameterization & autoscaled `rstanarm` priors:** Both analyses always enforce `include_intercept = True` (matching `MixedModelsModel.qml` hiding `includeIntercept` because `stanova` requires a grand-mean intercept) and encode categorical fixed factors onto the orthonormal sum-to-zero subspace via deterministic normalized Helmert contrasts $Q_a$ (`Eq. (0.1)`, `@method:mixed-compile-spec`). `jaspBayesCore` applies `rstanarm` (`autoscale = TRUE`) weakly informative priors (`Eq. (0.2)`): $\gamma \sim \mathcal{N}(\mu_\gamma, s_\gamma^2)$, $\beta_j \sim \mathcal{N}(0, (2.5 y_{\mathrm{scale}} / x_{\mathrm{scale}, j})^2)$, $\phi_{\mathrm{aux}} \sim \mathrm{Exponential}(\lambda_{\mathrm{aux}})$, and `decov(1, 1, 1, 1)` (stick-breaking Dirichlet simplex + CPC $\tanh$ `LKJCholesky` correlation Cholesky + Gamma scale, `Eqs. (2.1)`–`(2.4)`, `@method:mixed-simplex-transform`, `@method:mixed-corr-cholesky`, `@method:mixed-decov-prior`, `@method:mixed-decov-vjp`).
- **`MixedModelsBLMM`:** Dispatches to `jaspbayes_rs.fit_blmm` (`Gaussian` + `Identity`). Whenever $0 < K \le 256$, $N > 4(K + 1)$, and $2K^2 \le N(1 + p + \sum_g q_g)$ ($K = 1 + p + \sum_g J_g q_g$), `jaspBayesCore` collapses the data once via parallel blocked Householder TSQR (`Eq. (3.1)`, `@method:mixed-gaussian-tsqr`), reducing every NUTS leapfrog step from $O(N)$ to $O(K^2)$.
- **`MixedModelsBGLMM`:** Dispatches to `jaspbayes_rs.fit_bglmm` across all **8 response families** and **8 link functions** with analytic partial derivatives and tail-stable Bernoulli/Binomial evaluators (`Eqs. (1.1)`–`(1.3)`, `@method:mixed-eval-obs`, `@method:mixed-eval-binomial`). For `binomial`, the `dependentAggregation` trials column is attached as `covariates["__trials_w"]` (`trials_col = "__trials_w"`).
- **Sampling & predictive criteria:** Uses domain-safe empirical initialization (`@method:mixed-safe-init`, `Eq. (3.3)`), hand-derived reverse-mode gradients (`@method:mixed-logp-and-grad`, `Eq. (3.2)`), parallel Rayon `nuts-rs` v0.19 NUTS chains (`@method:mixed-nuts-sample`, low-rank mass matrix for $3 \le D \le 128$ and diagonal otherwise), and single-pass chunked streaming WAIC + PSIS-LOO (`<= 32 MiB` bounded draw cache, `Eqs. (4.1)`–`(4.3)`, `@method:mixed-streaming-loo`, `@method:mixed-psis-gpd`).

---

## 2. QML Option Mapping & Defaults

`MixedModelsBLMMOptions` and `MixedModelsBGLMMOptions` inherit from `_BaseMixedModelsOptions` (`jasp.OptionsModel`, automatic QML `camelCase` $\leftrightarrow$ Python `snake_case` aliasing, `extra="ignore"`). `_normalize_base_fields` unwraps `{value, types}` / `{value, optionKey}` envelopes, captures UI type overrides from `fixedVariables.types` into `fixed_variable_types`, auto-populates omitted `link` from `FAMILY_DEFAULT_LINKS[family]`, and converts `PercentField` CI values in $(1, 100]$ to proportions clamped to $[0.001, 0.9999]$.

| UI / QML Option | Python Field | Default | Mathematical Role & Engine Dispatch |
|---|---|---|---|
| `dependent` | `dependent` | `""` | Single response variable (`scale` in BLMM; `nominal` for `bernoulli`, else `scale` in BGLMM). |
| `dependentAggregation` *(BGLMM)* | `dependent_aggregation` | `""` | Positive integer trial counts $n_i$; required when `family = "binomial"`, forwarded as `trials_col = "__trials_w"`. |
| `fixedVariables`, `fixedEffects` | `fixed_variables`, `fixed_effects` | `[]`, `[]` | Fixed predictors (types recorded in `fixed_variable_types`) and fixed terms parsed via `parse_fixed_terms` (`*`/`:` split, deduplicated, ordered by interaction order). |
| `includeIntercept` | `include_intercept` | `True` | Hidden in QML for Bayesian analyses; always forced to `True` in `prepare_mixed_data` (`stanova` grand-mean requirement). |
| `randomVariables`, `randomEffects` | `random_variables`, `random_effects` | `[]`, `[]` | $\ge 1$ grouping factors and per-factor `{value, correlations, randomComponents: [{value, randomSlopes}]}`. When `randomEffects` is omitted, defaults to the maximal design-justified structure (intercept + all fixed terms, `correlations = True`) before pruning (`Eq. (0.3)`). `correlations = False` splits $q_g > 1$ into independent 1D blocks (`||`). |
| `family`, `link` *(BGLMM)* | `family`, `link` | `"bernoulli"`, `"logit"` | Selects family and validated link (see Family/Link table below; `Eq. (1.1)`). |
| `mcmcBurnin`, `mcmcSamples` | `mcmc_burnin`, `mcmc_samples` | `2000`, `4000` | Warmup (`warmup`, `1 <= v <= 1e6`, QML `min: 100`) and **total** iterations per chain (`iter`, `2 <= v <= 1e6`, QML `min: burnin + 100`), yielding `iter - warmup` post-warmup draws per chain (`2000` default). |
| `mcmcChains` | `mcmc_chains` | `3` | Parallel Rayon NUTS chains (`chains`, `1 <= v <= 64`); also sets the ESS diagnostic threshold `100 * mcmc_chains`. |
| `mcmcAdaptDelta`, `mcmcMaxTreedepth` | `mcmc_adapt_delta`, `mcmc_max_treedepth` | `0.80`, `10` | NUTS dual-averaging target acceptance (`[0.5, 1.0]`) and binary tree depth cap (`[5, 30]`). |
| `estimateType` *(UI: Show)* | `estimate_type` | `"deviation"` | Controls `Model Summary` (`stanova`) tables and MCMC diagnostic plots: `"deviation"` ($x_{\mathrm{cell}} - x_{\mathrm{grand}}$, `diff_intercept = True`) vs. `"marginalMeans"` ($x_{\mathrm{cell}}$, `diff_intercept = False`); continuous terms always report conditional slopes (`Eq. (5.4)`). |
| `ciLevel` | `ci_level` | `0.95` | Equal-tailed R Type 7 CrI width for `Model Summary` and `Fixed Effects Estimates`. Rust always caches at `0.95`; other levels recompute directly from cached `fixed_draws` without re-sampling. |
| `modelSummary`, `fixedEffectEstimate` | `model_summary`, `fixed_effect_estimate` | `False`, `False` | Emits `Fit Statistics` (WAIC & PSIS-LOO) + `Sample sizes`, and `Fixed Effects Estimates` on rotated R `stanova::contr.bayes` parameters. |
| `varianceCorrelationEstimate`, `randomEffectEstimate` | `variance_correlation_estimate`, `random_effect_estimate` | `False`, `False` | Emits `VarCorr` variance/correlation tables + residual variance, and `ranef` posterior mean random-effect tables (`Eq. (5.3)`). |
| `setSeed`, `seed` | `set_seed`, `seed` | `False`, `1` | `True` $\to$ caches via `@jasp.step(cache="always")` using `int(seed) & 0xFFFFFFFF`; `False` $\to$ bypasses CAS and runs fresh entropy (`SeedSequence().entropy`). |
| `mcmcDiagnosticsHorizontal`, `mcmcDiagnosticsVertical`, `mcmcDiagnosticsType` | `mcmc_diagnostics_horizontal`, `mcmc_diagnostics_vertical`, `mcmc_diagnostics_type` | `[]`, `[]`, `"traceplot"` | `stanova`-projected chain diagnostic plots: `"traceplot"`, `"scatterplot"` (uses horizontal & vertical terms), `"histogram"`, `"density"`, `"autocorrelation"`. |
| `plotHorizontalAxis`, `plotSeparateLines`, `plotSeparatePlots`, `plotBackgroundData` | `plot_horizontal_axis`, `plot_separate_lines`, `plot_separate_plots`, `plot_background_data` | `[]` | Categorical/ordinal fixed factors for effects plot axes/traces/panels and RE grouping factor(s) for cluster-mean background aggregation (`emit_effects_plots`). |
| `plotCiType`, `plotCiLevel`, `plotEstimatesTable` | `plot_ci_type`, `plot_ci_level`, `plot_estimates_table` | `"model"`, `0.95`, `False` | `"model"` (Bayesian `emmeans` posterior median + HPD, response scale for BGLMM), `"none"` (model medians, no bars), or `"mean"` (cluster-mean $\pm t_{1-\alpha/2, n-1}\mathrm{SE}$); optional numerical summary table. |
| `plotLevelsBy*`, `plotBackgroundElement`, `plotTransparency`, `plotJitter*`, `plotElementWidth`, `plotDodge`, `plotLegendPosition`, `plotRelativeSizeData`, `plotWidth`, `plotHeight` | `plot_levels_by_*`, `plot_background_element`, `plot_transparency`, `plot_jitter_*`, `plot_element_width`, `plot_dodge`, `plot_legend_position`, `plot_relative_size_data`, `plot_width`, `plot_height` | shape/linetype `True`, `"jitter"`, `0.7`, `0.1`/`0.0`, `1.0`, `0.3`, `"none"`, `1.0`, `480`, `320` | Vega-Lite v6 effects plot layers (`"jitter"`, `"violin"`, `"boxplot"`, `"count"`; schema also accepts `"beeswarm"`, `"boxjitter"`), dimensions clamped to `[320, 900]` $\times$ `[240, 700]`. *(`plotTheme`, `plotBackgroundColor`, and `plotRelativeSizeText` are accepted for QML compatibility; Vega-Lite specs remain theme-free.)* |
| `marginalMeansTerms`, `marginalMeansCiLevel`, `marginalMeansSd`, `marginalMeansResponse` *(BGLMM)*, `marginalMeansContrast`, `contrasts` | `marginal_means_terms`, `marginal_means_ci_level`, `marginal_means_sd`, `marginal_means_response`, `marginal_means_contrast`, `contrasts` | `[]`, `0.95`, `1.0`, `True`, `False`, `[]` | Posterior median & shortest-interval HPD on reference grid (`_compute_bayes_emm`, `Eq. (5.5)`); `marginalMeansResponse = True` back-transforms draw-by-draw via `inverse_link` before summarizing or applying custom AST-parsed linear contrasts (`parse_custom_contrasts`). |
| `trendsTrendVariable`, `trendsVariables`, `trendsCiLevel`, `trendsSd`, `trendsContrast`, `trendsContrasts` | `trends_trend_variable`, `trends_variables`, `trends_ci_level`, `trends_sd`, `trends_contrast`, `trends_contrasts` | `""`, `[]`, `0.95`, `1.0`, `False`, `[]` | Posterior median & shortest-interval HPD of conditional slopes $\partial\eta / \partial x_{\mathrm{trend}}$ on the linear/link scale (`_compute_bayes_trends`, `Eq. (5.5)`) with optional linear contrasts. |

### `MixedModelsBGLMM` Family & Link Dispatch (`_options.py`, `prepare_mixed_data`)

| `family` | Default `link` | Allowed `link` Values | Response Domain & Preprocessing (`prepare_mixed_data`) |
|---|---|---|---|
| `bernoulli` | `logit` | `logit`, `probit`, `cauchit`, `cloglog`, `log` | Exactly 2 unique levels; preserves `pl.Enum` order (else sorted numeric / lexicographic), coding the 2nd level as `1.0` (success) and 1st as `0.0`. |
| `binomial` | `logit` | `logit`, `probit`, `cauchit`, `cloglog`, `log` | Positive integer `dependentAggregation` trials $w_i$ (tol `0.01`); accepts integer counts $0 \le y_i \le w_i$ (converted to $y_i / w_i$ when all whole and any $> 1$) or proportions $y_i \in [0, 1]$ with $y_i w_i$ whole (tol `0.01`). |
| `gaussian` | `identity` | `identity`, `log`, `inverse` | Any finite numeric values with strictly positive sample variance. |
| `gamma` | `log` | `identity`, `log`, `inverse` | Strictly positive $y_i > 0$. |
| `inverseGaussian` | `log` | `identity`, `log`, `inverse` | Strictly positive $y_i > 0$. |
| `poisson` | `log` | `identity`, `log`, `sqrt` | Finite non-negative integers ($y_i \ge 0$, tol `0.01`, rounded via `np.round`). |
| `negativeBinomial` | `log` | `identity`, `log`, `sqrt` | Finite non-negative integers ($y_i \ge 0$, tol `0.01`, rounded via `np.round`). |
| `beta` | `logit` | `logit`, `probit`, `cauchit`, `cloglog` | Strictly open interval $y_i \in (0, 1)$. |

---

## 3. Preprocessing, Level Ordering, Guardrails & Caching

1. **Ready check & hints:** Requires non-empty `dependent`, $\ge 1$ `randomVariables`, and (for BGLMM `binomial`) non-empty `dependentAggregation`. Intercept-only models (`fixedEffects = []`) are valid because `include_intercept` is always `True`. Incomplete selections return an info callout (`id = "hint"`).
2. **Strict complete-case listwise deletion:** Selects unique required columns (`dependent`, optional `dependentAggregation`, all `fixedVariables` / `fixedEffects` components, `randomVariables`), drops rows with any null (`drop_nulls`), and filters all numeric columns with `is_finite()`, retaining original `base_row_ids` for interactive Effects Plot point selection and counting `n_missing` for the missing-rows footnote.
3. **Variable typing, cardinality & iteration guards:**
   - Rejects invalid `(family, link)` pairs and rejects `mcmc_samples - 1 <= mcmc_burnin` (must yield $\ge 2$ post-warmup draws per chain).
   - Rejects `n_obs < max(2, len(fixed_terms))`, zero-variance continuous variables (including non-`bernoulli` responses), categorical variables with $< 2$ unique observed levels, and any categorical fixed predictor or random grouping factor with levels $\ge n_{\mathrm{obs}}$.
   - Resolves categorical vs. continuous typing via: random variables $\to$ always categorical; else explicit `fixedVariableTypes` (`nominal`/`ordinal` vs. `scale`); untyped variables placed on Effects Plot axes/lines/panels default to `nominal`; otherwise Polars `not dtype.is_numeric()`.
4. **D11-safe deterministic aliasing & factor-level preservation:** Maps `dependent -> "y"`, `dependentAggregation -> "w"`, and sorted remaining variables to deterministic `v_<blake2b4>` ASCII tokens before Rust dispatch. All rendered table/plot labels decode via `data.display_name` / `jg.decode_label` with interaction separator `" ✻ "`. Factor levels preserve Arrow `pl.Enum` category order (numeric order for numeric columns, lexicographic for raw strings), forwarded explicitly via `factor_levels` to `fit_blmm` / `fit_bglmm` and verified/reordered in `summary["ranef"]`.
5. **Random-slope estimability pruning & marginality restoration (`_prune_random_effects`, `@method:mixed-prune-slopes`):** Applied per grouping factor in Python before dispatch (and mirrored in Rust with `prune_inestimable_slopes = True`):
   - *Within-group variation check:* Drops any random main effect (and all higher-order random interactions containing it) that does not vary within at least one group (`ptp > 1e-12` for continuous, $> 1$ level for categorical), recording `msg_omitted_1`.
   - *Pure-categorical replication check:* Drops any purely categorical random slope term (and higher-order supersets) where every `(group, cell)` has $\le 1$ observation, recording `msg_omitted_2`.
   - *Lower-order restoration:* Restores any user-unchecked lower-order random slope whose strict higher-order superset survives pruning (`msg_added_re`).
   - Raises `ValueError` if neither a random intercept nor any random slope survives for a grouping factor.
6. **Interactive row caps, CAS caching & cooperative cancellation:**
   - Overridable soft caps (`jasp.check_limit`, `step_id = "bayesian_mixed_model"`): **`150,000` rows** for `MixedModelsBLMM` (`BAYESIAN_LMM_MAX_ROWS`) and **`25,000` rows** for `MixedModelsBGLMM` (`BAYESIAN_GLMM_MAX_ROWS`).
   - **Seed-conditional CAS caching:** When `setSeed = True`, invokes `@jasp.step(cache="always")` `_fit_bayes_step` returning pickle-safe primitives/arrays (`summary`, `fixed_names`, `fixed_draws`, `fixed_draws_stanova`, `design`, `link`); changing display tables, `estimateType`, `ciLevel`, EMMs, Trends, Contrasts, Effects Plots, or MCMC Diagnostics reuses cached draws with zero re-sampling. When `setSeed = False`, deliberately bypasses CAS and calls `_fit_bayes_impl(..., seed=None)` directly with fresh OS entropy.
   - **Progress & cancellation:** `_fit_bayes_impl` passes a `threading.Lock`-synchronized `progress_callback` (bound via `contextvars.copy_context()`) mapping NUTS sampling to `0–85%` and streaming WAIC/LOO to `85–100%` inside `jasp.progress(..., min_interval_s=0.15)`, calling `jasp.check_cancelled()` on every tick.

---

## 4. Tables, Plots & Auxiliary Formulas

### Report Tables & Exact Footnote Triggers

1. **`stanova` section — *Model Summary* (`stanova/term_1` … `stanova/term_K`):** Always emitted (one table for `Intercept`, plus one per fixed term). Columns: `[Level (omitted for Intercept & 1-row terms), Estimate, SE, Lower, Upper ("<ci>% CI"), R-hat, ESS (bulk), ESS (tail)]`, reporting posterior mean, $\text{MAD-SD} = 1.4826 \cdot \mathrm{median}(\lvert x - \mathrm{median}(x)\rvert)$ (`Eq. (5.2)`), equal-tailed Type 7 quantiles at `ciLevel`, and Vehtari et al. (2021) folded split $\hat{R}$, Bulk-ESS, and Tail-ESS (`Eq. (5.1)`, `@method:mixed-vehtari-diagnostics`, `@method:mixed-stanova-tables`).
   - **Global diagnostic footnotes attached to every `stanova` table:** Aggregates `max_rhat` and `min_ess` across Rust `diagnostics` (fixed effects, auxiliary parameter, RE SDs), rotated `fixed_effects`, and all `stanova` rows:
     - Grouping factor list (`msg_re_grouping`).
     - `divergences != 0`: HMC validity warning (suggesting higher `Adapt delta`).
     - `n_low_bfmi_chains != 0` ($\mathrm{BFMI} < 0.2$, `Eq. (5.2)`): low BFMI warning (suggesting higher `Burnin` and `Samples`).
     - `max_treedepth_hits != 0`: HMC inefficiency note (`max_treedepth` hits).
     - `isnan(max_rhat)` or `max_rhat > 1.01`: convergence warning (`largest R-hat > 1.01`).
     - `isnan(min_ess)` or `min_ess < 100 * mcmc_chains`: low accuracy warning (`smallest ESS < 100 * chains`).
     - Random-slope pruning/restoration notes (`prep.formula_notes`), missing-row count (`prep.n_missing > 0`), BGLMM family/link note, and Bernoulli success-level note (`"'<level>' level coded as success."`).
2. **`fit_summary` section — *Model summary* (`modelSummary = True`):**
   - `fit_summary/fit_statistics` (*Fit Statistics*): `[WAIC, SE (WAIC), LOO, SE (LOO)]` (`Eqs. (4.1)`–`(4.3)`). Footnotes trigger when `n_bad_waic > 0` ($p_{\mathrm{waic},i} > 0.4$, recommending LOO) and/or `n_bad_loo > 0` (Pareto $\hat{k}_i > 0.7$).
   - `fit_summary/sample_sizes` (*Sample sizes*): `[Observations, <grouping factor 1>, ...]` under overtitle `"Levels of RE grouping factors"`.
3. **`fixed_effects` (*Fixed Effects Estimates*, `fixedEffectEstimate = True`):** Columns `[Term, Estimate, SE, Lower, Upper ("<ci>% CI"), R-hat, ESS]`, reporting posterior **mean**, sample **SD** (not MAD-SD), equal-tailed CrI, and Vehtari $\hat{R}$ / Bulk-ESS, with the Rouder et al. (2012) orthonormal-coding interpretability footnote.
4. **`variance_components` section — *Variance/Correlation Estimates* (`varianceCorrelationEstimate = True`):** Per grouping factor, `<grp>: Variance Estimates` (`[Term, Std. Deviation, Variance]`) and (when $q_g > 1$ and `correlated = True`) lower-triangular `<grp>: Correlation Estimates` derived from posterior mean covariance $\bar{\Sigma}_g$ (`Eq. (5.3)`, `@method:mixed-varcorr-ranef`), plus `Residual Variance Estimates` (`[Std. Deviation, Variance]` from $\bar{\sigma}$ in BLMM / BGLMM Gaussian, or fixed `1.0` placeholder in non-Gaussian BGLMM).
5. **`random_effects` section — *Random Effect Estimates* (`randomEffectEstimate = True`):** Per grouping factor, `<grp>: Random Effect Estimates` listing posterior means $\bar{b}_{g,j}$ (`Eq. (5.3)`) ordered by `factor_levels_safe`.
6. **`marginal_means` (*Estimated Marginal Means*) & `contrasts_means` (*Contrasts*):** Emitted when `marginalMeansTerms` is non-empty (`_compute_bayes_emm`, `Eq. (5.5)`, `@method:mixed-emmeans-emtrends`). Columns: `[Row (if contrast), <focal vars...>, Median, Lower, Upper ("<ci>% HPD")]` via `jasp_bayes.summarize_posterior_draws` (shortest-interval Chen–Shao HPD, Chapter 06 `Eq. (5.2)` / Chapter 07 `Eqs. (5.1)`–`(5.4)`). Reference grid follows R `expand.grid` order (first focal variable varies fastest; continuous focal variables at $\bar{x} + \lbrace -1, 0, +1 \rbrace \cdot f_{\mathrm{sd}} \cdot \widehat{\mathrm{SD}}(x)$ if $f_{\mathrm{sd}} > 0$, else $\bar{x}$; unmentioned factors averaged equally and unmentioned covariates at sample means). BGLMM applies clipped `inverse_link` draw-by-draw when `marginalMeansResponse = True` prior to HPD and linear contrasts (`val_draws @ w_vec`). Footnotes report `avgd_over` variables and BGLMM response vs. linear scale.
7. **`trends` (*Estimated Trends*) & `contrasts_trends` (*Contrasts (Trends)*):** Emitted when both continuous `trendsTrendVariable` and `trendsVariables` are non-empty (`_compute_bayes_trends`, `Eq. (5.5)`). Columns: `[Row (if contrast), <conditioning vars...>, <trendVar> (slope), Lower, Upper ("<ci>% HPD")]` on the linear/link scale ($d_{\mathrm{trend}} = x(\bar{x}_v + 1) - x(\bar{x}_v)$); BGLMM always attaches `"Results are not on the response scale and might be misleading."`.

### Auxiliary Python Post-Processing & Plots

- **Orthogonal basis rotation for `Fixed Effects Estimates` (`_rotate_draws_to_stanova`):** Maps `jaspbayes_rs` Helmert fixed draws $B_{\mathrm{Helmert}}$ onto the R `stanova::contr.bayes` eigenvector basis $E_k$ (descending eigenvectors of $I_k - \frac{1}{k}\mathbf{1}\mathbf{1}^\top$ via `scipy.linalg.eigh(..., driver="evr")`) using the block-diagonal orthogonal matrix $R = \mathrm{diag}(1, R_1, \dots, R_T)$ with:
```math
R_t = \bigotimes_{c \in t} \bigl(Q_{k_c}^\top E_{k_c}\bigr) \quad (\text{scalar } 1 \text{ for continuous } c),
\qquad
B_{\mathrm{stanova}} = B_{\mathrm{Helmert}} R,
```
  then recomputes mean, SD, equal-tailed CrI, and FFT-based Vehtari folded split $\hat{R}$ / Bulk-ESS (`_vehtari_rhat_bulk_ess`, for $j > 0$). All `stanova`, `emmeans`, `emtrends`, and `VarCorr` summaries are invariant to this orthogonal rotation.
- **MCMC Sampling Diagnostics (`emit_diagnostic_plots`):** Evaluates `stanova`-projected chains matching `estimateType` for `mcmcDiagnosticsHorizontal` (and `mcmcDiagnosticsVertical` for `scatterplot`), rendering Vega-Lite v6 `traceplot` (`jg.trace_plot`), per-chain `scatterplot`, pooled `histogram` (`jg.histogram`), per-chain 128-point Gaussian KDE `density`, or mean cross-chain `autocorrelation` up to lag $\min(30, N_{\mathrm{draw}} - 1)$.
- **Effects Plots (`emit_effects_plots`):** Aggregates raw `y` per `(bg_id, panel, x, trace)` cluster for selectable background layers (`jitter`, 64-point KDE `violin` requiring $\ge 3$ background levels, Tukey $1.5\times\mathrm{IQR}$ `boxplot`, `count`) and overlays foreground cell summaries (`plotCiType = "model"` / `"none"` via `_compute_bayes_emm` posterior medians and HPD intervals at `plotCiLevel` with `response_scale = is_glm`; `"mean"` via empirical cluster mean $\pm t_{1-\alpha/2, n-1} s/\sqrt{n}$), plus optional `plots/estimates_table`.

---

## 5. Known Differences vs. `jaspMixedModels` R & `rstanarm` / `brms` / `stanova` / `loo` / `posterior` / `emmeans`

| Area | `jaspMixedModels` R + `rstanarm` / `stanova` / `loo` / `posterior` | `jasp-mixed-models` + `jaspBayesCore` |
|---|---|---|
| **HMC Sampler, Gradients & TSQR** | Compiles `rstanarm` Stan C++ autodiff graphs ($O(N)$ per leapfrog step) with diagonal mass-matrix adaptation. | Hand-derived analytic gradients (`Eqs. (1.2)`–`(2.4)`, `(3.2)`), exact parallel Householder TSQR collapse to $O(K^2)$ for Gaussian+Identity (`Eq. (3.1)`), and `nuts-rs` v0.19 low-rank mass-matrix adaptation for $3 \le D \le 128$ (`Eq. (3.3)`). |
| **Orthonormal Contrast Basis** | Samples directly in platform-dependent `eigen(I - 1/k)` `stanova::contr.bayes` coordinates. | Samples in deterministic normalized Helmert contrasts (`Eq. (0.1)`) and orthogonally rotates `Fixed Effects Estimates` draws into `scipy.linalg.eigh` `stanova::contr.bayes` coordinates (`_rotate_draws_to_stanova`). |
| **Streaming PSIS-LOO vs. `loo::loo`** | Materializes full $S \times N$ log-likelihood matrix and scales tail size $M$ by per-observation `relative_eff`. | Streams in 512-row Rayon chunks with a `<= 32 MiB` cache and fixes $r_{\mathrm{eff}} = 1.0$ (`Eqs. (4.1)`–`(4.3)`). |
| **ESS Autocorrelation Estimator** | `posterior::ess_bulk`/`ess_tail` uses FFT with Vehtari et al. (2021) odd-lag subtraction. | `jaspBayesCore` evaluates biased autocovariances on demand (`Eq. (5.1)`); `_vehtari_rhat_bulk_ess` on rotated `Fixed Effects Estimates` ($j > 0$) uses FFT autocorrelation with `tau >= 1 / log10(max(S_tot, 10))`. |
| **CAS Caching, Row Caps & Cancellation** | JASP R state cache with `set.seed()`, no row cap, no mid-chain Stan cancellation. | `@jasp.step(cache="always")` caches **only when `setSeed = True`** (`setSeed = False` draws fresh entropy uncached); enforces overridable row soft caps (`150,000` BLMM / `25,000` BGLMM) and streams cooperative progress/cancellation. |
| **Prior Hierarchy vs. `brms`** | `brms` defaults to improper flat fixed priors and half-Student $t$ random-effect SD priors. | Follows `jaspMixedModels` / `rstanarm` (`autoscale = TRUE` Normal fixed priors, Exponential aux priors, `decov(1, 1, 1, 1)`, `Eq. (0.2)`). |
| **Documented Implementation Notes** | `stanova` titles continuous terms `(trend)` regardless of `estimateType`; `afex_plot` applies `ggplot2` themes directly. | (1) Under `estimateType = "deviation"`, `Model Summary` titles non-intercept 1-row continuous terms `<var> (differences from intercept)` although the reported value is the conditional slope (`Eq. (5.4)`). (2) Non-Gaussian BGLMM `Residual Variance Estimates` displays a fixed `1.0` placeholder rather than auxiliary shape/precision/dispersion parameters. (3) Effects plots emit theme-free Vega-Lite v6 specs (`plotTheme`, `plotBackgroundColor`, and `plotRelativeSizeText` are accepted without overriding frontend themes). |
