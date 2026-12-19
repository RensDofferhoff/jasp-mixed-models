"""Pure NumPy/SciPy PIRLS + Laplace / AGHQ GLMM solver across JASP families & links."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np
from scipy import linalg, optimize, sparse, special, stats

import jasp

from ._common import CompiledFixedDesign, CompiledRandomBlock, dmu_deta, inverse_link
from ._lmm_engine import (
    _apply_lambda_left_right_sym,
    _apply_lambda_right,
    _build_sparse_Z,
    _select_full_rank_cols,
    _theta_spec,
    _unpack_T_list,
)


@dataclass
class GlmmFitResult:
    beta: np.ndarray
    vcov: np.ndarray
    sigma: float  # dispersion scale (1.0 for bernoulli/binomial/poisson)
    theta: np.ndarray
    u: np.ndarray
    b: np.ndarray
    eta: np.ndarray
    mu: np.ndarray
    deviance: float
    loglik: float
    df_model: int
    aic: float
    bic: float
    n_obs: int
    family: str
    link: str
    keep_cols: np.ndarray
    col_names: list[str]
    var_corr: list[dict[str, Any]]
    ranef: list[dict[str, Any]]
    is_singular: bool
    converged: bool
    conv_messages: list[str]
    blocks: list[CompiledRandomBlock]


def _family_variance(family: str, mu: np.ndarray) -> np.ndarray:
    if family == "gaussian":
        return np.ones_like(mu)
    if family in ("bernoulli", "binomial"):
        return np.maximum(mu * (1.0 - mu), 1e-12)
    if family == "poisson":
        return np.maximum(mu, 1e-12)
    if family == "gamma":
        return np.maximum(mu * mu, 1e-12)
    if family == "inverseGaussian":
        return np.maximum(mu ** 3, 1e-12)
    raise ValueError(f"Unsupported GLMM family '{family}'")


def _clamp_mu(family: str, link: str, eta: np.ndarray) -> np.ndarray:
    mu = np.asarray(inverse_link(link, eta), dtype=np.float64)
    if family in ("bernoulli", "binomial"):
        return np.clip(mu, 1e-12, 1.0 - 1e-12)
    if family in ("poisson", "gamma", "inverseGaussian"):
        return np.maximum(mu, 1e-12)
    return mu


def _dev_resids_sum(family: str, y: np.ndarray, mu: np.ndarray, w: np.ndarray) -> float:
    if family == "gaussian":
        return float(np.sum(w * (y - mu) ** 2))
    if family in ("bernoulli", "binomial"):
        mu_c = np.clip(mu, 1e-15, 1.0 - 1e-15)
        t1 = np.where(y > 0.0, y * np.log(np.maximum(y, 1e-15) / mu_c), 0.0)
        t0 = np.where(y < 1.0, (1.0 - y) * np.log(np.maximum(1.0 - y, 1e-15) / (1.0 - mu_c)), 0.0)
        return float(2.0 * np.sum(w * (t1 + t0)))
    if family == "poisson":
        mu_c = np.maximum(mu, 1e-15)
        t = np.where(y > 0.0, y * np.log(np.maximum(y, 1e-15) / mu_c), 0.0)
        return float(2.0 * np.sum(w * np.maximum(t - (y - mu_c), 0.0)))
    if family == "gamma":
        mu_c = np.maximum(mu, 1e-15)
        y_c = np.maximum(y, 1e-15)
        return float(2.0 * np.sum(w * np.maximum(-np.log(y_c / mu_c) + (y_c - mu_c) / mu_c, 0.0)))
    if family == "inverseGaussian":
        mu_c = np.maximum(mu, 1e-15)
        y_c = np.maximum(y, 1e-15)
        return float(np.sum(w * ((y_c - mu_c) ** 2) / (y_c * (mu_c ** 2))))
    raise ValueError(f"Unsupported GLMM family '{family}'")


def _data_loglik(
    family: str,
    y: np.ndarray,
    mu: np.ndarray,
    w: np.ndarray,
    drsum: float,
    const_term: float,
) -> tuple[float, float]:
    """Return `(log_lik_data, dispersion_hat)` matching R `family$aic` & `lme4::logLik`."""
    n = len(y)
    if family == "bernoulli":
        mu_c = np.clip(mu, 1e-15, 1.0 - 1e-15)
        ll = float(np.sum(y * np.log(mu_c) + (1.0 - y) * np.log(1.0 - mu_c)))
        return ll, 1.0
    if family == "binomial":
        mu_c = np.clip(mu, 1e-15, 1.0 - 1e-15)
        k = np.round(y * w)
        ll = float(const_term + np.sum(k * np.log(mu_c) + (w - k) * np.log(1.0 - mu_c)))
        return ll, 1.0
    if family == "poisson":
        mu_c = np.maximum(mu, 1e-15)
        ll = float(const_term + np.sum(y * np.log(mu_c) - mu_c))
        return ll, 1.0
    if family == "gaussian":
        # stats::gaussian()$aic = n*(log(2*pi*drsum/n) + 1) + 2 (includes +2 for sigma^2)
        disp = max(drsum / max(n, 1), 1e-12)
        ll = -0.5 * n * (math.log(2.0 * math.pi * disp) + 1.0) - 1.0
        return ll, math.sqrt(disp)
    if family == "gamma":
        # stats::Gamma()$aic = -2*ll_gamma + 2 with disp = drsum/n
        disp = max(drsum / max(n, 1), 1e-12)
        shape = 1.0 / disp
        mu_c = np.maximum(mu, 1e-15)
        y_c = np.maximum(y, 1e-15)
        ll = (
            float(
                np.sum(
                    (shape - 1.0) * np.log(y_c)
                    - shape * y_c / mu_c
                    + shape * np.log(shape / mu_c)
                    - special.gammaln(shape)
                )
            )
            - 1.0
        )
        return ll, math.sqrt(disp)
    if family == "inverseGaussian":
        # stats::inverse.gaussian()$aic = -2*ll_ig + 2 with disp = drsum/n
        disp = max(drsum / max(n, 1), 1e-12)
        mu_c = np.maximum(mu, 1e-15)
        y_c = np.maximum(y, 1e-15)
        ll = (
            float(
                np.sum(
                    -0.5
                    * (
                        math.log(2.0 * math.pi * disp)
                        + 3.0 * np.log(y_c)
                        + ((y_c - mu_c) ** 2) / (disp * y_c * (mu_c ** 2))
                    )
                )
            )
            - 1.0
        )
        return ll, math.sqrt(disp)
    raise ValueError(f"Unsupported GLMM family '{family}'")


def _precompute_const(family: str, y: np.ndarray, w: np.ndarray) -> float:
    if family == "binomial":
        k = np.round(y * w)
        return float(np.sum(special.gammaln(w + 1.0) - special.gammaln(k + 1.0) - special.gammaln(w - k + 1.0)))
    if family == "poisson":
        return float(-np.sum(special.gammaln(np.round(y) + 1.0)))
    return 0.0


def _initial_eta(family: str, link: str, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    if family in ("bernoulli", "binomial"):
        mu0 = (y * w + 0.5) / (w + 1.0)
        mu0 = np.clip(mu0, 1e-4, 1.0 - 1e-4)
    elif family == "poisson":
        mu0 = np.maximum(y, 0.1)
    elif family in ("gamma", "inverseGaussian"):
        mu0 = np.maximum(y, 1e-3)
    else:
        mu0 = y.copy()
    if link == "identity":
        return mu0
    if link == "log":
        return np.log(np.maximum(mu0, 1e-6))
    if link == "sqrt":
        return np.sqrt(np.maximum(mu0, 1e-6))
    if link == "inverse":
        return 1.0 / np.where(np.abs(mu0) > 1e-6, mu0, 1e-6)
    if link == "logit":
        return np.log(mu0 / (1.0 - mu0))
    if link == "probit":
        return stats.norm.ppf(mu0)
    if link == "cauchit":
        return stats.cauchy.ppf(mu0)
    if link == "cloglog":
        return np.log(-np.log(1.0 - mu0))
    raise ValueError(f"Unsupported link '{link}'")


def _fit_glm_init_beta(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    family: str,
    link: str,
) -> np.ndarray:
    p = X.shape[1]
    if p == 0:
        return np.empty(0, dtype=np.float64)
    eta = _initial_eta(family, link, y, w)
    beta, *_ = np.linalg.lstsq(X, eta, rcond=None)
    eta = X @ beta
    dev_prev = math.inf
    for _ in range(25):
        mu = _clamp_mu(family, link, eta)
        dev = _dev_resids_sum(family, y, mu, w)
        d = dmu_deta(link, eta, mu)
        V = _family_variance(family, mu)
        wt = np.maximum(w * (d * d) / V, 1e-12)
        z = eta + (y - mu) / np.where(np.abs(d) > 1e-12, d, 1e-12)
        Xw = X * wt[:, None]
        try:
            beta_new = np.linalg.solve(X.T @ Xw + 1e-10 * np.eye(p), Xw.T @ z)
        except np.linalg.LinAlgError:
            break
        eta_new = X @ beta_new
        if abs(dev_prev - dev) < 1e-9 and np.max(np.abs(beta_new - beta)) < 1e-8:
            beta = beta_new
            break
        beta = beta_new
        eta = eta_new
        dev_prev = dev
    return beta


def _solve_weighted_cholesky(
    wt: np.ndarray,
    Z_csc: sparse.csc_matrix,
    X: np.ndarray,
    t_list: Sequence[np.ndarray],
    blocks: Sequence[CompiledRandomBlock],
    *,
    need_rx: bool = True,
    Z_dense: np.ndarray | None = None,
) -> tuple[float, np.ndarray | None, np.ndarray | None, sparse.linalg.SuperLU | None, np.ndarray, np.ndarray | None]:
    """Return `(log_det_L, L_diag_fast, L_chol, lu, R_zx, Rx)` with O(N) fast path for 1D intercept."""
    q_tot = Z_csc.shape[1]
    p = X.shape[1]

    if q_tot == 0:
        log_det_L = 0.0
        L_diag_fast = None
        L_chol = np.empty((0, 0), dtype=np.float64)
        lu = None
        R_zx = np.empty((0, p), dtype=np.float64)
        xtx_proj = X.T @ (X * wt[:, None]) if (need_rx and p > 0) else np.empty((0, 0))
    elif len(blocks) == 1 and blocks[0].q == 1:
        # Ultra-fast O(N) diagonal path for single random-intercept/1-slope factor
        blk = blocks[0]
        th_val = float(t_list[0][0, 0])
        wz2 = wt * (blk.z_rows[:, 0] ** 2)
        c_diag = (th_val * th_val) * np.bincount(blk.group_idx, weights=wz2, minlength=blk.n_groups) + 1.0
        L_diag_fast = np.sqrt(c_diag)
        log_det_L = float(np.sum(np.log(L_diag_fast)))
        L_chol = None
        lu = None
        if need_rx and p > 0:
            WX = X * wt[:, None]
            G_zx = np.empty((blk.n_groups, p), dtype=np.float64)
            z_vec = blk.z_rows[:, 0]
            for col_j in range(p):
                G_zx[:, col_j] = np.bincount(blk.group_idx, weights=z_vec * WX[:, col_j], minlength=blk.n_groups)
            R_zx = (th_val * G_zx) / L_diag_fast[:, None]
            xtx_proj = X.T @ WX - R_zx.T @ R_zx
        else:
            R_zx = np.empty((q_tot, p), dtype=np.float64)
            xtx_proj = np.empty((0, 0), dtype=np.float64)
    elif q_tot <= 1500:
        L_diag_fast = None
        if Z_dense is not None:
            W_Z_d = Z_dense * wt[:, None]
            G_zz = Z_dense.T @ W_Z_d
        else:
            W_Z = Z_csc.multiply(wt[:, None])
            G_zz = (Z_csc.T @ W_Z).toarray()
        C = _apply_lambda_left_right_sym(G_zz, t_list, blocks)
        L_chol, _ = linalg.cho_factor(C, lower=True, check_finite=False)
        lu = None
        log_det_L = float(np.sum(np.log(np.diag(L_chol))))
        if need_rx and p > 0:
            if Z_dense is not None:
                G_zx = W_Z_d.T @ X
            else:
                G_zx = np.asarray(W_Z.T @ X, dtype=np.float64)
            lt_Gzx = _apply_lambda_right(G_zx, t_list, blocks, transpose=True)
            R_zx = linalg.solve_triangular(L_chol, lt_Gzx, lower=True, check_finite=False)
            xtx_proj = X.T @ (X * wt[:, None]) - R_zx.T @ R_zx
        else:
            R_zx = np.empty((q_tot, p), dtype=np.float64)
            xtx_proj = np.empty((0, 0), dtype=np.float64)
    else:
        L_diag_fast = None
        W_Z = Z_csc.multiply(wt[:, None])
        Lam = sparse.block_diag(
            [
                sparse.kron(sparse.eye(blk.n_groups, format="csc"), sparse.csc_matrix(T), format="csc")
                for blk, T in zip(blocks, t_list)
            ],
            format="csc",
        )
        C_sp = (Lam.T @ Z_csc.T @ W_Z @ Lam + sparse.eye(q_tot, format="csc")).tocsc()
        lu = sparse.linalg.splu(C_sp)
        L_chol = None
        log_det_L = 0.5 * float(np.sum(np.log(np.abs(lu.U.diagonal()))))
        R_zx = np.empty((0, p), dtype=np.float64)
        if need_rx and p > 0:
            G_zx = np.asarray(W_Z.T @ X, dtype=np.float64)
            lt_Gzx = _apply_lambda_right(G_zx, t_list, blocks, transpose=True)
            Cinv_lt_Gzx = lu.solve(lt_Gzx)
            xtx_proj = X.T @ (X * wt[:, None]) - lt_Gzx.T @ Cinv_lt_Gzx
        else:
            xtx_proj = np.empty((0, 0), dtype=np.float64)

    Rx = None
    if need_rx and p > 0:
        xtx_proj = 0.5 * (xtx_proj + xtx_proj.T)
        try:
            Rx, _ = linalg.cho_factor(xtx_proj, lower=False, check_finite=False)
        except linalg.LinAlgError:
            eig_min = float(np.min(np.linalg.eigvalsh(xtx_proj)))
            shift = max(1e-12, -eig_min + 1e-12)
            Rx, _ = linalg.cho_factor(xtx_proj + shift * np.eye(p), lower=False, check_finite=False)

    return log_det_L, L_diag_fast, L_chol, lu, R_zx, Rx


def _eval_z_times_b(
    u: np.ndarray,
    t_list: Sequence[np.ndarray],
    blocks: Sequence[CompiledRandomBlock],
    Z_csc: sparse.csc_matrix,
    Z_dense: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    q_tot = Z_csc.shape[1]
    if q_tot == 0:
        return np.empty(0, dtype=np.float64), np.zeros(Z_csc.shape[0], dtype=np.float64)
    b = _apply_lambda_right(u, t_list, blocks, transpose=False)
    if len(blocks) == 1 and blocks[0].q == 1:
        blk = blocks[0]
        zb = blk.z_rows[:, 0] * b[blk.group_idx]
        return b, zb
    if Z_dense is not None:
        return b, Z_dense @ b
    return b, np.asarray(Z_csc @ b, dtype=np.float64)


def _pirls_joint_beta_u(
    theta: np.ndarray,
    X: np.ndarray,
    Z_csc: sparse.csc_matrix,
    y: np.ndarray,
    w: np.ndarray,
    blocks: Sequence[CompiledRandomBlock],
    *,
    family: str,
    link: str,
    beta_init: np.ndarray,
    u_init: np.ndarray | None = None,
    const_term: float = 0.0,
    max_iter: int = 35,
    tol: float = 1e-9,
    Z_dense: np.ndarray | None = None,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    n_obs, p = X.shape
    q_tot = Z_csc.shape[1]
    t_list = _unpack_T_list(theta, blocks)
    beta = beta_init.copy()
    u = u_init.copy() if u_init is not None else np.zeros(q_tot, dtype=np.float64)
    b, zb = _eval_z_times_b(u, t_list, blocks, Z_csc, Z_dense)
    eta = (X @ beta if p > 0 else np.zeros(n_obs)) + zb
    mu = _clamp_mu(family, link, eta)
    dev = _dev_resids_sum(family, y, mu, w)
    pwrss = dev + float(np.dot(u, u))

    for _it in range(max_iter):
        d = dmu_deta(link, eta, mu)
        V = _family_variance(family, mu)
        wt = np.maximum(w * (d * d) / V, 1e-12)
        z_adj = eta + (y - mu) / np.where(np.abs(d) > 1e-12, d, 1e-12)

        log_det_L, L_diag, L_chol, lu, R_zx, Rx = _solve_weighted_cholesky(
            wt, Z_csc, X, t_list, blocks, need_rx=True, Z_dense=Z_dense
        )
        wz = wt * z_adj
        if q_tot > 0:
            if L_diag is not None:
                blk = blocks[0]
                th_val = float(t_list[0][0, 0])
                lt_gzy = th_val * np.bincount(blk.group_idx, weights=blk.z_rows[:, 0] * wz, minlength=blk.n_groups)
                c_u = lt_gzy / L_diag
            else:
                g_zy = (Z_dense.T @ wz) if Z_dense is not None else np.asarray(Z_csc.T @ wz, dtype=np.float64)
                lt_gzy = _apply_lambda_right(g_zy, t_list, blocks, transpose=True)
                if L_chol is not None:
                    c_u = linalg.solve_triangular(L_chol, lt_gzy, lower=True, check_finite=False)
                else:
                    assert lu is not None
                    u_0 = lu.solve(lt_gzy)
                    c_u = None
        else:
            lt_gzy = np.empty(0)
            c_u = np.empty(0)

        if p > 0:
            if L_diag is not None or L_chol is not None or q_tot == 0:
                rhs = X.T @ wz - (R_zx.T @ c_u if q_tot > 0 else 0.0)
            else:
                G_zx = np.asarray(Z_csc.multiply(wt[:, None]).T @ X, dtype=np.float64)
                lt_Gzx = _apply_lambda_right(G_zx, t_list, blocks, transpose=True)
                rhs = X.T @ wz - lt_Gzx.T @ u_0
            assert Rx is not None
            beta_cand = linalg.cho_solve((Rx, False), rhs, check_finite=False)
        else:
            beta_cand = np.empty(0)

        if q_tot > 0:
            if L_diag is not None:
                rhs_u = c_u - (R_zx @ beta_cand if p > 0 else 0.0)
                u_cand = rhs_u / L_diag
            elif L_chol is not None:
                rhs_u = c_u - (R_zx @ beta_cand if p > 0 else 0.0)
                u_cand = linalg.solve_triangular(L_chol, rhs_u, lower=True, trans="T", check_finite=False)
            else:
                assert lu is not None
                G_zx = np.asarray(Z_csc.multiply(wt[:, None]).T @ X, dtype=np.float64)
                lt_Gzx = _apply_lambda_right(G_zx, t_list, blocks, transpose=True)
                u_cand = lu.solve(lt_gzy - (lt_Gzx @ beta_cand if p > 0 else 0.0))
        else:
            u_cand = np.empty(0)

        db = beta_cand - beta
        du = u_cand - u
        step = 1.0
        accepted = False
        for _sh in range(12):
            b_try = beta + step * db
            u_try = u + step * du
            bv_try, zb_try = _eval_z_times_b(u_try, t_list, blocks, Z_csc, Z_dense)
            eta_try = (X @ b_try if p > 0 else np.zeros(n_obs)) + zb_try
            mu_try = _clamp_mu(family, link, eta_try)
            dev_try = _dev_resids_sum(family, y, mu_try, w)
            pwrss_try = dev_try + float(np.dot(u_try, u_try))
            if math.isfinite(pwrss_try) and (pwrss_try <= pwrss + 1e-10 or _sh == 11):
                diff = abs(pwrss - pwrss_try) / max(1.0, pwrss)
                beta, u, b, eta, mu, dev, pwrss = b_try, u_try, bv_try, eta_try, mu_try, dev_try, pwrss_try
                accepted = True
                if diff < tol and max(np.max(np.abs(step * db)) if p > 0 else 0.0, np.max(np.abs(step * du)) if q_tot > 0 else 0.0) < tol:
                    break
                break
            step *= 0.5
        if not accepted:
            break
        if step == 1.0 and max(np.max(np.abs(db)) if p > 0 else 0.0, np.max(np.abs(du)) if q_tot > 0 else 0.0) < tol:
            break

    d = dmu_deta(link, eta, mu)
    V = _family_variance(family, mu)
    wt = np.maximum(w * (d * d) / V, 1e-12)
    log_det_L, _, _, _, _, _ = _solve_weighted_cholesky(wt, Z_csc, X, t_list, blocks, need_rx=False, Z_dense=Z_dense)
    ll_data, disp = _data_loglik(family, y, mu, w, dev, const_term)
    u2_pen = float(np.dot(u, u))
    crit = -2.0 * ll_data + u2_pen + 2.0 * log_det_L
    return crit, beta, u, eta, mu, dev, ll_data, disp


def _pirls_u_only(
    theta: np.ndarray,
    beta: np.ndarray,
    X: np.ndarray,
    Z_csc: sparse.csc_matrix,
    y: np.ndarray,
    w: np.ndarray,
    blocks: Sequence[CompiledRandomBlock],
    *,
    family: str,
    link: str,
    u_init: np.ndarray,
    const_term: float = 0.0,
    max_iter: int = 25,
    tol: float = 1e-11,
    need_vcov: bool = False,
    Z_dense: np.ndarray | None = None,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float, np.ndarray]:
    n_obs, p = X.shape
    q_tot = Z_csc.shape[1]
    t_list = _unpack_T_list(theta, blocks)
    eta_fixed = X @ beta if p > 0 else np.zeros(n_obs, dtype=np.float64)
    u = u_init.copy()
    b, zb = _eval_z_times_b(u, t_list, blocks, Z_csc, Z_dense)
    eta = eta_fixed + zb
    mu = _clamp_mu(family, link, eta)
    dev = _dev_resids_sum(family, y, mu, w)
    pwrss = dev + float(np.dot(u, u))

    if q_tot > 0:
        for _it in range(max_iter):
            d = dmu_deta(link, eta, mu)
            V = _family_variance(family, mu)
            wt = np.maximum(w * (d * d) / V, 1e-12)
            z_u = zb + (y - mu) / np.where(np.abs(d) > 1e-12, d, 1e-12)
            _, L_diag, L_chol, lu, _, _ = _solve_weighted_cholesky(
                wt, Z_csc, X, t_list, blocks, need_rx=False, Z_dense=Z_dense
            )
            wz_u = wt * z_u
            if L_diag is not None:
                blk = blocks[0]
                th_val = float(t_list[0][0, 0])
                lt_gzy = th_val * np.bincount(blk.group_idx, weights=blk.z_rows[:, 0] * wz_u, minlength=blk.n_groups)
                u_cand = lt_gzy / (L_diag * L_diag)
            else:
                g_zy = (Z_dense.T @ wz_u) if Z_dense is not None else np.asarray(Z_csc.T @ wz_u, dtype=np.float64)
                lt_gzy = _apply_lambda_right(g_zy, t_list, blocks, transpose=True)
                if L_chol is not None:
                    u_cand = linalg.cho_solve((L_chol, True), lt_gzy, check_finite=False)
                else:
                    assert lu is not None
                    u_cand = lu.solve(lt_gzy)

            du = u_cand - u
            if np.max(np.abs(du)) < tol:
                u = u_cand
                b, zb = _eval_z_times_b(u, t_list, blocks, Z_csc, Z_dense)
                eta = eta_fixed + zb
                mu = _clamp_mu(family, link, eta)
                dev = _dev_resids_sum(family, y, mu, w)
                pwrss = dev + float(np.dot(u, u))
                break

            step = 1.0
            for _sh in range(10):
                u_try = u + step * du
                b_try, zb_try = _eval_z_times_b(u_try, t_list, blocks, Z_csc, Z_dense)
                eta_try = eta_fixed + zb_try
                mu_try = _clamp_mu(family, link, eta_try)
                dev_try = _dev_resids_sum(family, y, mu_try, w)
                pwrss_try = dev_try + float(np.dot(u_try, u_try))
                if math.isfinite(pwrss_try) and (pwrss_try <= pwrss + 1e-10 or _sh == 9):
                    u, b, zb, eta, mu, dev, pwrss = u_try, b_try, zb_try, eta_try, mu_try, dev_try, pwrss_try
                    break
                step *= 0.5
            if step == 1.0 and np.max(np.abs(du)) < tol:
                break

    d = dmu_deta(link, eta, mu)
    V = _family_variance(family, mu)
    wt = np.maximum(w * (d * d) / V, 1e-12)
    log_det_L, _, _, _, _, Rx = _solve_weighted_cholesky(wt, Z_csc, X, t_list, blocks, need_rx=need_vcov, Z_dense=Z_dense)
    ll_data, disp = _data_loglik(family, y, mu, w, dev, const_term)
    u2_pen = float(np.dot(u, u))
    crit = -2.0 * ll_data + u2_pen + 2.0 * log_det_L

    if need_vcov and p > 0 and Rx is not None:
        vcov_unscaled = linalg.cho_solve((Rx, False), np.eye(p), check_finite=False)
    else:
        vcov_unscaled = np.empty((0, 0), dtype=np.float64)

    return crit, u, b, eta, mu, dev, ll_data, disp, vcov_unscaled


def _laplace_joint_vcov(
    theta: np.ndarray,
    beta: np.ndarray,
    u_hat: np.ndarray,
    X: np.ndarray,
    Z_csc: sparse.csc_matrix,
    y: np.ndarray,
    w: np.ndarray,
    blocks: Sequence[CompiledRandomBlock],
    *,
    family: str,
    link: str,
    const_term: float,
    diag_idx: Sequence[int],
    vcov_pirls: np.ndarray,
) -> np.ndarray:
    """Compute `lme4::vcov.glmerMod` via full Laplace deviance Hessian `2 * H^{-1}`."""
    p = len(beta)
    if p == 0:
        return np.empty((0, 0), dtype=np.float64)
    n_th = len(theta)
    diag_set = set(diag_idx)
    # Exclude boundary-singular diagonal theta parameters when computing Hessian
    active_th = [i for i in range(n_th) if not (i in diag_set and abs(float(theta[i])) < 1e-5)]
    pars_full = np.concatenate([theta, beta])
    active_idx = active_th + list(range(n_th, n_th + p))
    k = len(active_idx)

    def _f(act_vals: np.ndarray) -> float:
        pv = pars_full.copy()
        pv[active_idx] = act_vals
        crit, *_ = _pirls_u_only(
            pv[:n_th], pv[n_th:], X, Z_csc, y, w, blocks,
            family=family, link=link, u_init=u_hat, const_term=const_term,
            tol=1e-12, need_vcov=False,
        )
        return crit

    x0 = pars_full[active_idx]
    f0 = _f(x0)
    h = np.array([1e-4 * max(1.0, abs(float(v))) for v in x0], dtype=np.float64)
    H = np.zeros((k, k), dtype=np.float64)
    for i in range(k):
        ei = np.zeros(k, dtype=np.float64)
        ei[i] = h[i]
        fp = _f(x0 + ei)
        fm = _f(x0 - ei)
        H[i, i] = (fp - 2.0 * f0 + fm) / (h[i] * h[i])
        for j in range(i + 1, k):
            ej = np.zeros(k, dtype=np.float64)
            ej[j] = h[j]
            fpp = _f(x0 + ei + ej)
            fpm = _f(x0 + ei - ej)
            fmp = _f(x0 - ei + ej)
            fmm = _f(x0 - ei - ej)
            val = (fpp - fpm - fmp + fmm) / (4.0 * h[i] * h[j])
            H[i, j] = val
            H[j, i] = val

    H = 0.5 * (H + H.T)
    try:
        evals = np.linalg.eigvalsh(H)
        if np.all(evals > 1e-10):
            cov_full = 2.0 * np.linalg.inv(H)
            beta_off = len(active_th)
            vc = cov_full[beta_off:, beta_off:]
            vc = 0.5 * (vc + vc.T)
            if np.all(np.diag(vc) > 0.0) and np.all(np.isfinite(vc)):
                return vc
    except np.linalg.LinAlgError:
        pass
    return vcov_pirls


def fit_glmm(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    col_names: Sequence[str],
    blocks: Sequence[CompiledRandomBlock],
    *,
    family: str,
    link: str,
    theta_start: np.ndarray | None = None,
    beta_start: np.ndarray | None = None,
    n_agq: int = 1,
    compute_hessian_vcov: bool = True,
) -> GlmmFitResult:
    from ._lmm_engine import _extract_var_corr_and_ranef, fit_lmm

    if family == "gaussian" and link == "identity" and n_agq == 1:
        fit_l = fit_lmm(X, y, col_names, blocks, reml=False, theta_start=theta_start)
        p_k = len(fit_l.beta)
        n_th_l = len(fit_l.theta)
        df_m = p_k + n_th_l + 1
        ll_l = float(fit_l.loglik)
        dev_l = float(fit_l.deviance_or_reml)
        aic_l = -2.0 * ll_l + 2.0 * df_m
        bic_l = -2.0 * ll_l + math.log(max(fit_l.n_obs, 1)) * df_m
        return GlmmFitResult(
            beta=fit_l.beta,
            vcov=fit_l.vcov,
            sigma=float(fit_l.sigma),
            theta=fit_l.theta,
            u=fit_l.u,
            b=fit_l.b,
            eta=fit_l.fitted,
            mu=fit_l.fitted,
            deviance=dev_l,
            loglik=ll_l,
            df_model=df_m,
            aic=aic_l,
            bic=bic_l,
            n_obs=fit_l.n_obs,
            family=family,
            link=link,
            keep_cols=fit_l.keep_cols,
            col_names=fit_l.col_names,
            var_corr=fit_l.var_corr,
            ranef=fit_l.ranef,
            is_singular=fit_l.is_singular,
            converged=fit_l.converged,
            conv_messages=list(fit_l.conv_messages),
            blocks=list(blocks),
        )

    keep_cols = _select_full_rank_cols(X)
    X_red = np.ascontiguousarray(X[:, keep_cols], dtype=np.float64)
    kept_names = [col_names[i] for i in keep_cols]
    n_obs, p = X_red.shape
    Z_csc, q_tot = _build_sparse_Z(n_obs, blocks)
    Z_dense = (
        np.ascontiguousarray(Z_csc.toarray(), dtype=np.float64)
        if (q_tot > 0 and q_tot <= 1500 and not (len(blocks) == 1 and blocks[0].q == 1) and n_obs * q_tot <= 250_000)
        else None
    )
    const_term = _precompute_const(family, y, w)

    if beta_start is not None and len(beta_start) == p:
        beta0 = beta_start.copy()
    else:
        beta0 = _fit_glm_init_beta(X_red, y, w, family, link)

    init_th, th_bounds, diag_idx = _theta_spec(blocks)
    n_th = len(init_th)
    if family != "gaussian" and len(diag_idx) > 0:
        # Link-scale random-effect SDs in GLMMs (log/logit/probit) are typically O(0.1-0.5);
        # starting at 1.0 causes huge initial linear-predictor swings and boundary collapse.
        init_th[diag_idx] = 0.25
    if theta_start is not None and len(theta_start) == n_th:
        th0 = theta_start.copy()
    else:
        th0 = init_th.copy()

    # Stage 1 (`nAGQ = 0`): optimize `theta` while PIRLS solves `(beta, u)`
    last_state: dict[str, Any] = {"beta": beta0, "u": np.zeros(q_tot, dtype=np.float64)}
    if n_th > 0:
        def _obj_nagq0(th: np.ndarray) -> float:
            tc = th.copy()
            tc[diag_idx] = np.maximum(0.0, tc[diag_idx])
            try:
                crit, b_sol, u_sol, *_ = _pirls_joint_beta_u(
                    tc, X_red, Z_csc, y, w, blocks,
                    family=family, link=link,
                    beta_init=last_state["beta"], u_init=last_state["u"],
                    const_term=const_term, Z_dense=Z_dense,
                )
                if math.isfinite(crit):
                    last_state["beta"] = b_sol
                    last_state["u"] = u_sol
                    return crit
            except Exception:
                pass
            return 1e30

        # Ensure Stage 1 starts strictly inside the interior to avoid the
        # d(crit)/d(theta)=0 saddle at theta=0 without spending thousands of Powell calls.
        start_th = th0.copy()
        if bool(np.any(start_th[diag_idx] < 0.05)):
            start_th[diag_idx] = np.maximum(0.25, start_th[diag_idx])
        res0 = optimize.minimize(
            _obj_nagq0, start_th, method="L-BFGS-B", bounds=th_bounds,
            options={"ftol": 1e-10, "gtol": 1e-6, "maxiter": 250, "maxfun": max(1500, 140 * n_th)},
        )
        th_stage1 = res0.x.copy()
        th_stage1[diag_idx] = np.maximum(0.0, th_stage1[diag_idx])
        f_stage1 = _obj_nagq0(th_stage1)

        if theta_start is not None and len(theta_start) == n_th:
            f_th0 = _obj_nagq0(th0)
            if f_th0 < f_stage1 - 1e-7:
                res0_w = optimize.minimize(
                    _obj_nagq0, th0, method="L-BFGS-B", bounds=th_bounds,
                    options={"ftol": 1e-10, "gtol": 1e-6, "maxiter": 200, "maxfun": max(1000, 100 * n_th)},
                )
                th_w = res0_w.x.copy()
                th_w[diag_idx] = np.maximum(0.0, th_w[diag_idx])
                f_w = _obj_nagq0(th_w)
                if f_w < f_stage1:
                    th_stage1 = th_w
                    f_stage1 = f_w
                    res0 = res0_w

        if not res0.success:
            # If L-BFGS-B hit maxfun (status == 1), continue one more L-BFGS-B pass before Powell
            if res0.status == 1:
                res0_c = optimize.minimize(
                    _obj_nagq0, th_stage1, method="L-BFGS-B", bounds=th_bounds,
                    options={"ftol": 1e-10, "gtol": 1e-6, "maxiter": 200, "maxfun": max(1500, 140 * n_th)},
                )
                th_c = res0_c.x.copy()
                th_c[diag_idx] = np.maximum(0.0, th_c[diag_idx])
                f_c = _obj_nagq0(th_c)
                if f_c < f_stage1:
                    th_stage1 = th_c
                    f_stage1 = f_c
                    res0 = res0_c
        if not res0.success and res0.status != 0:
            def _obj_nagq0_df(th: np.ndarray) -> float:
                tc = th.copy()
                tc[diag_idx] = np.maximum(0.0, tc[diag_idx])
                pen = 1e6 * float(np.sum(np.minimum(0.0, th[diag_idx]) ** 2))
                return _obj_nagq0(tc) + pen

            res0_pw = optimize.minimize(
                _obj_nagq0_df, th_stage1, method="Powell",
                options={"xtol": 1e-5, "ftol": 1e-7, "maxfev": min(500, 35 * max(n_th, 1))},
            )
            th_pw = res0_pw.x.copy()
            th_pw[diag_idx] = np.maximum(0.0, th_pw[diag_idx])
            if _obj_nagq0(th_pw) < f_stage1 - 1e-7:
                th_stage1 = th_pw
    else:
        th_stage1 = th0.copy()

    _, beta_stage1, u_stage1, *_ = _pirls_joint_beta_u(
        th_stage1, X_red, Z_csc, y, w, blocks,
        family=family, link=link, beta_init=last_state["beta"], u_init=last_state["u"],
        const_term=const_term, Z_dense=Z_dense,
    )

    # Stage 2 (`nAGQ = 1` Laplace): joint optimization over `(theta, beta)`
    conv_msgs: list[str] = []
    x_stage2_init = np.concatenate([th_stage1, beta_stage1])
    bounds_2 = list(th_bounds) + [(None, None)] * p
    u_warm = {"u": u_stage1.copy()}

    if n_th + p > 0:
        def _obj_laplace(pars: np.ndarray) -> float:
            th = pars[:n_th].copy()
            if n_th > 0:
                th[diag_idx] = np.maximum(0.0, th[diag_idx])
            be = pars[n_th:]
            try:
                crit, u_sol, *_ = _pirls_u_only(
                    th, be, X_red, Z_csc, y, w, blocks,
                    family=family, link=link, u_init=u_warm["u"],
                    const_term=const_term, tol=1e-10, need_vcov=False, Z_dense=Z_dense,
                )
                if math.isfinite(crit):
                    u_warm["u"] = u_sol
                    return crit
            except Exception:
                pass
            return 1e30

        res2 = optimize.minimize(
            _obj_laplace, x_stage2_init, method="L-BFGS-B", bounds=bounds_2,
            options={"ftol": 1e-12, "gtol": 1e-6, "maxiter": 400, "maxfun": max(2500, 140 * (n_th + p))},
        )
        pars_best = res2.x.copy()
        if n_th > 0:
            pars_best[diag_idx] = np.maximum(0.0, pars_best[diag_idx])
        f_best = _obj_laplace(pars_best)
        if not res2.success and res2.status == 1:
            res2_c = optimize.minimize(
                _obj_laplace, pars_best, method="L-BFGS-B", bounds=bounds_2,
                options={"ftol": 1e-12, "gtol": 1e-6, "maxiter": 250, "maxfun": max(2000, 120 * (n_th + p))},
            )
            pc_c = res2_c.x.copy()
            if n_th > 0:
                pc_c[diag_idx] = np.maximum(0.0, pc_c[diag_idx])
            val_c = _obj_laplace(pc_c)
            if val_c < f_best:
                pars_best = pc_c
                f_best = val_c
                res2 = res2_c

        # Cheap saddle escape check for any boundary theta < 1e-4:
        # probe small & moderate interior bumps (0.04 and 0.25); only re-run L-BFGS-B if improved!
        if n_th > 0:
            boundary_diags = [d for d in diag_idx if pars_best[d] < 1e-4]
            if boundary_diags:
                alt_start = pars_best.copy()
                improved_probe = False
                for d in boundary_diags:
                    best_d_val = f_best
                    best_d_bump = None
                    for bump in (0.04, 0.25):
                        probe = pars_best.copy()
                        probe[d] = bump
                        v_p = _obj_laplace(probe)
                        if v_p < best_d_val - 1e-7:
                            best_d_val = v_p
                            best_d_bump = bump
                    if best_d_bump is not None:
                        alt_start[d] = best_d_bump
                        improved_probe = True
                if improved_probe:
                    res2_alt = optimize.minimize(
                        _obj_laplace, alt_start, method="L-BFGS-B", bounds=bounds_2,
                        options={"ftol": 1e-11, "gtol": 1e-6, "maxiter": 200, "maxfun": max(800, 45 * (n_th + p))},
                    )
                    pc_alt = res2_alt.x.copy()
                    pc_alt[diag_idx] = np.maximum(0.0, pc_alt[diag_idx])
                    val_alt = _obj_laplace(pc_alt)
                    if val_alt < f_best - 1e-8:
                        pars_best = pc_alt
                        f_best = val_alt
                        res2 = res2_alt

        # Tightly budgeted derivative-free fallback ONLY if L-BFGS-B did not converge
        if not res2.success and res2.status not in (0, 1):
            def _obj_powell(pars: np.ndarray) -> float:
                pc = pars.copy()
                if n_th > 0:
                    pc[diag_idx] = np.maximum(0.0, pc[diag_idx])
                    pen = 1e6 * float(np.sum(np.minimum(0.0, pars[diag_idx]) ** 2))
                else:
                    pen = 0.0
                return _obj_laplace(pc) + pen

            res_pw = optimize.minimize(
                _obj_powell, pars_best, method="Powell",
                options={"xtol": 1e-5, "ftol": 1e-7, "maxfev": min(800, 35 * (n_th + p))},
            )
            pc2 = res_pw.x.copy()
            if n_th > 0:
                pc2[diag_idx] = np.maximum(0.0, pc2[diag_idx])
            val_pw = _obj_laplace(pc2)
            if val_pw < f_best - 1e-8:
                pars_best = pc2
                f_best = val_pw
            if not res_pw.success:
                conv_msgs.append(str(res2.message))
    else:
        pars_best = x_stage2_init

    th_final = pars_best[:n_th].copy()
    if n_th > 0:
        th_final[diag_idx] = np.maximum(0.0, th_final[diag_idx])
    beta_final = pars_best[n_th:].copy()

    if n_agq > 1 and len(blocks) == 1 and blocks[0].q == 1 and n_th == 1:
        crit, u_final, b_final, eta_final, mu_final, dev_final, ll_data, disp_final, vcov_unscaled = _pirls_u_only(
            th_final, beta_final, X_red, Z_csc, y, w, blocks,
            family=family, link=link, u_init=u_warm["u"], const_term=const_term, need_vcov=True, Z_dense=Z_dense,
        )
        nodes_gh, weights_gh = special.roots_hermite(n_agq)
        sqrt2 = math.sqrt(2.0)
        z_gh = sqrt2 * nodes_gh
        log_w_gh = np.log(weights_gh) - 0.5 * math.log(math.pi) + (nodes_gh ** 2)
        blk = blocks[0]
        sd_u = 1.0 / np.sqrt(
            np.maximum(
                np.bincount(
                    blk.group_idx,
                    weights=np.maximum(w * (dmu_deta(link, eta_final, mu_final) ** 2) / _family_variance(family, mu_final), 1e-12),
                    minlength=blk.n_groups,
                ) * (th_final[0] ** 2) + 1.0,
                1e-12,
            )
        )
        eta_fixed = X_red @ beta_final if p > 0 else np.zeros(n_obs)
        log_lik_aghq = 0.0
        for g in range(blk.n_groups):
            mask = blk.group_idx == g
            y_g, w_g, ef_g = y[mask], w[mask], eta_fixed[mask]
            u_g_hat = u_final[g]
            s_g = sd_u[g]
            log_integrands = []
            for zk, lwk in zip(z_gh, log_w_gh):
                uk = u_g_hat + sqrt2 * s_g * zk
                eta_k = ef_g + th_final[0] * uk
                mu_k = _clamp_mu(family, link, eta_k)
                ll_k, _ = _data_loglik(family, y_g, mu_k, w_g, 1.0, _precompute_const(family, y_g, w_g))
                log_integrands.append(ll_k - 0.5 * uk * uk + math.log(sqrt2 * s_g) + lwk)
            m_val = max(log_integrands)
            log_lik_aghq += m_val + math.log(sum(math.exp(v - m_val) for v in log_integrands))
        crit = -2.0 * log_lik_aghq
    else:
        crit, u_final, b_final, eta_final, mu_final, dev_final, ll_data, disp_final, vcov_unscaled = _pirls_u_only(
            th_final, beta_final, X_red, Z_csc, y, w, blocks,
            family=family, link=link, u_init=u_warm["u"], const_term=const_term, need_vcov=True, Z_dense=Z_dense,
        )

    # Match lme4::mkMerMod / sigma.merMod: sigmaML = sqrt((wrss + ||u||^2) / n) for scale families,
    # and 1.0 for unit-dispersion families (bernoulli/binomial/poisson).
    has_disp = family in ("gaussian", "gamma", "inverseGaussian")
    if has_disp:
        wrss = float(np.sum(w * ((y - mu_final) ** 2) / _family_variance(family, mu_final)))
        ussq = float(np.dot(u_final, u_final))
        sigma_out = math.sqrt(max((wrss + ussq) / max(n_obs, 1), 1e-12))
    else:
        sigma_out = 1.0

    var_corr, ranef, _, is_singular = _extract_var_corr_and_ranef(
        th_final, sigma_out if family == "gaussian" else 1.0, u_final, blocks
    )
    vcov_pirls = (sigma_out * sigma_out if has_disp else 1.0) * vcov_unscaled

    # Match lme4::vcov.merMod: fall back to conditional RX (vcov_pirls) when singular at boundary.
    if compute_hessian_vcov and p > 0 and family in ("bernoulli", "binomial", "poisson") and not is_singular:
        vcov = _laplace_joint_vcov(
            th_final, beta_final, u_final, X_red, Z_csc, y, w, blocks,
            family=family, link=link, const_term=const_term,
            diag_idx=diag_idx, vcov_pirls=vcov_pirls,
        )
    else:
        vcov = vcov_pirls

    loglik = -0.5 * crit
    df_model = p + n_th + (1 if has_disp else 0)
    aic = crit + 2.0 * df_model
    bic = crit + math.log(max(n_obs, 1)) * df_model

    return GlmmFitResult(
        beta=beta_final,
        vcov=vcov,
        sigma=sigma_out,
        theta=th_final,
        u=u_final,
        b=b_final,
        eta=eta_final,
        mu=mu_final,
        deviance=dev_final,
        loglik=loglik,
        df_model=df_model,
        aic=aic,
        bic=bic,
        n_obs=n_obs,
        family=family,
        link=link,
        keep_cols=keep_cols,
        col_names=kept_names,
        var_corr=var_corr,
        ranef=ranef,
        is_singular=is_singular,
        converged=(len(conv_msgs) == 0),
        conv_messages=conv_msgs,
        blocks=list(blocks),
    )


def glmm_anova_from_fit(
    full_fit: GlmmFitResult,
    design: CompiledFixedDesign,
    y: np.ndarray,
    w: np.ndarray,
    blocks: Sequence[CompiledRandomBlock],
    *,
    family: str,
    link: str,
    anova_type: str,
    intercept_test: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute deterministic Type II/III LRT rows from a pre-fitted GLMM."""
    if len(design.term_labels) == 0:
        return [], []

    rows: list[dict[str, Any]] = []
    tests_to_run: list[tuple[str, slice, list[str]]] = []
    if intercept_test and design.include_intercept and anova_type == "3":
        tests_to_run.append(("(Intercept)", slice(0, 1), []))
    for t_lbl, t_comps, t_slice in zip(design.term_labels, design.term_comps, design.term_col_slices):
        tests_to_run.append((t_lbl, t_slice, t_comps))

    alt_cache: dict[tuple[int, ...], GlmmFitResult] = {}
    lrt_terms: list[dict[str, Any]] = []
    for t_lbl, t_slice, t_comps in tests_to_run:
        jasp.check_cancelled()
        higher_drop: set[int] = set()
        if anova_type == "2" and t_comps:
            # Match afex::mixed(type = 2): drop all terms of strictly higher order than t_comps
            t_order = len(t_comps)
            for u_comps, u_slice in zip(design.term_comps, design.term_col_slices):
                if len(u_comps) > t_order:
                    higher_drop.update(range(u_slice.start, u_slice.stop))

        cols_alt = [c for c in range(design.X.shape[1]) if c not in higher_drop]
        drop_t = set(range(t_slice.start, t_slice.stop))
        cols_null = [c for c in cols_alt if c not in drop_t]

        if not higher_drop:
            fit_alt = full_fit
        else:
            alt_key = tuple(cols_alt)
            if alt_key not in alt_cache:
                alt_cache[alt_key] = fit_glmm(
                    design.X[:, cols_alt], y, w,
                    [design.col_names[c] for c in cols_alt],
                    blocks, family=family, link=link, theta_start=full_fit.theta,
                    compute_hessian_vcov=False,
                )
            fit_alt = alt_cache[alt_key]

        fit_null = fit_glmm(
            design.X[:, cols_null], y, w,
            [design.col_names[c] for c in cols_null],
            blocks, family=family, link=link,
            theta_start=fit_alt.theta,
            compute_hessian_vcov=False,
        )

        df_chi = len(fit_alt.keep_cols) - len(fit_null.keep_cols)
        if df_chi <= 0:
            row = {
                "effect_raw": t_lbl,
                "df_val": 0,
                "stat": float("nan"),
                "pval": float("nan"),
                "pval_boot": float("nan"),
            }
            rows.append(row)
            lrt_terms.append({"row": row, "df_chi": 0})
            continue
        chisq = max(0.0, 2.0 * (fit_alt.loglik - fit_null.loglik))
        pval = float(stats.chi2.sf(chisq, df=df_chi))
        row = {
            "effect_raw": t_lbl,
            "df_val": int(df_chi),
            "stat": float(chisq),
            "pval": pval,
            "pval_boot": float("nan"),
        }
        rows.append(row)
        lrt_terms.append(
            {
                "row": row,
                "df_chi": int(df_chi),
                "cols_alt": cols_alt,
                "cols_null": cols_null,
                "fit_alt": fit_alt,
                "fit_null": fit_null,
                "chisq": float(chisq),
            }
        )

    return rows, lrt_terms


def glmm_parametric_bootstrap_from_lrt(
    design: CompiledFixedDesign,
    w: np.ndarray,
    blocks: Sequence[CompiledRandomBlock],
    lrt_terms: Sequence[Mapping[str, Any]],
    *,
    family: str,
    link: str,
    bootstrap_samples: int,
    seed: int | None,
) -> list[dict[str, Any]]:
    """Run Gaussian GLMM parametric bootstrap LRT p-values from pre-fitted null/alt models."""
    rng = np.random.default_rng(seed)
    out_rows: list[dict[str, Any]] = []
    for item in lrt_terms:
        row = dict(item["row"])
        if int(item["df_chi"]) <= 0 or family != "gaussian":
            out_rows.append(row)
            continue
        cols_alt = item["cols_alt"]
        cols_null = item["cols_null"]
        fit_alt: GlmmFitResult = item["fit_alt"]
        fit_null: GlmmFitResult = item["fit_null"]
        chisq = float(item["chisq"])
        Z_csc, q_tot = _build_sparse_Z(fit_null.n_obs, blocks)
        t_null_list = _unpack_T_list(fit_null.theta, blocks)
        X_null_k = design.X[:, cols_null][:, fit_null.keep_cols]
        mean_fixed = X_null_k @ fit_null.beta if X_null_k.shape[1] > 0 else np.zeros(fit_null.n_obs)
        ge_count = 0
        for b_idx in range(bootstrap_samples):
            if (b_idx & 15) == 0:
                jasp.check_cancelled()
            u_sim = rng.normal(size=q_tot)
            b_sim = _apply_lambda_right(u_sim, t_null_list, blocks, transpose=False) if q_tot > 0 else np.empty(0)
            eta_sim = mean_fixed + (Z_csc @ b_sim if q_tot > 0 else 0.0)
            mu_sim = _clamp_mu(family, link, eta_sim)
            y_sim = mu_sim + rng.normal(scale=fit_null.sigma, size=fit_null.n_obs)
            fa = fit_glmm(design.X[:, cols_alt], y_sim, w, [design.col_names[c] for c in cols_alt], blocks, family=family, link=link, theta_start=fit_alt.theta, compute_hessian_vcov=False)
            fn = fit_glmm(design.X[:, cols_null], y_sim, w, [design.col_names[c] for c in cols_null], blocks, family=family, link=link, theta_start=fit_null.theta, compute_hessian_vcov=False)
            if max(0.0, 2.0 * (fa.loglik - fn.loglik)) >= chisq - 1e-10:
                ge_count += 1
        row["pval_boot"] = float((1 + ge_count) / (1 + bootstrap_samples))
        out_rows.append(row)
    return out_rows


def glmm_anova_tests(
    design: CompiledFixedDesign,
    y: np.ndarray,
    w: np.ndarray,
    blocks: Sequence[CompiledRandomBlock],
    *,
    family: str,
    link: str,
    anova_type: str,
    test_method: str,
    intercept_test: bool,
    bootstrap_samples: int,
    seed: int | None,
) -> tuple[GlmmFitResult, list[dict[str, Any]]]:
    """Fit full GLMM and compute Type II/III LRT or parametric bootstrap (Gaussian only)."""
    if test_method == "parametricBootstrap" and family != "gaussian":
        raise ValueError(
            f"Parametric bootstrap is not supported for {family} family. "
            "Please use a different test method (e.g., likelihood ratio test)."
        )
    if family == "binomial" and len(design.term_labels) == 0:
        raise ValueError(
            "Mixed-effects models with a fixed intercept only are not supported for aggregated binomial family."
        )

    full_fit = fit_glmm(
        design.X, y, w, design.col_names, blocks, family=family, link=link, compute_hessian_vcov=True
    )
    rows, lrt_terms = glmm_anova_from_fit(
        full_fit,
        design,
        y,
        w,
        blocks,
        family=family,
        link=link,
        anova_type=anova_type,
        intercept_test=intercept_test,
    )
    if test_method == "parametricBootstrap" and lrt_terms:
        rows = glmm_parametric_bootstrap_from_lrt(
            design,
            w,
            blocks,
            lrt_terms,
            family=family,
            link=link,
            bootstrap_samples=bootstrap_samples,
            seed=seed,
        )
    return full_fit, rows
