"""Pure NumPy/SciPy Bates `lme4` profiled REML/ML Cholesky LMM solver with Satterthwaite & Kenward-Roger."""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import linalg, optimize, sparse, stats

import jasp

from ._common import (
    CompiledFixedDesign,
    CompiledRandomBlock,
    PreparedMixedData,
    design_row_for_cell,
)


@dataclass
class _PrecomputedCross:
    n_obs: int
    p: int
    q_tot: int
    Z_csc: sparse.csc_matrix
    G_zz: np.ndarray | None  # dense (q_tot, q_tot) when q_tot <= 1500
    G_zx: np.ndarray  # (q_tot, p)
    g_zy: np.ndarray  # (q_tot,)
    G_xx: np.ndarray  # (p, p)
    g_xy: np.ndarray  # (p,)
    yty: float


@dataclass
class LmmFitResult:
    beta: np.ndarray
    vcov: np.ndarray
    vcov_kr: np.ndarray | None
    sigma: float
    theta: np.ndarray
    u: np.ndarray
    b: np.ndarray
    fitted: np.ndarray
    residuals: np.ndarray
    deviance_or_reml: float
    loglik: float
    df_model: int
    aic: float
    bic: float
    reml: bool
    n_obs: int
    keep_cols: np.ndarray
    col_names: list[str]
    var_corr: list[dict[str, Any]]
    ranef: list[dict[str, Any]]
    is_singular: bool
    converged: bool
    conv_messages: list[str]
    # Internals retained for Satterthwaite / Kenward-Roger / LRT / PB
    pre: _PrecomputedCross
    blocks: list[CompiledRandomBlock]
    X_full: np.ndarray
    y: np.ndarray
    L_chol: np.ndarray | None = None
    satt_cov_psi: np.ndarray | None = None
    kr_cache: dict[str, Any] | None = None


def _build_sparse_Z(
    n_obs: int, blocks: Sequence[CompiledRandomBlock]
) -> tuple[sparse.csc_matrix, int]:
    rows_l: list[np.ndarray] = []
    cols_l: list[np.ndarray] = []
    data_l: list[np.ndarray] = []
    offset = 0
    obs_idx = np.arange(n_obs, dtype=np.int64)
    for blk in blocks:
        q = blk.q
        g_idx = blk.group_idx
        for k in range(q):
            rows_l.append(obs_idx)
            cols_l.append(offset + g_idx * q + k)
            data_l.append(blk.z_rows[:, k])
        offset += blk.n_groups * q
    if offset == 0:
        return sparse.csc_matrix((n_obs, 0), dtype=np.float64), 0
    Z = sparse.coo_matrix(
        (np.concatenate(data_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
        shape=(n_obs, offset),
    ).tocsc()
    return Z, offset


def _precompute_cross(
    X: np.ndarray,
    y: np.ndarray,
    blocks: Sequence[CompiledRandomBlock],
) -> _PrecomputedCross:
    n_obs, p = X.shape
    Z, q_tot = _build_sparse_Z(n_obs, blocks)
    G_zz = (Z.T @ Z).toarray() if q_tot <= 1500 else None
    G_zx = np.asarray(Z.T @ X, dtype=np.float64) if q_tot > 0 else np.empty((0, p), dtype=np.float64)
    g_zy = np.asarray(Z.T @ y, dtype=np.float64) if q_tot > 0 else np.empty(0, dtype=np.float64)
    G_xx = X.T @ X
    g_xy = X.T @ y
    yty = float(np.dot(y, y))
    return _PrecomputedCross(
        n_obs=n_obs,
        p=p,
        q_tot=q_tot,
        Z_csc=Z,
        G_zz=G_zz,
        G_zx=G_zx,
        g_zy=g_zy,
        G_xx=G_xx,
        g_xy=g_xy,
        yty=yty,
    )


def _theta_spec(blocks: Sequence[CompiledRandomBlock]) -> tuple[np.ndarray, list[tuple[float | None, float | None]], list[int]]:
    init_list: list[float] = []
    bounds: list[tuple[float | None, float | None]] = []
    diag_indices: list[int] = []
    idx = 0
    for blk in blocks:
        q = blk.q
        for c in range(q):
            for r in range(c, q):
                if r == c:
                    init_list.append(1.0)
                    bounds.append((0.0, None))
                    diag_indices.append(idx)
                else:
                    init_list.append(0.0)
                    bounds.append((None, None))
                idx += 1
    return np.array(init_list, dtype=np.float64), bounds, diag_indices


def _unpack_T_list(theta: np.ndarray, blocks: Sequence[CompiledRandomBlock]) -> list[np.ndarray]:
    t_list: list[np.ndarray] = []
    pos = 0
    for blk in blocks:
        q = blk.q
        T = np.zeros((q, q), dtype=np.float64)
        for c in range(q):
            for r in range(c, q):
                T[r, c] = float(theta[pos])
                pos += 1
        t_list.append(T)
    return t_list


def _build_lambda_csc(
    theta: np.ndarray, blocks: Sequence[CompiledRandomBlock], q_tot: int
) -> sparse.csc_matrix:
    t_list = _unpack_T_list(theta, blocks)
    sub_blocks: list[sparse.csc_matrix] = []
    for blk, T in zip(blocks, t_list):
        sub_blocks.append(sparse.kron(sparse.eye(blk.n_groups, format="csc"), sparse.csc_matrix(T), format="csc"))
    if not sub_blocks:
        return sparse.csc_matrix((0, 0), dtype=np.float64)
    return sparse.block_diag(sub_blocks, format="csc")


def _apply_lambda_right(
    mat: np.ndarray,
    t_list: Sequence[np.ndarray],
    blocks: Sequence[CompiledRandomBlock],
    *,
    transpose: bool = False,
) -> np.ndarray:
    """Compute `Lambda @ mat` (or `Lambda^T @ mat`) along axis 0 in O(q_tot * k) without sparse matmul."""
    out = np.empty_like(mat)
    offset = 0
    is_1d = mat.ndim == 1
    for blk, T in zip(blocks, t_list):
        q = blk.q
        jg = blk.n_groups
        span = jg * q
        Op = T.T if transpose else T
        sl = slice(offset, offset + span)
        if q == 1:
            out[sl] = Op[0, 0] * mat[sl]
        elif is_1d:
            out[sl] = (mat[sl].reshape(jg, q) @ Op.T).ravel()
        else:
            k = mat.shape[1]
            out[sl] = np.einsum("ab,jbc->jac", Op, mat[sl].reshape(jg, q, k)).reshape(span, k)
        offset += span
    return out


def _apply_lambda_left_right_sym(
    G_zz: np.ndarray,
    t_list: Sequence[np.ndarray],
    blocks: Sequence[CompiledRandomBlock],
) -> np.ndarray:
    """Compute `Lambda^T @ G_zz @ Lambda + I` exploiting block structure."""
    q_tot = G_zz.shape[0]
    C = np.empty((q_tot, q_tot), dtype=np.float64)
    # Apply Lambda^T on rows, then Lambda on cols
    tmp = np.empty_like(G_zz)
    off_r = 0
    for blk, T in zip(blocks, t_list):
        q = blk.q
        jg = blk.n_groups
        span = jg * q
        sl = slice(off_r, off_r + span)
        if q == 1:
            tmp[sl, :] = T[0, 0] * G_zz[sl, :]
        else:
            tmp[sl, :] = np.einsum("ba,jbc->jac", T, G_zz[sl, :].reshape(jg, q, q_tot)).reshape(span, q_tot)
        off_r += span
    off_c = 0
    for blk, T in zip(blocks, t_list):
        q = blk.q
        jg = blk.n_groups
        span = jg * q
        sl = slice(off_c, off_c + span)
        if q == 1:
            C[:, sl] = tmp[:, sl] * T[0, 0]
        else:
            C[:, sl] = np.einsum("rjc,ca->rja", tmp[:, sl].reshape(q_tot, jg, q), T).reshape(q_tot, span)
        off_c += span
    C.flat[:: q_tot + 1] += 1.0
    return C


@dataclass
class _ProfileEval:
    crit: float
    log_det_L: float
    log_det_Rx: float
    pwrss: float
    sigma: float
    beta: np.ndarray
    u: np.ndarray
    vcov_unscaled: np.ndarray
    L_chol: np.ndarray | None
    R_zx: np.ndarray


def _safe_cho_factor_upper(mat: np.ndarray) -> np.ndarray:
    try:
        Rx, _ = linalg.cho_factor(mat, lower=False, check_finite=False)
        return Rx
    except linalg.LinAlgError:
        sym = 0.5 * (mat + mat.T)
        p = sym.shape[0]
        eig_min = float(np.min(np.linalg.eigvalsh(sym)))
        diag_max = float(np.max(np.abs(np.diag(sym)))) if p > 0 else 1.0
        jitter = max(
            1e-12,
            (-eig_min if eig_min < 0.0 else 0.0) + 1e-10 * max(1.0, abs(eig_min), diag_max),
        )
        eye = np.eye(p, dtype=np.float64)
        for _ in range(8):
            try:
                Rx, _ = linalg.cho_factor(sym + jitter * eye, lower=False, check_finite=False)
                return Rx
            except linalg.LinAlgError:
                jitter *= 10.0
        w, v = np.linalg.eigh(sym)
        max_w = float(np.max(np.abs(w))) if len(w) else 1.0
        w = np.maximum(w, max(1e-12, 1e-14 * max_w))
        _, r = np.linalg.qr((v * np.sqrt(w)).T, mode="reduced")
        signs = np.where(np.diag(r) >= 0.0, 1.0, -1.0)[:, None]
        return r * signs


def _eval_profiled(
    theta: np.ndarray,
    pre: _PrecomputedCross,
    blocks: Sequence[CompiledRandomBlock],
    *,
    reml: bool,
    need_details: bool = False,
) -> _ProfileEval:
    n_obs = pre.n_obs
    p = pre.p
    t_list = _unpack_T_list(theta, blocks)

    # Fast path for single random block (e.g. 1 grouping factor): C is block diagonal (J, q, q)
    if len(blocks) == 1 and pre.G_zz is not None:
        blk = blocks[0]
        q = blk.q
        jg = blk.n_groups
        T = t_list[0]
        # Extract diagonal blocks of G_zz
        if q == 1:
            # G_zz is diagonal!
            diag_g = np.diag(pre.G_zz)
            t2 = T[0, 0] * T[0, 0]
            c_diag = t2 * diag_g + 1.0
            l_diag = np.sqrt(c_diag)
            log_det_L = float(np.sum(np.log(l_diag)))
            lt_gzy = T[0, 0] * pre.g_zy
            c_u = lt_gzy / l_diag
            lt_Gzx = T[0, 0] * pre.G_zx
            R_zx = lt_Gzx / l_diag[:, None]
            L_chol = np.diag(l_diag) if need_details else None
        else:
            # J blocks of size (q, q)
            # Extract block diagonal directly
            g_blk = np.zeros((jg, q, q), dtype=np.float64)
            for j in range(jg):
                s = j * q
                g_blk[j] = pre.G_zz[s : s + q, s : s + q]
            c_blk = np.einsum("ki,jkl,lm->jim", T, g_blk, T)
            c_blk[:, np.arange(q), np.arange(q)] += 1.0
            try:
                L_blk = np.linalg.cholesky(c_blk)  # (jg, q, q)
            except np.linalg.LinAlgError:
                L_blk = np.zeros_like(c_blk)
                for j in range(jg):
                    sym_j = 0.5 * (c_blk[j] + c_blk[j].T)
                    w, v = np.linalg.eigh(sym_j)
                    max_w = float(np.max(np.abs(w))) if len(w) else 1.0
                    w = np.maximum(w, max(1.0, 1e-14 * max_w))
                    _, r_j = np.linalg.qr((v * np.sqrt(w)).T, mode="reduced")
                    signs = np.where(np.diag(r_j) >= 0.0, 1.0, -1.0)[:, None]
                    L_blk[j] = (r_j * signs).T
            log_det_L = float(np.sum(np.log(np.diagonal(L_blk, axis1=1, axis2=2))))
            lt_gzy = _apply_lambda_right(pre.g_zy, t_list, blocks, transpose=True)
            lt_Gzx = _apply_lambda_right(pre.G_zx, t_list, blocks, transpose=True)
            c_u = np.linalg.solve(L_blk, lt_gzy.reshape(jg, q, 1)).ravel()
            R_zx = np.linalg.solve(L_blk, lt_Gzx.reshape(jg, q, p)).reshape(pre.q_tot, p)
            L_chol = linalg.block_diag(*L_blk) if need_details else None
    elif pre.G_zz is not None:
        C = _apply_lambda_left_right_sym(pre.G_zz, t_list, blocks)
        try:
            L_chol, lower = linalg.cho_factor(C, lower=True, check_finite=False)
        except linalg.LinAlgError:
            sym_c = 0.5 * (C + C.T)
            w, v = np.linalg.eigh(sym_c)
            max_w = float(np.max(np.abs(w))) if len(w) else 1.0
            w = np.maximum(w, max(1.0, 1e-14 * max_w))
            _, r_c = np.linalg.qr((v * np.sqrt(w)).T, mode="reduced")
            signs = np.where(np.diag(r_c) >= 0.0, 1.0, -1.0)[:, None]
            L_chol = (r_c * signs).T
            lower = True
        log_det_L = float(np.sum(np.log(np.diag(L_chol))))
        lt_gzy = _apply_lambda_right(pre.g_zy, t_list, blocks, transpose=True)
        lt_Gzx = _apply_lambda_right(pre.G_zx, t_list, blocks, transpose=True)
        c_u = linalg.solve_triangular(L_chol, lt_gzy, lower=True, check_finite=False)
        R_zx = linalg.solve_triangular(L_chol, lt_Gzx, lower=True, check_finite=False)
    else:
        Lam = _build_lambda_csc(theta, blocks, pre.q_tot)
        C_sp = (Lam.T @ pre.Z_csc.T @ pre.Z_csc @ Lam + sparse.eye(pre.q_tot, format="csc")).tocsc()
        lu = sparse.linalg.splu(C_sp)
        # Log det of SPD via LU diagonal (pivoted LU diag has signs, |diag| gives det)
        log_det_L = 0.5 * float(np.sum(np.log(np.abs(lu.U.diagonal()))))
        lt_gzy = _apply_lambda_right(pre.g_zy, t_list, blocks, transpose=True)
        lt_Gzx = _apply_lambda_right(pre.G_zx, t_list, blocks, transpose=True)
        # With splu on C = L L^T, we solve C directly without triangular L
        u_0 = lu.solve(lt_gzy)
        Cinv_lt_Gzx = lu.solve(lt_Gzx)
        cu_sq = float(np.dot(lt_gzy, u_0))
        xtx_proj = pre.G_xx - lt_Gzx.T @ Cinv_lt_Gzx
        xt_y_proj = pre.g_xy - lt_Gzx.T @ u_0
        if p > 0:
            Rx = _safe_cho_factor_upper(xtx_proj)
            log_det_Rx = float(np.sum(np.log(np.diag(Rx))))
            beta = linalg.cho_solve((Rx, False), xt_y_proj, check_finite=False)
            rx_beta_sq = float(np.dot(beta, xt_y_proj))
        else:
            Rx = np.empty((0, 0), dtype=np.float64)
            log_det_Rx = 0.0
            beta = np.empty(0, dtype=np.float64)
            rx_beta_sq = 0.0
        pwrss = max(pre.yty - cu_sq - rx_beta_sq, 1e-300)
        df_r = max(n_obs - p, 1) if reml else max(n_obs, 1)
        sigma = math.sqrt(pwrss / df_r)
        if reml:
            crit = 2.0 * log_det_L + 2.0 * log_det_Rx + df_r * (1.0 + math.log(2.0 * math.pi * pwrss / df_r))
        else:
            crit = 2.0 * log_det_L + n_obs * (1.0 + math.log(2.0 * math.pi * pwrss / n_obs))
        u = u_0 - Cinv_lt_Gzx @ beta if need_details else np.empty(0)
        vcov_unscaled = linalg.cho_solve((Rx, False), np.eye(p), check_finite=False) if (need_details and p > 0) else np.empty((0, 0))
        return _ProfileEval(
            crit=crit,
            log_det_L=log_det_L,
            log_det_Rx=log_det_Rx,
            pwrss=pwrss,
            sigma=sigma,
            beta=beta,
            u=u,
            vcov_unscaled=vcov_unscaled,
            L_chol=None,
            R_zx=np.empty((0, p)),
        )

    if p > 0:
        xtx_proj = pre.G_xx - R_zx.T @ R_zx
        Rx = _safe_cho_factor_upper(xtx_proj)
        log_det_Rx = float(np.sum(np.log(np.diag(Rx))))
        rhs = pre.g_xy - R_zx.T @ c_u
        beta = linalg.cho_solve((Rx, False), rhs, check_finite=False)
        rx_beta_sq = float(np.dot(beta, rhs))
    else:
        Rx = np.empty((0, 0), dtype=np.float64)
        log_det_Rx = 0.0
        beta = np.empty(0, dtype=np.float64)
        rx_beta_sq = 0.0

    pwrss = max(pre.yty - float(np.dot(c_u, c_u)) - rx_beta_sq, 1e-300)
    df_r = max(n_obs - p, 1) if reml else max(n_obs, 1)
    sigma = math.sqrt(pwrss / df_r)

    if reml:
        crit = 2.0 * log_det_L + 2.0 * log_det_Rx + df_r * (1.0 + math.log(2.0 * math.pi * pwrss / df_r))
    else:
        crit = 2.0 * log_det_L + n_obs * (1.0 + math.log(2.0 * math.pi * pwrss / n_obs))

    if need_details:
        rhs_u = c_u - (R_zx @ beta if p > 0 else 0.0)
        if len(blocks) == 1 and blocks[0].q == 1:
            u = rhs_u / np.diag(L_chol)
        elif len(blocks) == 1:
            q = blocks[0].q
            jg = blocks[0].n_groups
            u = np.empty_like(rhs_u)
            for j in range(jg):
                s = j * q
                u[s : s + q] = linalg.solve_triangular(
                    L_chol[s : s + q, s : s + q], rhs_u[s : s + q], lower=True, trans="T", check_finite=False
                )
        else:
            u = linalg.solve_triangular(L_chol, rhs_u, lower=True, trans="T", check_finite=False)
        vcov_unscaled = linalg.cho_solve((Rx, False), np.eye(p), check_finite=False) if p > 0 else np.empty((0, 0))
    else:
        u = np.empty(0, dtype=np.float64)
        vcov_unscaled = np.empty((0, 0), dtype=np.float64)

    return _ProfileEval(
        crit=crit,
        log_det_L=log_det_L,
        log_det_Rx=log_det_Rx,
        pwrss=pwrss,
        sigma=sigma,
        beta=beta,
        u=u,
        vcov_unscaled=vcov_unscaled,
        L_chol=L_chol,
        R_zx=R_zx,
    )


def _optimize_theta(
    pre: _PrecomputedCross,
    blocks: Sequence[CompiledRandomBlock],
    *,
    reml: bool,
    theta_start: np.ndarray | None = None,
    polish: bool = True,
) -> tuple[np.ndarray, _ProfileEval, bool, list[str]]:
    init, bounds, diag_idx = _theta_spec(blocks)
    if len(init) == 0:
        ev = _eval_profiled(init, pre, blocks, reml=reml, need_details=True)
        return init, ev, True, []

    def _obj(th: np.ndarray) -> float:
        try:
            ev = _eval_profiled(th, pre, blocks, reml=reml, need_details=False)
            return ev.crit if math.isfinite(ev.crit) else 1e30
        except Exception:
            return 1e30

    starts: list[np.ndarray] = []
    if theta_start is not None and len(theta_start) == len(init):
        starts.append(theta_start.copy())
        # When polishing a warm-started reduced LRT model, always also test an interior
        # cold start so the optimizer can escape non-global saddles (even when theta_start
        # is non-singular on the full model).
        if polish:
            cand_int = init.copy()
            starts.append(cand_int)
    else:
        # Try 3 quick radial scales to pick clean start
        best_val = math.inf
        x0 = init.copy()
        for sc in (0.25, 1.0, 2.5):
            cand = init.copy()
            cand[diag_idx] = sc
            v = _obj(cand)
            if v < best_val:
                best_val = v
                x0 = cand
        starts.append(x0)

    lbfgs_opts = (
        {"ftol": 1e-12, "gtol": 1e-8, "maxiter": 300}
        if polish
        else {"ftol": 1e-9, "gtol": 1e-6, "maxiter": 100}
    )
    res = None
    th_best = starts[0].copy()
    f_best = math.inf
    for st in starts:
        r_try = optimize.minimize(
            _obj,
            st,
            method="L-BFGS-B",
            bounds=bounds,
            options=lbfgs_opts,
        )
        tc = r_try.x.copy()
        tc[diag_idx] = np.maximum(0.0, tc[diag_idx])
        fc = _obj(tc)
        if fc < f_best:
            res = r_try
            th_best = tc
            f_best = fc
    assert res is not None

    # Polish with derivative-free Nelder-Mead (clamping diag >= 0) like lme4::Nelder_Mead / bobyqa
    if polish and len(init) <= 12:
        def _obj_clamp(th: np.ndarray) -> float:
            tc = th.copy()
            tc[diag_idx] = np.maximum(0.0, tc[diag_idx])
            # Penalize negative diag slightly so simplex stays on feasible side
            pen = 1e6 * float(np.sum(np.minimum(0.0, th[diag_idx]) ** 2))
            return _obj(tc) + pen

        res2 = optimize.minimize(
            _obj_clamp,
            th_best,
            method="Nelder-Mead",
            options={"xatol": 1e-9, "fatol": 1e-9, "maxiter": 300 * len(init)},
        )
        tc2 = res2.x.copy()
        tc2[diag_idx] = np.maximum(0.0, tc2[diag_idx])
        f2 = _obj(tc2)
        if f2 < f_best:
            th_best = tc2
            f_best = f2

    ev_final = _eval_profiled(th_best, pre, blocks, reml=reml, need_details=True)
    conv_msgs: list[str] = []
    if not res.success and res.status not in (0, 1):
        conv_msgs.append(str(res.message))
    return th_best, ev_final, bool(res.success or math.isfinite(ev_final.crit)), conv_msgs


def _select_full_rank_cols(X: np.ndarray) -> np.ndarray:
    """Select full-rank fixed-effect columns left-to-right via Modified Gram-Schmidt."""
    if X.shape[1] == 0:
        return np.empty(0, dtype=np.int64)
    q_cols: list[np.ndarray] = []
    keep: list[int] = []
    for j in range(X.shape[1]):
        v = X[:, j].astype(np.float64).copy()
        orig_norm = float(np.linalg.norm(v))
        if orig_norm <= 1e-12:
            continue
        for q in q_cols:
            v -= float(np.dot(q, v)) * q
        rem = float(np.linalg.norm(v))
        if rem > 1e-7 * orig_norm:
            q_cols.append(v / rem)
            keep.append(j)
    return np.asarray(keep, dtype=np.int64)


def _extract_var_corr_and_ranef(
    theta: np.ndarray,
    sigma: float,
    u: np.ndarray,
    blocks: Sequence[CompiledRandomBlock],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], np.ndarray, bool]:
    t_list = _unpack_T_list(theta, blocks)
    b_vec = _apply_lambda_right(u, t_list, blocks, transpose=False)

    # Group by parent_spec_idx
    by_parent: dict[int, list[int]] = {}
    for g, blk in enumerate(blocks):
        by_parent.setdefault(blk.parent_spec_idx, []).append(g)

    var_corr: list[dict[str, Any]] = []
    ranef: list[dict[str, Any]] = []
    is_singular = False
    blk_offsets: list[int] = []
    off = 0
    for blk in blocks:
        blk_offsets.append(off)
        off += blk.n_groups * blk.q

    for _pidx, g_indices in sorted(by_parent.items()):
        first = blocks[g_indices[0]]
        if first.correlated and len(g_indices) == 1:
            g = g_indices[0]
            blk = blocks[g]
            T = t_list[g]
            G_cov = (sigma * sigma) * (T @ T.T)
            variances = np.maximum(np.diag(G_cov), 0.0)
            stds = np.sqrt(variances)
            if np.any(stds < 1e-4):
                is_singular = True
            q = blk.q
            corr = np.eye(q, dtype=np.float64)
            for i in range(q):
                for j in range(i):
                    denom = stds[i] * stds[j]
                    val = float(np.clip(G_cov[i, j] / denom, -1.0, 1.0)) if denom > 0 else 0.0
                    corr[i, j] = val
                    corr[j, i] = val
            # Check correlation boundary singularity (+/- 1)
            if q > 1:
                evals = np.linalg.eigvalsh(G_cov)
                if np.any(evals <= 1e-8 * max(float(np.max(variances)), 1.0)):
                    is_singular = True

            s_off = blk_offsets[g]
            b_mat = b_vec[s_off : s_off + blk.n_groups * q].reshape(blk.n_groups, q)
            var_corr.append(
                {
                    "group_var": blk.group_var,
                    "n_groups": blk.n_groups,
                    "correlated": True,
                    "term_names": list(blk.term_names),
                    "std_devs": stds.tolist(),
                    "variances": variances.tolist(),
                    "correlations": corr.tolist(),
                }
            )
            ranef.append(
                {
                    "group_var": blk.group_var,
                    "group_levels": list(blk.group_levels),
                    "term_names": list(blk.term_names),
                    "estimates": b_mat.tolist(),
                }
            )
        else:
            term_names: list[str] = []
            b_cols: list[np.ndarray] = []
            for g in g_indices:
                blk = blocks[g]
                T = t_list[g]
                sd_val = abs(float(sigma * T[0, 0]))
                if sd_val < 1e-4:
                    is_singular = True
                t_nm = blk.term_names[0]
                term_names.append(t_nm)
                s_off = blk_offsets[g]
                b_cols.append(b_vec[s_off : s_off + blk.n_groups])
                # Emit one Variance Estimates table per uncorrelated split block (matching lme4/PR #339)
                var_corr.append(
                    {
                        "group_var": first.group_var,
                        "n_groups": first.n_groups,
                        "correlated": False,
                        "term_names": [t_nm],
                        "std_devs": [sd_val],
                        "variances": [sd_val * sd_val],
                        "correlations": [[1.0]],
                    }
                )
            b_mat = np.column_stack(b_cols)
            ranef.append(
                {
                    "group_var": first.group_var,
                    "group_levels": list(first.group_levels),
                    "term_names": term_names,
                    "estimates": b_mat.tolist(),
                }
            )

    return var_corr, ranef, b_vec, is_singular


def fit_lmm(
    X: np.ndarray,
    y: np.ndarray,
    col_names: Sequence[str],
    blocks: Sequence[CompiledRandomBlock],
    *,
    reml: bool = True,
    theta_start: np.ndarray | None = None,
    safe_to_display: dict[str, str] | None = None,
) -> LmmFitResult:
    # Match lme4:::checkZdims (check.nobs.vs.nRE = "stop") so unidentifiable models fail fast.
    n_obs = len(y)
    for blk in blocks:
        n_re_blk = blk.n_groups * blk.q
        if n_re_blk >= n_obs:
            grp_disp = (safe_to_display or {}).get(blk.group_var, blk.group_var)
            raise ValueError(
                f"number of observations (={n_obs}) <= number of random effects (={n_re_blk}) "
                f"for grouping factor '{grp_disp}'; the random-effects parameters and "
                "the residual variance (or scale parameter) are probably unidentifiable."
            )

    keep_cols = _select_full_rank_cols(X)
    X_red = np.ascontiguousarray(X[:, keep_cols], dtype=np.float64)
    kept_names = [col_names[i] for i in keep_cols]
    pre = _precompute_cross(X_red, y, blocks)
    theta, ev, converged, conv_msgs = _optimize_theta(
        pre, blocks, reml=reml, theta_start=theta_start
    )

    var_corr, ranef, b_vec, is_singular = _extract_var_corr_and_ranef(
        theta, ev.sigma, ev.u, blocks
    )
    fitted = (X_red @ ev.beta if pre.p > 0 else np.zeros(pre.n_obs)) + (
        pre.Z_csc @ b_vec if pre.q_tot > 0 else 0.0
    )
    residuals = y - fitted
    vcov = (ev.sigma * ev.sigma) * ev.vcov_unscaled
    loglik = -0.5 * ev.crit
    df_model = pre.p + len(theta) + 1
    aic = ev.crit + 2.0 * df_model
    bic = ev.crit + math.log(max(pre.n_obs, 1)) * df_model

    return LmmFitResult(
        beta=ev.beta,
        vcov=vcov,
        vcov_kr=None,
        sigma=ev.sigma,
        theta=theta,
        u=ev.u,
        b=b_vec,
        fitted=fitted,
        residuals=residuals,
        deviance_or_reml=ev.crit,
        loglik=loglik,
        df_model=df_model,
        aic=aic,
        bic=bic,
        reml=reml,
        n_obs=pre.n_obs,
        keep_cols=keep_cols,
        col_names=kept_names,
        var_corr=var_corr,
        ranef=ranef,
        is_singular=is_singular,
        converged=converged,
        conv_messages=conv_msgs,
        pre=pre,
        blocks=list(blocks),
        X_full=X,
        y=y,
        L_chol=ev.L_chol,
    )


# ── Satterthwaite (`lmerTest`) Covariance & Denominator df ───────────────────


def _unprofiled_reml_dev(
    psi: np.ndarray,
    pre: _PrecomputedCross,
    blocks: Sequence[CompiledRandomBlock],
    *,
    reml: bool = True,
) -> float:
    theta = psi[:-1]
    sigma = max(float(psi[-1]), 1e-12)
    ev = _eval_profiled(theta, pre, blocks, reml=reml, need_details=False)
    df_r = max(pre.n_obs - pre.p, 1) if reml else max(pre.n_obs, 1)
    return (
        2.0 * ev.log_det_L
        + (2.0 * ev.log_det_Rx if reml else 0.0)
        + df_r * math.log(2.0 * math.pi * sigma * sigma)
        + ev.pwrss / (sigma * sigma)
    )


def _compute_satterthwaite_cov_psi(fit: LmmFitResult) -> np.ndarray:
    if fit.satt_cov_psi is not None:
        return fit.satt_cov_psi
    psi = np.concatenate([fit.theta, [fit.sigma]])
    k = len(psi)
    h = np.array([1e-4 * max(1.0, abs(float(v))) for v in psi], dtype=np.float64)
    # Keep sigma - h[-1] strictly positive
    h[-1] = min(h[-1], 0.25 * max(fit.sigma, 1e-8))

    reml_flag = fit.reml
    f0 = _unprofiled_reml_dev(psi, fit.pre, fit.blocks, reml=reml_flag)
    H = np.zeros((k, k), dtype=np.float64)
    for i in range(k):
        ei = np.zeros(k, dtype=np.float64)
        ei[i] = h[i]
        fp = _unprofiled_reml_dev(psi + ei, fit.pre, fit.blocks, reml=reml_flag)
        fm = _unprofiled_reml_dev(psi - ei, fit.pre, fit.blocks, reml=reml_flag)
        H[i, i] = (fp - 2.0 * f0 + fm) / (h[i] * h[i])
        for j in range(i + 1, k):
            ej = np.zeros(k, dtype=np.float64)
            ej[j] = h[j]
            fpp = _unprofiled_reml_dev(psi + ei + ej, fit.pre, fit.blocks, reml=reml_flag)
            fpm = _unprofiled_reml_dev(psi + ei - ej, fit.pre, fit.blocks, reml=reml_flag)
            fmp = _unprofiled_reml_dev(psi - ei + ej, fit.pre, fit.blocks, reml=reml_flag)
            fmm = _unprofiled_reml_dev(psi - ei - ej, fit.pre, fit.blocks, reml=reml_flag)
            val = (fpp - fpm - fmp + fmm) / (4.0 * h[i] * h[j])
            H[i, j] = val
            H[j, i] = val

    # Observed Fisher info = 0.5 * H => Cov(psi) = 2 * H^{-1}
    evals, evecs = np.linalg.eigh(0.5 * (H + H.T))
    max_eig = float(np.max(np.abs(evals))) if len(evals) else 1.0
    tol = max(1e-10, 1e-9 * max_eig)
    inv_eigs = np.where(evals > tol, 1.0 / evals, 0.0)
    cov_psi = 2.0 * (evecs @ np.diag(inv_eigs) @ evecs.T)
    fit.satt_cov_psi = cov_psi
    return cov_psi


def _vcov_derivatives_wrt_psi(fit: LmmFitResult) -> list[np.ndarray]:
    """Compute `[dV/d(theta_1), ..., dV/d(theta_m), dV/d(sigma)]`."""
    m = len(fit.theta)
    s2 = fit.sigma * fit.sigma
    reml_flag = fit.reml
    derivs: list[np.ndarray] = []
    for i in range(m):
        h_i = 1e-4 * max(1.0, abs(float(fit.theta[i])))
        ei = np.zeros(m, dtype=np.float64)
        ei[i] = h_i
        vp = s2 * _eval_profiled(fit.theta + ei, fit.pre, fit.blocks, reml=reml_flag, need_details=True).vcov_unscaled
        vm = s2 * _eval_profiled(fit.theta - ei, fit.pre, fit.blocks, reml=reml_flag, need_details=True).vcov_unscaled
        derivs.append((vp - vm) / (2.0 * h_i))
    derivs.append((2.0 / max(fit.sigma, 1e-12)) * fit.vcov)
    return derivs


def satterthwaite_contrast(
    fit: LmmFitResult,
    L: np.ndarray,
) -> tuple[float, float, float, float]:
    """Evaluate Satterthwaite F-test `(F, df1, df2, pval)` for contrast matrix `L` (`r x p_kept`)."""
    L_mat = np.atleast_2d(np.asarray(L, dtype=np.float64))
    p_kept = len(fit.beta)
    if L_mat.shape[1] != p_kept:
        raise ValueError(f"Contrast width {L_mat.shape[1]} != kept columns {p_kept}")
    # Reduce L to full row rank
    u, s, vt = np.linalg.svd(L_mat, full_matrices=False)
    rank = int(np.sum(s > 1e-10 * (s[0] if len(s) else 1.0)))
    if rank == 0:
        return float("nan"), 0.0, float("nan"), float("nan")
    C = np.diag(s[:rank]) @ vt[:rank, :] if rank < L_mat.shape[0] else L_mat

    cov_psi = _compute_satterthwaite_cov_psi(fit)
    dV_list = _vcov_derivatives_wrt_psi(fit)

    Vc = C @ fit.vcov @ C.T
    Vc = 0.5 * (Vc + Vc.T)
    eigvals, eigvecs = np.linalg.eigh(Vc)
    eigvals = np.maximum(eigvals, 1e-15)
    C_orth = eigvecs.T @ C  # (rank, p_kept)
    est_orth = C_orth @ fit.beta
    F_stat = float(np.sum((est_orth ** 2) / eigvals)) / rank

    nu_list: list[float] = []
    for m_idx in range(rank):
        cm = C_orth[m_idx, :]
        vm = float(eigvals[m_idx])
        g = np.array([float(cm @ dV @ cm) for dV in dV_list], dtype=np.float64)
        denom = float(g @ cov_psi @ g)
        if denom > 1e-18 and vm > 0.0:
            nu_m = (2.0 * vm * vm) / denom
        else:
            nu_m = float(max(fit.n_obs - p_kept, 1))
        nu_list.append(max(nu_m, 1.0))

    if rank == 1:
        df2 = nu_list[0]
    else:
        if any(nu <= 2.0 for nu in nu_list):
            df2 = 2.0
        else:
            E = sum(nu / (nu - 2.0) for nu in nu_list)
            df2 = (2.0 * E / (E - rank)) if E > rank else 2.0

    df2 = max(float(df2), 1.0)
    pval = float(stats.f.sf(max(F_stat, 0.0), dfn=rank, dfd=df2))
    return F_stat, float(rank), df2, pval


def satterthwaite_1d_dfs(fit: LmmFitResult, contrasts: np.ndarray) -> np.ndarray:
    """Compute Satterthwaite denominator df for each row of `contrasts` (`k x p_kept`)."""
    cov_psi = _compute_satterthwaite_cov_psi(fit)
    dV_list = _vcov_derivatives_wrt_psi(fit)
    dfs = np.empty(contrasts.shape[0], dtype=np.float64)
    fallback_df = float(max(fit.n_obs - len(fit.beta), 1))
    for i in range(contrasts.shape[0]):
        c = contrasts[i, :]
        v = float(c @ fit.vcov @ c)
        g = np.array([float(c @ dV @ c) for dV in dV_list], dtype=np.float64)
        denom = float(g @ cov_psi @ g)
        if denom > 1e-18 and v > 0.0:
            dfs[i] = max((2.0 * v * v) / denom, 1.0)
        else:
            dfs[i] = fallback_df
    return dfs


# ── Kenward-Roger (`pbkrtest`) Adjusted Covariance & Scaled F-Test ───────────


def _ensure_kr_cache(fit: LmmFitResult) -> dict[str, Any]:
    if fit.kr_cache is not None:
        return fit.kr_cache

    n = fit.pre.n_obs
    p = fit.pre.p
    X = fit.X_full[:, fit.keep_cols]
    blocks = fit.blocks
    s2 = fit.sigma * fit.sigma
    Lam = _build_lambda_csc(fit.theta, blocks, fit.pre.q_tot)
    Z_tilde = fit.pre.Z_csc @ Lam  # sparse (N, q_tot)

    # K = Z_tilde @ L^{-T} (or dense N x q_tot when q_tot <= 600)
    # Using sigma^-2 (I - Z_tilde C^{-1} Z_tilde^T)
    if fit.L_chol is not None:
        L_chol = fit.L_chol
        def _sigma_inv(M: np.ndarray) -> np.ndarray:
            zt_m = np.asarray(Z_tilde.T @ M, dtype=np.float64)
            sol = linalg.cho_solve((L_chol, True), zt_m, check_finite=False)
            return (M - np.asarray(Z_tilde @ sol, dtype=np.float64)) / s2
        # For tr(Sigma^{-2}): K = (L^{-1} Z_tilde^T)^T
        zt_dense = Z_tilde.toarray()
        kt = linalg.solve_triangular(L_chol, zt_dense.T, lower=True, check_finite=False)
        ktk = kt @ kt.T
        tr_sigma_inv2 = (n - 2.0 * float(np.trace(ktk)) + float(np.sum(ktk * ktk))) / (s2 * s2)
    else:
        C_sp = (Z_tilde.T @ Z_tilde + sparse.eye(fit.pre.q_tot, format="csc")).tocsc()
        lu = sparse.linalg.splu(C_sp)
        def _sigma_inv(M: np.ndarray) -> np.ndarray:
            zt_m = np.asarray(Z_tilde.T @ M, dtype=np.float64)
            sol = lu.solve(zt_m)
            return (M - np.asarray(Z_tilde @ sol, dtype=np.float64)) / s2
        tr_sigma_inv2 = float("nan")

    W_X = _sigma_inv(X) if p > 0 else np.empty((n, 0), dtype=np.float64)
    Sin_W_X = _sigma_inv(W_X) if p > 0 else np.empty((n, 0), dtype=np.float64)
    Phi = fit.vcov  # = (X^T Sigma^{-1} X)^{-1}

    # Build sparse group indicator matrices U_{g, a} for each block & random term
    u_mats: list[list[sparse.csc_matrix]] = []
    w_u_mats: list[list[np.ndarray]] = []
    a_mats: list[list[np.ndarray]] = []  # W_X^T @ U_{g,a} (p x J_g)
    p_u_mats: list[list[np.ndarray]] = []  # P_Sigma @ U_{g,a} (N x J_g)

    obs_idx = np.arange(n, dtype=np.int64)
    for blk in blocks:
        um_g: list[sparse.csc_matrix] = []
        wum_g: list[np.ndarray] = []
        am_g: list[np.ndarray] = []
        pum_g: list[np.ndarray] = []
        for k in range(blk.q):
            U = sparse.coo_matrix(
                (blk.z_rows[:, k], (obs_idx, blk.group_idx)),
                shape=(n, blk.n_groups),
            ).tocsc()
            WU = _sigma_inv(U.toarray())
            A = W_X.T @ U.toarray() if p > 0 else np.empty((0, blk.n_groups), dtype=np.float64)
            PU = WU - (W_X @ (Phi @ A) if p > 0 else 0.0)
            um_g.append(U)
            wum_g.append(WU)
            am_g.append(A)
            pum_g.append(PU)
        u_mats.append(um_g)
        w_u_mats.append(wum_g)
        a_mats.append(am_g)
        p_u_mats.append(pum_g)

    # Enumerate linear variance parameters phi: [(type='var', g, a, b), ..., ('resid',)]
    # Each factor entry is sum_{(u,v) in pairs} U_{g,u} U_{g,v}^T
    param_specs: list[tuple[str, int, list[tuple[int, int]]]] = []
    for g, blk in enumerate(blocks):
        if blk.correlated:
            for a in range(blk.q):
                for b in range(a + 1):
                    pairs = [(a, a)] if a == b else [(a, b), (b, a)]
                    param_specs.append(("block", g, pairs))
        else:
            param_specs.append(("block", g, [(0, 0)]))
    param_specs.append(("resid", -1, []))
    n_par = len(param_specs)

    # Precompute cross-block matrices U_{g,a}^T W_{U_{h,b}} and U_{g,a}^T P_Sigma U_{h,b}
    B_cache: dict[tuple[int, int, int, int], np.ndarray] = {}
    S_cache: dict[tuple[int, int, int, int], np.ndarray] = {}
    for g1, blk1 in enumerate(blocks):
        for a1 in range(blk1.q):
            U1 = u_mats[g1][a1]
            A1 = a_mats[g1][a1]
            for g2, blk2 in enumerate(blocks):
                for a2 in range(blk2.q):
                    B = np.asarray(U1.T @ w_u_mats[g2][a2], dtype=np.float64)
                    B_cache[(g1, a1, g2, a2)] = B
                    A2 = a_mats[g2][a2]
                    S_cache[(g1, a1, g2, a2)] = B - (A1.T @ Phi @ A2 if p > 0 else 0.0)

    # Compute P_r (p x p) and Q_{rs} (p x p) and Expected Info I_E (n_par x n_par)
    P_list: list[np.ndarray] = []
    for kind, g, pairs in param_specs:
        if kind == "resid":
            P_list.append(W_X.T @ W_X if p > 0 else np.empty((0, 0)))
        else:
            Pm = np.zeros((p, p), dtype=np.float64)
            for u, v in pairs:
                Pm += a_mats[g][u] @ a_mats[g][v].T
            P_list.append(Pm)

    Q_mat: list[list[np.ndarray]] = [[np.zeros((p, p)) for _ in range(n_par)] for _ in range(n_par)]
    I_E = np.zeros((n_par, n_par), dtype=np.float64)

    for r in range(n_par):
        kr, gr, pr_pairs = param_specs[r]
        for s in range(r, n_par):
            ks, gs, ps_pairs = param_specs[s]
            if kr == "block" and ks == "block":
                q_rs = np.zeros((p, p), dtype=np.float64)
                tr_val = 0.0
                for u, v in pr_pairs:
                    for w, z in ps_pairs:
                        if p > 0:
                            q_rs += a_mats[gr][u] @ B_cache[(gr, v, gs, w)] @ a_mats[gs][z].T
                        # tr(P U_u U_v^T P U_w U_z^T) = sum(S_{z,u} * S_{v,w}^T)
                        tr_val += float(np.sum(S_cache[(gs, z, gr, u)] * S_cache[(gr, v, gs, w)].T))
                Q_mat[r][s] = q_rs
                Q_mat[s][r] = q_rs.T
                ie_val = 0.5 * tr_val
                I_E[r, s] = ie_val
                I_E[s, r] = ie_val
            elif kr == "block" and ks == "resid":
                q_rs = np.zeros((p, p), dtype=np.float64)
                tr_val = 0.0
                for u, v in pr_pairs:
                    if p > 0:
                        U_v_SinWX = np.asarray(u_mats[gr][v].T @ Sin_W_X, dtype=np.float64)
                        q_rs += a_mats[gr][u] @ U_v_SinWX
                    tr_val += float(np.sum(p_u_mats[gr][v] * p_u_mats[gr][u]))
                Q_mat[r][s] = q_rs
                Q_mat[s][r] = q_rs.T
                ie_val = 0.5 * tr_val
                I_E[r, s] = ie_val
                I_E[s, r] = ie_val
            else:  # both resid
                Q_mat[r][s] = W_X.T @ Sin_W_X if p > 0 else np.empty((0, 0))
                if not math.isfinite(tr_sigma_inv2):
                    # Exact fallback if splu path
                    P_full = _sigma_inv(np.eye(n)) - (W_X @ Phi @ W_X.T if p > 0 else 0.0)
                    tr_p2 = float(np.sum(P_full * P_full))
                else:
                    t1 = float(np.trace(Phi @ (W_X.T @ Sin_W_X))) if p > 0 else 0.0
                    M_wx = Phi @ (W_X.T @ W_X) if p > 0 else np.empty((0, 0))
                    t2 = float(np.sum(M_wx * M_wx.T)) if p > 0 else 0.0
                    tr_p2 = tr_sigma_inv2 - 2.0 * t1 + t2
                I_E[r, s] = 0.5 * tr_p2

    W_cov = np.linalg.pinv(0.5 * (I_E + I_E.T), rcond=1e-11)

    # Kenward & Roger (1997) adjusted covariance:
    # Phi_A = Phi + 2 * Phi * sum_{r,s} W_{rs} (Q_{rs} - P_r Phi P_s) * Phi
    inner = np.zeros((p, p), dtype=np.float64)
    for r in range(n_par):
        for s in range(n_par):
            w_rs = W_cov[r, s]
            if w_rs != 0.0:
                inner += w_rs * (Q_mat[r][s] - P_list[r] @ Phi @ P_list[s])
    Phi_A = Phi + 2.0 * (Phi @ inner @ Phi)
    Phi_A = 0.5 * (Phi_A + Phi_A.T)
    fit.vcov_kr = Phi_A

    cache = {
        "Phi": Phi,
        "Phi_A": Phi_A,
        "W_cov": W_cov,
        "P_list": P_list,
    }
    fit.kr_cache = cache
    return cache


def kenward_roger_contrast(
    fit: LmmFitResult,
    L: np.ndarray,
) -> tuple[float, float, float, float]:
    """Evaluate Kenward-Roger adjusted F-test `(F_KR, df1, df2, pval)` matching `pbkrtest::KRmodcomp`."""
    L_mat = np.atleast_2d(np.asarray(L, dtype=np.float64))
    p_kept = len(fit.beta)
    if L_mat.shape[1] != p_kept:
        raise ValueError(f"Contrast width {L_mat.shape[1]} != kept columns {p_kept}")
    _, s, vt = np.linalg.svd(L_mat, full_matrices=False)
    rank = int(np.sum(s > 1e-10 * (s[0] if len(s) else 1.0)))
    if rank == 0:
        return float("nan"), 0.0, float("nan"), float("nan")
    C = np.diag(s[:rank]) @ vt[:rank, :] if rank < L_mat.shape[0] else L_mat

    cache = _ensure_kr_cache(fit)
    Phi = cache["Phi"]
    Phi_A = cache["Phi_A"]
    W_cov = cache["W_cov"]
    P_list = cache["P_list"]

    est = C @ fit.beta
    VA = C @ Phi_A @ C.T
    F_A = float(est.T @ np.linalg.solve(VA, est)) / rank

    V = C @ Phi @ C.T
    Theta = C.T @ np.linalg.solve(V, C)
    # T_r = Theta @ Phi @ P_r @ Phi
    T_mats = [Theta @ Phi @ P_r @ Phi for P_r in P_list]
    tr_T = [float(np.trace(Tm)) for Tm in T_mats]

    n_par = len(P_list)
    A1 = 0.0
    A2 = 0.0
    for r in range(n_par):
        for s_idx in range(n_par):
            w_rs = float(W_cov[r, s_idx])
            if w_rs == 0.0:
                continue
            A1 += w_rs * tr_T[r] * tr_T[s_idx]
            A2 += w_rs * float(np.sum(T_mats[r] * T_mats[s_idx].T))

    ell = float(rank)
    if A2 <= 1e-14:
        df2 = float(max(fit.n_obs - p_kept, 1))
        lam = 1.0
    elif rank == 1:
        # Exact analytical KR limit for 1D tests: 4 + 3/(rho - 1) == 2/A2 and lam == 1
        # identically without clamping negative intermediate denominators when A2 >= 0.5.
        df2 = 2.0 / A2
        lam = 1.0
    else:
        B = (A1 + 6.0 * A2) / (2.0 * ell)
        g_kr = ((ell + 1.0) * A1 - (ell + 4.0) * A2) / ((ell + 2.0) * A2)
        denom_c = 3.0 * ell + 2.0 * (1.0 - g_kr)
        c1 = g_kr / denom_c
        c2 = (ell - g_kr) / denom_c
        c3 = (ell + 2.0 - g_kr) / denom_c

        e_star = 1.0 / max(1.0 - A2 / ell, 1e-8)
        v_star = (2.0 / ell) * (1.0 + c1 * B) / (max(1.0 - c2 * B, 1e-8) ** 2 * max(1.0 - c3 * B, 1e-8))
        rho = v_star / (2.0 * e_star * e_star / ell)
        if rho <= 1.0 + 1e-12:
            df2 = float(max(fit.n_obs - p_kept, 1))
            lam = 1.0
        else:
            df2 = 4.0 + (ell + 2.0) / (rho - 1.0)
            lam = df2 / (e_star * max(df2 - 2.0, 1e-8))

    F_kr = max(0.0, float(lam * F_A))
    df2 = max(float(df2), 1.0)
    pval = float(stats.f.sf(F_kr, dfn=rank, dfd=df2))
    return F_kr, ell, df2, pval


def kenward_roger_1d_dfs(fit: LmmFitResult, contrasts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute KR adjusted SEs and denominator dfs for 1D contrast rows `(k x p_kept)`."""
    cache = _ensure_kr_cache(fit)
    Phi_A = cache["Phi_A"]
    ses = np.empty(contrasts.shape[0], dtype=np.float64)
    dfs = np.empty(contrasts.shape[0], dtype=np.float64)
    for i in range(contrasts.shape[0]):
        c = contrasts[i : i + 1, :]
        ses[i] = math.sqrt(max(float((c @ Phi_A @ c.T)[0, 0]), 0.0))
        _, _, df2, _ = kenward_roger_contrast(fit, c)
        dfs[i] = df2
    return ses, dfs


# ── Type II / III ANOVA, LRT & Parametric Bootstrap ──────────────────────────


def _term_is_marginal(sub_comps: Sequence[str], super_comps: Sequence[str]) -> bool:
    return set(sub_comps).issubset(set(super_comps)) and set(sub_comps) != set(super_comps)


def _sas_contains(
    sub_comps: Sequence[str],
    super_comps: Sequence[str],
    cont_set: set[str],
) -> bool:
    """SAS Type II containment: identical continuous vars and strict subset of factor vars."""
    sub_c = [c for c in sub_comps if c in cont_set]
    sup_c = [c for c in super_comps if c in cont_set]
    if set(sub_c) != set(sup_c):
        return False
    sub_f = {c for c in sub_comps if c not in cont_set}
    sup_f = {c for c in super_comps if c not in cont_set}
    return sub_f.issubset(sup_f) and sub_f != sup_f


def _build_balanced_ref_matrix(
    prep: PreparedMixedData | None,
    design: CompiledFixedDesign,
    keep_cols: np.ndarray,
) -> np.ndarray:
    """Construct observed factor combos x {-1, +1} continuous grid for SAS Type III L."""
    fe_vars_order = list(dict.fromkeys([c for comps in design.term_comps for c in comps]))
    fac_vars = [v for v in fe_vars_order if v in design.factor_levels]
    num_vars = [v for v in fe_vars_order if v in design.cont_means]

    if fac_vars and prep is not None:
        obs_fac = sorted(
            set(tuple(int(prep.factor_codes_safe[v][r]) for v in fac_vars) for r in range(prep.n_obs))
        )
    elif fac_vars:
        obs_fac = list(itertools.product(*[range(len(design.factor_levels[v])) for v in fac_vars]))
    else:
        obs_fac = [()]

    num_axes = [[-1.0, 1.0] for _ in num_vars]
    ref_rows: list[np.ndarray] = []
    for fc in obs_fac:
        fmap = {v: c for v, c in zip(fac_vars, fc)}
        for nc in (itertools.product(*num_axes) if num_vars else [()]):
            cmap = {v: float(nv) for v, nv in zip(num_vars, nc)}
            ref_rows.append(design_row_for_cell(design, fmap, cmap))
    return np.asarray(ref_rows, dtype=np.float64)[:, keep_cols]


def _sas_type3_L_matrix(
    prep: PreparedMixedData | None,
    design: CompiledFixedDesign,
    keep_cols: np.ndarray,
    t_idx: int,
) -> np.ndarray:
    """Construct coding-invariant SAS Type III estimable contrast matrix `L` for term `t_idx`."""
    p_kept = len(keep_cols)
    orig_to_kept = {int(oc): k for k, oc in enumerate(keep_cols)}
    t_comps = design.term_comps[t_idx] if t_idx >= 0 else []
    t_slice = design.term_col_slices[t_idx] if t_idx >= 0 else slice(0, 1)
    t_kept = [orig_to_kept[c] for c in range(t_slice.start, t_slice.stop) if c in orig_to_kept]
    if not t_kept or p_kept == 0:
        return np.zeros((0, p_kept), dtype=np.float64)

    X_ref = _build_balanced_ref_matrix(prep, design, keep_cols)
    if t_idx < 0:
        g2_set = set(t_kept)
        g3_list = [k for k in range(p_kept) if k not in g2_set]
        g1_list: list[int] = []
    else:
        t_set = set(t_comps)
        g2_set = set(t_kept)
        g3_list = []
        for u_idx, (u_comps, u_slice) in enumerate(zip(design.term_comps, design.term_col_slices)):
            if u_idx != t_idx and t_set.issubset(set(u_comps)):
                for c in range(u_slice.start, u_slice.stop):
                    if c in orig_to_kept:
                        g3_list.append(orig_to_kept[c])
        g3_set = set(g3_list)
        g1_list = [k for k in range(p_kept) if k not in g2_set and k not in g3_set]

    perm = g1_list + t_kept + g3_list
    Xp = X_ref[:, perm]
    q_kept: list[np.ndarray] = []
    g2_start = len(g1_list)
    g2_end = g2_start + len(t_kept)
    L_rows: list[np.ndarray] = []
    for idx in range(len(perm)):
        v = Xp[:, idx].copy()
        orig = float(np.linalg.norm(v))
        for q in q_kept:
            v -= float(np.dot(q, v)) * q
        rem = float(np.linalg.norm(v))
        if orig > 1e-12 and rem > 1e-7 * orig:
            q_new = v / rem
            q_kept.append(q_new)
            if g2_start <= idx < g2_end:
                row_perm = q_new @ Xp
                row_orig = np.zeros(p_kept, dtype=np.float64)
                row_orig[perm] = row_perm
                L_rows.append(row_orig)
    if not L_rows:
        return np.zeros((0, p_kept), dtype=np.float64)
    return np.vstack(L_rows)


def _sas_type2_L_matrix(
    design: CompiledFixedDesign,
    full_fit: LmmFitResult,
    t_idx: int,
) -> np.ndarray:
    """Construct `lmerTest`/SAS Type II full-model Doolittle/QR contrast matrix `L`."""
    p_kept = len(full_fit.beta)
    orig_to_kept = {int(oc): k for k, oc in enumerate(full_fit.keep_cols)}
    t_comps = design.term_comps[t_idx]
    t_slice = design.term_col_slices[t_idx]
    t_kept = [orig_to_kept[c] for c in range(t_slice.start, t_slice.stop) if c in orig_to_kept]
    if not t_kept or p_kept == 0:
        return np.zeros((0, p_kept), dtype=np.float64)

    cont_set = set(design.cont_means.keys())
    after_list: list[int] = []
    for u_idx, (u_comps, u_slice) in enumerate(zip(design.term_comps, design.term_col_slices)):
        if u_idx != t_idx and _sas_contains(t_comps, u_comps, cont_set):
            for c in range(u_slice.start, u_slice.stop):
                if c in orig_to_kept:
                    after_list.append(orig_to_kept[c])
    t_set = set(t_kept)
    after_set = set(after_list)
    before_list = [k for k in range(p_kept) if k not in t_set and k not in after_set]

    perm = before_list + t_kept + after_list
    X_perm = full_fit.X_full[:, full_fit.keep_cols][:, perm]
    (R,) = linalg.qr(X_perm, mode="r", pivoting=False, check_finite=False)
    r_rows = R[len(before_list) : len(before_list) + len(t_kept), :]
    L_out = np.zeros((r_rows.shape[0], p_kept), dtype=np.float64)
    L_out[:, perm] = r_rows
    row_norms = np.linalg.norm(L_out, axis=1)
    valid = row_norms > 1e-10
    if not np.any(valid):
        return np.zeros((0, p_kept), dtype=np.float64)
    return L_out[valid, :]


def lmm_anova_from_fit(
    full_fit: LmmFitResult,
    design: CompiledFixedDesign,
    y: np.ndarray,
    blocks: Sequence[CompiledRandomBlock],
    *,
    anova_type: str,
    test_method: str,
    intercept_test: bool,
    prep: PreparedMixedData | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute deterministic Type II/III ANOVA rows from a pre-fitted LMM.

    Returns `(anova_rows, lrt_terms)`. For `test_method in ("satterthwaite", "kenwardRoger")`,
    `lrt_terms` is empty. For `likelihoodRatioTest` / `parametricBootstrap`, `lrt_terms`
    carries the fitted null/alt models so parametric bootstrap can run in its own step.
    """
    if len(design.term_labels) == 0:
        return [], []

    rows: list[dict[str, Any]] = []

    if test_method in ("satterthwaite", "kenwardRoger"):
        tests_f: list[tuple[int, str]] = []
        if intercept_test and design.include_intercept and anova_type == "3":
            tests_f.append((-1, "(Intercept)"))
        for t_idx, t_lbl in enumerate(design.term_labels):
            tests_f.append((t_idx, t_lbl))

        for t_idx, t_lbl in tests_f:
            jasp.check_cancelled()
            if anova_type == "3" or t_idx < 0:
                L = _sas_type3_L_matrix(prep, design, full_fit.keep_cols, t_idx)
            else:
                L = _sas_type2_L_matrix(design, full_fit, t_idx)

            if L.shape[0] == 0:
                rows.append(
                    {
                        "effect_raw": t_lbl,
                        "df_val": "0, NA",
                        "stat": float("nan"),
                        "pval": float("nan"),
                        "pval_boot": float("nan"),
                    }
                )
                continue

            if test_method == "satterthwaite":
                f_val, df1, df2, pval = satterthwaite_contrast(full_fit, L)
            else:
                f_val, df1, df2, pval = kenward_roger_contrast(full_fit, L)

            if not math.isfinite(df2) or df1 <= 0.0:
                df_str = "0, NA"
            elif test_method == "kenwardRoger" and abs(df2 - round(df2)) < 1e-4:
                df_str = f"{int(round(df1))}, {df2:.0f}"
            else:
                df_str = f"{int(round(df1))}, {df2:.2f}"
            rows.append(
                {
                    "effect_raw": t_lbl,
                    "df_val": df_str,
                    "stat": float(f_val),
                    "pval": float(pval),
                    "pval_boot": float("nan"),
                }
            )
        return rows, []

    # Likelihood Ratio Test (ML fits)
    tests_to_run: list[tuple[str, slice, list[str]]] = []
    if intercept_test and design.include_intercept and anova_type == "3":
        tests_to_run.append(("(Intercept)", slice(0, 1), []))
    for t_lbl, t_comps, t_slice in zip(design.term_labels, design.term_comps, design.term_col_slices):
        tests_to_run.append((t_lbl, t_slice, t_comps))

    alt_cache: dict[tuple[int, ...], LmmFitResult] = {}
    lrt_terms: list[dict[str, Any]] = []
    for t_lbl, t_slice, t_comps in tests_to_run:
        jasp.check_cancelled()
        if anova_type == "2" and t_comps:
            # Match afex::mixed(type = 2): drop all terms of strictly higher order than t_comps
            t_order = len(t_comps)
            higher_drop: set[int] = set()
            for u_comps, u_slice in zip(design.term_comps, design.term_col_slices):
                if len(u_comps) > t_order:
                    higher_drop.update(range(u_slice.start, u_slice.stop))
        else:
            higher_drop = set()

        cols_alt = [c for c in range(design.X.shape[1]) if c not in higher_drop]
        drop_t = set(range(t_slice.start, t_slice.stop))
        cols_null = [c for c in cols_alt if c not in drop_t]

        if not higher_drop:
            fit_alt = full_fit
        else:
            alt_key = tuple(cols_alt)
            if alt_key not in alt_cache:
                alt_cache[alt_key] = fit_lmm(
                    design.X[:, cols_alt],
                    y,
                    [design.col_names[c] for c in cols_alt],
                    blocks,
                    reml=False,
                    theta_start=full_fit.theta,
                )
            fit_alt = alt_cache[alt_key]

        fit_null = fit_lmm(
            design.X[:, cols_null],
            y,
            [design.col_names[c] for c in cols_null],
            blocks,
            reml=False,
            theta_start=fit_alt.theta,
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


def lmm_parametric_bootstrap_from_lrt(
    design: CompiledFixedDesign,
    blocks: Sequence[CompiledRandomBlock],
    lrt_terms: Sequence[Mapping[str, Any]],
    *,
    bootstrap_samples: int,
    seed: int | None,
) -> list[dict[str, Any]]:
    """Run parametric bootstrap LRT p-values from pre-fitted null/alt models."""
    rng = np.random.default_rng(seed)
    out_rows: list[dict[str, Any]] = []
    for item in lrt_terms:
        row = dict(item["row"])
        if int(item["df_chi"]) <= 0:
            out_rows.append(row)
            continue
        cols_alt = item["cols_alt"]
        cols_null = item["cols_null"]
        fit_alt: LmmFitResult = item["fit_alt"]
        fit_null: LmmFitResult = item["fit_null"]
        chisq = float(item["chisq"])

        # Fast parametric bootstrap reusing precomputed Z^T Z, Z^T X, X^T X!
        X_alt_k = design.X[:, cols_alt][:, fit_alt.keep_cols]
        X_null_k = design.X[:, cols_null][:, fit_null.keep_cols]
        t_null_list = _unpack_T_list(fit_null.theta, blocks)
        mean_fixed = X_null_k @ fit_null.beta if X_null_k.shape[1] > 0 else np.zeros(fit_null.n_obs)
        pre_alt = fit_alt.pre
        pre_null = fit_null.pre

        ge_count = 0
        n_obs = fit_null.n_obs
        for b_idx in range(bootstrap_samples):
            if (b_idx & 15) == 0:
                jasp.check_cancelled()
            u_sim = rng.normal(size=pre_null.q_tot)
            b_sim = (
                _apply_lambda_right(u_sim, t_null_list, blocks, transpose=False)
                if pre_null.q_tot > 0
                else np.empty(0)
            )
            y_sim = (
                mean_fixed
                + (pre_null.Z_csc @ b_sim if pre_null.q_tot > 0 else 0.0)
                + rng.normal(scale=fit_null.sigma, size=n_obs)
            )
            yty_s = float(np.dot(y_sim, y_sim))
            gzy_s = np.asarray(pre_null.Z_csc.T @ y_sim, dtype=np.float64) if pre_null.q_tot > 0 else np.empty(0)

            pre_a_b = _PrecomputedCross(
                n_obs=n_obs, p=pre_alt.p, q_tot=pre_alt.q_tot,
                Z_csc=pre_alt.Z_csc, G_zz=pre_alt.G_zz, G_zx=pre_alt.G_zx,
                g_zy=gzy_s, G_xx=pre_alt.G_xx, g_xy=X_alt_k.T @ y_sim, yty=yty_s,
            )
            pre_n_b = _PrecomputedCross(
                n_obs=n_obs, p=pre_null.p, q_tot=pre_null.q_tot,
                Z_csc=pre_null.Z_csc, G_zz=pre_null.G_zz, G_zx=pre_null.G_zx,
                g_zy=gzy_s, G_xx=pre_null.G_xx, g_xy=X_null_k.T @ y_sim, yty=yty_s,
            )
            _, ev_a, _, _ = _optimize_theta(
                pre_a_b, blocks, reml=False, theta_start=fit_alt.theta, polish=False
            )
            _, ev_n, _, _ = _optimize_theta(
                pre_n_b, blocks, reml=False, theta_start=fit_null.theta, polish=False
            )
            stat_b = max(0.0, ev_n.crit - ev_a.crit)
            if stat_b >= chisq - 1e-10:
                ge_count += 1
        row["pval_boot"] = float((1 + ge_count) / (1 + bootstrap_samples))
        out_rows.append(row)
    return out_rows


def lmm_anova_tests(
    design: CompiledFixedDesign,
    y: np.ndarray,
    blocks: Sequence[CompiledRandomBlock],
    *,
    anova_type: str,
    test_method: str,
    intercept_test: bool,
    bootstrap_samples: int,
    seed: int | None,
    prep: PreparedMixedData | None = None,
) -> tuple[LmmFitResult, list[dict[str, Any]]]:
    """Fit full LMM and run Type II/III ANOVA (`satterthwaite`, `kenwardRoger`, `likelihoodRatioTest`, `parametricBootstrap`)."""
    use_reml = test_method in ("satterthwaite", "kenwardRoger")
    s2d = prep.safe_to_display if prep is not None else None
    full_fit = fit_lmm(design.X, y, design.col_names, blocks, reml=use_reml, safe_to_display=s2d)
    rows, lrt_terms = lmm_anova_from_fit(
        full_fit,
        design,
        y,
        blocks,
        anova_type=anova_type,
        test_method=test_method,
        intercept_test=intercept_test,
        prep=prep,
    )
    if test_method == "parametricBootstrap" and lrt_terms:
        rows = lmm_parametric_bootstrap_from_lrt(
            design,
            blocks,
            lrt_terms,
            bootstrap_samples=bootstrap_samples,
            seed=seed,
        )
    return full_fit, rows
