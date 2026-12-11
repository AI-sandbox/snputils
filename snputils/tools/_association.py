import csv
import gzip
import logging
import math
import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Set, Tuple, Union

import numpy as np
from scipy import stats

from snputils.phenotype.covariates import parse_covar_col_nums, read_covar_file
from snputils.phenotype.genobj import CovariateObject

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

log = logging.getLogger(__name__)


def _format_float_col_for_tsv(arr: np.ndarray) -> List[object]:
    lst = arr.tolist()
    if np.isnan(arr).any():
        return ["" if x != x else x for x in lst]
    return lst


def _finalize_chrom_column(chrom_chunks: Sequence[np.ndarray]) -> np.ndarray:
    chrom_obj = np.concatenate(chrom_chunks)
    chrom_list = chrom_obj.tolist()
    if chrom_list and all(
        isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))
        for x in chrom_list
    ):
        return np.asarray(chrom_list, dtype=np.int64)
    return chrom_obj


@dataclass
class _RegressionResult:
    beta: float
    se: float
    z: float
    p: float
    test: str
    errcode: str


def _parse_covar_col_nums(col_nums: Optional[str], n_covariates: int) -> List[int]:
    return parse_covar_col_nums(col_nums, n_covariates)


def _read_covar(
    path: Union[str, Path],
    col_nums: Optional[str],
    variance_standardize: bool,
) -> Tuple[List[str], List[str], np.ndarray]:
    return read_covar_file(
        path,
        col_nums=col_nums,
        variance_standardize=variance_standardize,
    )


def _coerce_covar_source(
    covar_source: Optional[Union[str, Path, CovariateObject]],
    *,
    col_nums: Optional[str],
    variance_standardize: bool,
) -> Tuple[Optional[List[str]], Optional[List[str]], Optional[np.ndarray]]:
    if covar_source is None:
        return None, None, None

    if isinstance(covar_source, CovariateObject):
        selected_rel = _parse_covar_col_nums(col_nums, covar_source.n_covariates)
        covar_names = [covar_source.covariate_names[idx] for idx in selected_rel]
        covar_matrix = covar_source.values[:, selected_rel].astype(np.float64, copy=True)

        if variance_standardize:
            means = np.mean(covar_matrix, axis=0)
            stds = np.std(covar_matrix, axis=0, ddof=0)
            if np.any(stds <= 0.0):
                zero_var_names = [covar_names[i] for i in np.where(stds <= 0.0)[0]]
                raise ValueError(
                    "Cannot variance-standardize covariates with zero variance: "
                    f"{zero_var_names}"
                )
            covar_matrix = (covar_matrix - means[None, :]) / stds[None, :]

        return list(covar_source.samples), covar_names, covar_matrix

    return _read_covar(
        covar_source,
        col_nums=col_nums,
        variance_standardize=variance_standardize,
    )


def _read_sample_list(path: Union[str, Path]) -> Set[str]:
    selected: Set[str] = set()
    iid_col: Optional[int] = None
    saw_first_line = False
    with open(path, "r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("#"):
                header_tokens = [tok.lstrip("#").upper() for tok in line.split() if tok.lstrip("#")]
                if "IID" in header_tokens:
                    iid_col = header_tokens.index("IID")
                continue
            parts = line.split()
            if not saw_first_line:
                saw_first_line = True
                upper_tokens = [tok.upper() for tok in parts]
                if "IID" in upper_tokens and upper_tokens[0] in {"FID", "IID"}:
                    iid_col = upper_tokens.index("IID")
                    continue
            if iid_col is not None:
                if iid_col < len(parts):
                    selected.add(str(parts[iid_col]))
            elif len(parts) >= 2:
                selected.add(str(parts[1]))
            else:
                selected.add(str(parts[0]))
    return selected


def _normalize_chromosome(chromosome: object) -> Union[int, str]:
    text = str(chromosome).strip()
    text_lower = text.lower().replace("chr", "")
    return int(text_lower) if text_lower.isdigit() else text


def _compute_group_counts_batch(
    dosage_batch: np.ndarray,
    y_binary: np.ndarray,
    case_idx: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    n_samples = int(dosage_batch.shape[1])
    if case_idx is None:
        case_idx = np.flatnonzero(y_binary != 0)
    n_cases = float(case_idx.size)

    n1 = np.sum(dosage_batch == 1, axis=1, dtype=np.int64).astype(np.float64)
    n2 = np.sum(dosage_batch == 2, axis=1, dtype=np.int64).astype(np.float64)
    n0 = float(n_samples) - n1 - n2

    if case_idx.size == 0:
        c1 = np.zeros_like(n1)
        c2 = np.zeros_like(n2)
    elif case_idx.size == n_samples:
        c1 = n1.copy()
        c2 = n2.copy()
    else:
        d_cases = dosage_batch[:, case_idx]
        c1 = np.sum(d_cases == 1, axis=1, dtype=np.int64).astype(np.float64)
        c2 = np.sum(d_cases == 2, axis=1, dtype=np.int64).astype(np.float64)
    c0 = n_cases - c1 - c2

    n_counts = np.stack([n0, n1, n2], axis=1)
    c_counts = np.stack([c0, c1, c2], axis=1)
    return n_counts, c_counts


def _fit_linear_dosage_batch(
    dosage_batch: np.ndarray,
    y_centered: np.ndarray,
    syy: float,
    *,
    called_samples: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    W, n_samples = dosage_batch.shape

    beta_out = np.full(W, np.nan, dtype=np.float64)
    se_out = np.full(W, np.nan, dtype=np.float64)
    t_out = np.full(W, np.nan, dtype=np.float64)
    p_out = np.full(W, np.nan, dtype=np.float64)
    errcode_out = np.full(W, ".", dtype=object)

    if n_samples <= 2:
        errcode_out[:] = "NO_OBS"
        return beta_out, se_out, t_out, p_out, errcode_out

    g_f64 = dosage_batch.astype(np.float64, copy=called_samples is not None)
    if called_samples is None:
        n_obs = np.full(W, n_samples, dtype=np.int64)
    else:
        n_obs = np.count_nonzero(called_samples, axis=1)
        g_f64[~called_samples] = 0.0
    no_obs = n_obs <= 2
    errcode_out[no_obs] = "NO_OBS"

    sum_g = np.sum(g_f64, axis=1)
    sum_g2 = np.einsum("ij,ij->i", g_f64, g_f64)
    sxx = sum_g2 - (sum_g * sum_g) / np.maximum(n_obs, 1)
    no_var = ~no_obs & (sxx <= 1e-12)
    for r_i in np.flatnonzero(no_var):
        row = g_f64[r_i] if called_samples is None else g_f64[r_i, called_samples[r_i]]
        no_var[r_i] = np.all(row == row[0])
    errcode_out[no_var] = "NO_VARIATION"

    fit_idx = np.flatnonzero(~(no_obs | no_var))
    if fit_idx.size == 0:
        return beta_out, se_out, t_out, p_out, errcode_out
    if syy == 0.0:
        errcode_out[fit_idx] = "DEGENERATE"
        return beta_out, se_out, t_out, p_out, errcode_out

    sxx_f = sxx[fit_idx]
    sxy_f = (g_f64 @ y_centered)[fit_idx]
    syy_f = syy
    y_sum_squares = syy
    if called_samples is not None:
        y_sums = called_samples @ np.column_stack((y_centered, y_centered * y_centered))
        fully_called = n_obs[fit_idx] == n_samples
        mean_y = y_sums[fit_idx, 0] / n_obs[fit_idx]
        mean_y[fully_called] = 0.0
        sxy_f -= sum_g[fit_idx] * mean_y
        y_sum_squares = y_sums[fit_idx, 1]
        syy_f = y_sum_squares - y_sums[fit_idx, 0] * mean_y
        syy_f[fully_called] = syy

    small_sxx = sxx_f <= 1e-12
    beta1 = np.divide(sxy_f, sxx_f, out=np.zeros_like(sxy_f), where=~small_sxx)
    explained = beta1 * sxy_f
    ssr = syy_f - explained
    # Subtracting two nearly equal moments can obscure the actual residual.
    roundoff = 32.0 * np.finfo(np.float64).eps
    cancellation_limit = roundoff * n_obs[fit_idx] * np.maximum(y_sum_squares, np.abs(explained))
    for j in np.flatnonzero(small_sxx | (ssr <= cancellation_limit)):
        row = fit_idx[j]
        x = g_f64[row]
        y = y_centered
        if called_samples is not None:
            x = x[called_samples[row]]
            y = y[called_samples[row]]
        x = x - x[0]
        x -= x.mean()
        y = y - y[0]
        y -= y.mean()
        sxx_f[j] = x @ x
        if sxx_f[j] <= 0.0:
            ssr[j] = np.nan
            continue
        beta1[j] = (x @ y) / sxx_f[j]
        residual = y - beta1[j] * x
        ssr[j] = residual @ residual
        if ssr[j] <= roundoff**2 * (y @ y):
            ssr[j] = 0.0

    df = n_obs[fit_idx] - 2
    mse = np.maximum(ssr, 0.0) / df
    se = np.sqrt(mse / sxx_f)

    valid = np.isfinite(se) & (se > 0.0)
    valid_idx = fit_idx[valid]
    if valid_idx.size > 0:
        beta_out[valid_idx] = beta1[valid]
        se_out[valid_idx] = se[valid]
        t_stat = beta1[valid] / se[valid]
        t_out[valid_idx] = t_stat
        p_vals = 2.0 * stats.t.sf(np.abs(t_stat), df=df[valid])
        p_vals[~np.isfinite(p_vals)] = np.nan
        p_out[valid_idx] = p_vals

    invalid_fit = fit_idx[~valid]
    errcode_out[invalid_fit] = "DEGENERATE"
    return beta_out, se_out, t_out, p_out, errcode_out


def _prepare_fwl(y: np.ndarray, covar_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if covar_matrix.ndim != 2:
        raise ValueError("Covariate matrix must be 2-dimensional.")
    n_samples = covar_matrix.shape[0]
    if y.shape[0] != n_samples:
        raise ValueError("Phenotype and covariate sample counts do not match.")

    # Center first so a redundant intercept or a constant cohort covariate
    # contributes no direction. Scale columns before testing numerical rank.
    centered = covar_matrix.astype(np.float64) - covar_matrix[0]
    centered -= centered.mean(axis=0)
    scales = np.linalg.norm(centered, axis=0)
    variable = scales > 0
    u, singular, _ = np.linalg.svd(centered[:, variable] / scales[variable], full_matrices=False)
    tolerance = singular.max(initial=0) * max(centered.shape) * np.finfo(float).eps
    u_keep = u[:, singular > tolerance]
    if u_keep.shape[1] > 0:
        u_keep = u_keep - np.mean(u_keep, axis=0, keepdims=True)
        u_keep, _ = np.linalg.qr(u_keep, mode="reduced")
        u_keep = u_keep - np.mean(u_keep, axis=0, keepdims=True)
        u_keep, _ = np.linalg.qr(u_keep, mode="reduced")
    intercept = np.full((n_samples, 1), 1 / np.sqrt(n_samples))
    q = np.column_stack((intercept, u_keep))
    y_centered = y.astype(np.float64) - y[0]
    y_centered -= y_centered.mean()
    y_resid = y_centered - q @ (q.T @ y_centered)
    y_resid = y_resid - q @ (q.T @ y_resid)
    return y_resid, q


def _fit_linear_batch_with_covariates(
    dosage_batch: np.ndarray,
    y_resid: np.ndarray,
    q: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    W, n_samples = dosage_batch.shape

    beta_out = np.full(W, np.nan, dtype=np.float64)
    se_out = np.full(W, np.nan, dtype=np.float64)
    t_out = np.full(W, np.nan, dtype=np.float64)
    p_out = np.full(W, np.nan, dtype=np.float64)
    errcode_out = np.full(W, ".", dtype=object)

    df = float(n_samples - q.shape[1] - 1)
    if df <= 0.0:
        errcode_out[:] = "NO_OBS"
        return beta_out, se_out, t_out, p_out, errcode_out

    dosage_f64 = dosage_batch.astype(np.float64, copy=False)
    projected = dosage_f64 @ q
    dosage_sq_sum = np.einsum("ij,ij->i", dosage_f64, dosage_f64)
    sxx = dosage_sq_sum - np.einsum("ij,ij->i", projected, projected)
    sxy = dosage_f64 @ y_resid
    yss = float(np.sum(y_resid * y_resid))

    # Recompute explicit two-pass residuals where subtraction loses precision.
    refine_idx = np.flatnonzero(sxx <= 1e-8 * np.maximum(dosage_sq_sum, 1.0))
    explicit_sse = {}
    for i in refine_idx:
        residual = dosage_f64[i] - q @ projected[i]
        residual = residual - q @ (q.T @ residual)
        sxx_i = float(residual @ residual)
        sxx[i] = sxx_i
        sxy[i] = float(residual @ y_resid)
        if sxx_i > 0.0:
            b_i = sxy[i] / sxx_i
            err_vec = y_resid - b_i * residual
            explicit_sse[int(i)] = float(err_vec @ err_vec)

    no_var = sxx <= 1e-12 * np.maximum(dosage_sq_sum, 1.0)
    errcode_out[no_var] = "NO_VARIATION"

    can_fit = ~no_var
    fit_idx = np.where(can_fit)[0]
    if fit_idx.size == 0:
        return beta_out, se_out, t_out, p_out, errcode_out

    sxx_fit = sxx[fit_idx]
    sxy_fit = sxy[fit_idx]
    beta_fit = sxy_fit / sxx_fit

    sse_fit = yss - beta_fit * sxy_fit
    if explicit_sse:
        for pos_j, row_i in enumerate(fit_idx.tolist()):
            if row_i in explicit_sse:
                sse_fit[pos_j] = explicit_sse[row_i]
    sse_fit = np.maximum(sse_fit, 0.0)
    mse_fit = sse_fit / df
    se_fit = np.sqrt(mse_fit / sxx_fit)

    valid = np.isfinite(se_fit) & (se_fit > 0.0)
    valid_idx = fit_idx[valid]
    if valid_idx.size > 0:
        beta_out[valid_idx] = beta_fit[valid]
        se_out[valid_idx] = se_fit[valid]
        t_stat = beta_fit[valid] / se_fit[valid]
        t_out[valid_idx] = t_stat
        p_vals = 2.0 * stats.t.sf(np.abs(t_stat), df=df)
        p_vals[~np.isfinite(p_vals)] = np.nan
        p_out[valid_idx] = p_vals

    invalid_idx = fit_idx[~valid]
    errcode_out[invalid_idx] = "DEGENERATE"
    return beta_out, se_out, t_out, p_out, errcode_out


_X_DOSAGE = np.array([0.0, 1.0, 2.0], dtype=np.float64)
_X_DOSAGE_SQ = np.array([0.0, 1.0, 4.0], dtype=np.float64)


def _standard_logistic_batch_vectorized(
    n: np.ndarray,
    c: np.ndarray,
    max_iter: int = 50,
    tol: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = _X_DOSAGE
    x_sq = _X_DOSAGE_SQ
    W = n.shape[0]

    n_total = np.sum(n, axis=1)
    case_rate = np.clip(
        np.sum(c, axis=1) / np.maximum(n_total, 1.0), 1e-12, 1.0 - 1e-12
    )

    b0 = np.log(case_rate / (1.0 - case_rate))
    b1 = np.zeros(W, dtype=np.float64)
    converged = np.zeros(W, dtype=bool)

    for _ in range(max_iter):
        eta = b0[:, None] + np.outer(b1, x)
        mu = 1.0 / (1.0 + np.exp(-np.clip(eta, -35.0, 35.0)))

        r = c - n * mu
        score0 = np.sum(r, axis=1)
        score1 = r @ x

        w_d = n * mu * (1.0 - mu)
        i00 = np.sum(w_d, axis=1)
        i01 = w_d @ x
        i11 = w_d @ x_sq
        det = i00 * i11 - i01 * i01

        good = det > 1e-12
        safe_det = np.where(good, det, 1.0)
        inv_det = np.where(good, 1.0 / safe_det, 0.0)

        d0 = (i11 * score0 - i01 * score1) * inv_det
        d1 = (i00 * score1 - i01 * score0) * inv_det

        update = ~converged & good
        b0 += np.where(update, d0, 0.0)
        b1 += np.where(update, d1, 0.0)

        just_conv = update & (np.maximum(np.abs(d0), np.abs(d1)) < tol)
        converged |= just_conv

        if np.all(converged | ~good):
            break

    eta = b0[:, None] + np.outer(b1, x)
    mu = 1.0 / (1.0 + np.exp(-np.clip(eta, -35.0, 35.0)))
    w_d = n * mu * (1.0 - mu)
    i00 = np.sum(w_d, axis=1)
    i01 = w_d @ x
    i11 = w_d @ x_sq
    det = i00 * i11 - i01 * i01

    safe_det = np.where(det > 1e-12, det, 1.0)
    se2 = np.where(det > 1e-12, i00 / safe_det, np.nan)
    valid = converged & np.isfinite(se2) & (se2 > 0.0)

    se = np.full(W, np.nan, dtype=np.float64)
    z = np.full(W, np.nan, dtype=np.float64)
    p = np.full(W, np.nan, dtype=np.float64)

    valid_idx = np.where(valid)[0]
    if valid_idx.size > 0:
        se[valid_idx] = np.sqrt(se2[valid_idx])
        z[valid_idx] = b1[valid_idx] / se[valid_idx]
        p_vals = 2.0 * stats.norm.sf(np.abs(z[valid_idx]))
        p_vals[~np.isfinite(p_vals)] = np.nan
        p[valid_idx] = p_vals

    converged &= valid
    return b1, se, z, p, converged


def _fit_logistic_batch(
    n_batch: np.ndarray,
    c_batch: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    W = n_batch.shape[0]
    x = _X_DOSAGE

    beta_out = np.full(W, np.nan, dtype=np.float64)
    se_out = np.full(W, np.nan, dtype=np.float64)
    z_out = np.full(W, np.nan, dtype=np.float64)
    p_out = np.full(W, np.nan, dtype=np.float64)
    test_out = np.full(W, "ADD", dtype=object)
    errcode_out = np.full(W, ".", dtype=object)

    obs_ct = np.sum(n_batch, axis=1)
    n_cases = np.sum(c_batch, axis=1)
    n_controls = obs_ct - n_cases

    no_obs = obs_ct <= 0
    errcode_out[no_obs] = "NO_OBS"

    no_case_ctrl = ~no_obs & ((n_cases <= 0) | (n_controls <= 0))
    errcode_out[no_case_ctrl] = "NO_CASE_CTRL"

    g_mean = np.sum(n_batch * x[None, :], axis=1) / np.maximum(obs_ct, 1.0)
    g_var = np.sum(n_batch * (x[None, :] - g_mean[:, None]) ** 2, axis=1)
    no_variation = ~no_obs & ~no_case_ctrl & (g_var <= 0.0)
    errcode_out[no_variation] = "NO_VARIATION"

    can_fit = ~(no_obs | no_case_ctrl | no_variation)
    fit_idx = np.where(can_fit)[0]

    if fit_idx.size == 0:
        return beta_out, se_out, z_out, p_out, test_out, errcode_out

    n_fit = n_batch[fit_idx]
    c_fit = c_batch[fit_idx]

    b1, se, z, p, converged = _standard_logistic_batch_vectorized(n_fit, c_fit)

    conv_global = fit_idx[converged]
    beta_out[conv_global] = b1[converged]
    se_out[conv_global] = se[converged]
    z_out[conv_global] = z[converged]
    p_out[conv_global] = p[converged]

    nonconv_idx = fit_idx[~converged]
    for idx in nonconv_idx:
        firth = _fit_firth_logistic_grouped(n_batch[idx], c_batch[idx])
        if firth is not None:
            beta_out[idx] = firth.beta
            se_out[idx] = firth.se
            z_out[idx] = firth.z
            p_out[idx] = firth.p
            test_out[idx] = "FIRTH"
            errcode_out[idx] = "."
        else:
            test_out[idx] = "FIRTH"
            errcode_out[idx] = "NONCONVERGENCE"

    return beta_out, se_out, z_out, p_out, test_out, errcode_out


def _penalized_loglik_with_covariates(x: np.ndarray, y: np.ndarray, beta: np.ndarray) -> float:
    eta = x @ beta
    mu = np.clip(_expit(eta), 1e-12, 1.0 - 1e-12)
    ll = float(np.sum(y * np.log(mu) + (1.0 - y) * np.log(1.0 - mu)))

    w = mu * (1.0 - mu)
    info = x.T @ (x * w[:, None])
    sign, logdet = np.linalg.slogdet(info)
    if sign <= 0.0 or not np.isfinite(logdet):
        return float("-inf")
    return ll + 0.5 * float(logdet)


def _fit_firth_logistic_with_covariates(
    dosage: np.ndarray,
    y: np.ndarray,
    covar: np.ndarray,
    max_iter: int = 100,
    tol: float = 1e-8,
    *,
    covar_orthonormal: bool = False,
) -> Optional[_RegressionResult]:
    n_samples = int(y.size)
    if n_samples <= 0:
        return None
    n_cases = int(np.sum(y))
    if n_cases <= 0 or n_cases >= n_samples:
        return None
    if np.all(dosage == dosage[0]):
        return None

    g = dosage.astype(np.float64, copy=False)
    c = covar.astype(np.float64, copy=False)
    if not np.all(np.isfinite(g)) or not np.all(np.isfinite(c)):
        return None
    if not covar_orthonormal and c.ndim == 2 and c.shape[1] > 0:
        c_c = c - np.mean(c, axis=0, keepdims=True)
        c_c -= np.mean(c_c, axis=0, keepdims=True)
        norms = np.linalg.norm(c_c, axis=0)
        var_cols = norms > 0.0
        if np.any(var_cols):
            c_scaled = c_c[:, var_cols] / norms[var_cols][None, :]
            u_c, s_c, _ = np.linalg.svd(c_scaled, full_matrices=False)
            tol_c = s_c.max(initial=0.0) * max(c_c.shape) * np.finfo(np.float64).eps
            u_keep = u_c[:, s_c > tol_c]
            if u_keep.shape[1] > 0:
                u_keep = u_keep - np.mean(u_keep, axis=0, keepdims=True)
                q_c, _ = np.linalg.qr(u_keep, mode="reduced")
                q_c = q_c - np.mean(q_c, axis=0, keepdims=True)
                q_c, _ = np.linalg.qr(q_c, mode="reduced")
                c = q_c * math.sqrt(float(n_samples))
            else:
                c = np.empty((n_samples, 0), dtype=np.float64)
        else:
            c = np.empty((n_samples, 0), dtype=np.float64)
    x = np.concatenate(
        [
            np.ones((n_samples, 1), dtype=np.float64),
            g[:, None],
            c,
        ],
        axis=1,
    )
    p = x.shape[1]
    if n_samples <= p:
        return None
    if int(np.linalg.matrix_rank(x)) < p:
        return None

    case_rate = float(np.mean(y))
    beta = np.zeros(p, dtype=np.float64)
    beta[0] = _logit(case_rate)

    converged = False
    for _ in range(max_iter):
        eta = x @ beta
        mu = _expit(eta)
        w = mu * (1.0 - mu)
        info = x.T @ (x * w[:, None])
        try:
            info_inv = np.linalg.inv(info)
        except np.linalg.LinAlgError:
            return None

        quad = np.sum((x @ info_inv) * x, axis=1)
        h = w * quad
        adjusted = y - mu + h * (0.5 - mu)
        score = x.T @ adjusted
        delta = info_inv @ score

        current_ll = _penalized_loglik_with_covariates(x, y, beta)
        step = 1.0
        accepted = False
        while step > 1e-8:
            candidate = beta + step * delta
            candidate_ll = _penalized_loglik_with_covariates(x, y, candidate)
            if candidate_ll >= current_ll:
                beta = candidate
                accepted = True
                break
            step *= 0.5

        if not accepted:
            return None
        if float(np.max(np.abs(step * delta))) < tol:
            converged = True
            break

    if not converged or not np.all(np.isfinite(beta)):
        return None

    eta = x @ beta
    mu = _expit(eta)
    w = mu * (1.0 - mu)
    info = x.T @ (x * w[:, None])
    eigvals = np.linalg.eigvalsh(info)
    if (
        not np.all(np.isfinite(eigvals))
        or float(eigvals[0]) <= _LOGISTIC_MIN_INFO_EIG
        or float(eigvals[0]) < _LOGISTIC_MIN_INFO_RCOND * float(eigvals[-1])
    ):
        return None
    try:
        info_inv = np.linalg.inv(info)
    except np.linalg.LinAlgError:
        return None
    se2 = float(info_inv[1, 1])
    if (not np.isfinite(se2)) or se2 <= 0.0:
        return None

    se = float(math.sqrt(se2))
    z = float(beta[1] / se)
    p_val = float(2.0 * stats.norm.sf(abs(z)))
    if not np.isfinite(p_val):
        p_val = float("nan")
    return _RegressionResult(
        beta=float(beta[1]),
        se=se,
        z=z,
        p=p_val,
        test="FIRTH",
        errcode=".",
    )


@dataclass
class _LogisticCovarPrecomputed:
    c1: np.ndarray
    c1_t: np.ndarray
    c1_quad: Optional[np.ndarray]
    tri_u: np.ndarray
    tri_v: np.ndarray
    cov1_indices: np.ndarray
    covar_full_rank: bool
    null_ok: bool
    b_null: np.ndarray
    w0: Optional[np.ndarray]
    r0: Optional[np.ndarray]
    icc_inv: Optional[np.ndarray]
    v0: Optional[np.ndarray]


_LOGISTIC_MAX_ABS_BETA = 15.0
_LOGISTIC_MAX_ABS_PARAM = 35.0
_LOGISTIC_MIN_INFO_RCOND = 1e-7
_LOGISTIC_MIN_INFO_EIG = 1e-8
_LOGISTIC_MAX_SE = 10.0
_LOGISTIC_COVAR_PAIR_CACHE_BYTES = 16 * 1024 * 1024


def _expit_into(eta: np.ndarray, out: np.ndarray) -> np.ndarray:
    np.clip(eta, -35.0, 35.0, out=out)
    np.negative(out, out=out)
    np.exp(out, out=out)
    out += 1.0
    np.divide(1.0, out, out=out)
    return out


def _prepare_logistic_covar_state(
    y_binary: np.ndarray,
    covar_matrix: np.ndarray,
    *,
    memory_mib: Optional[int] = None,
) -> Optional[_LogisticCovarPrecomputed]:
    n_samples = int(covar_matrix.shape[0])
    n_covar = int(covar_matrix.shape[1])
    if n_samples <= 2 + n_covar:
        # The batch fitter reports NO_OBS without using a covariate state.
        return None

    y = y_binary.astype(np.float64, copy=False)
    covar = covar_matrix.astype(np.float64, copy=False)

    if not np.all(np.isfinite(covar)):
        k1 = 1 + n_covar
        tri_u, tri_v = np.triu_indices(k1)
        cov1_indices = np.array([0] + list(range(2, 2 + n_covar)), dtype=np.int64)
        b_null = np.zeros(k1, dtype=np.float64)
        c1_empty = np.ones((n_samples, k1), dtype=np.float64)
        return _LogisticCovarPrecomputed(
            c1=c1_empty,
            c1_t=np.ascontiguousarray(c1_empty.T),
            c1_quad=None,
            tri_u=tri_u,
            tri_v=tri_v,
            cov1_indices=cov1_indices,
            covar_full_rank=False,
            null_ok=False,
            b_null=b_null,
            w0=None,
            r0=None,
            icc_inv=None,
            v0=None,
        )

    # Orthonormalize centered covariates on their effective column space so [1, Z]
    # has orthogonal columns of norm sqrt(n_samples) without altering span([1, covar]).
    covar_full_rank = True
    if n_covar > 0:
        cov_c = covar - np.mean(covar, axis=0, keepdims=True)
        cov_c -= np.mean(cov_c, axis=0, keepdims=True)
        col_norms = np.linalg.norm(cov_c, axis=0)
        variable = col_norms > 0.0
        if np.any(variable):
            cov_scaled = cov_c[:, variable] / col_norms[variable][None, :]
            u_cov, s_cov, _ = np.linalg.svd(cov_scaled, full_matrices=False)
            tol_cov = s_cov.max(initial=0.0) * max(cov_c.shape) * np.finfo(np.float64).eps
            u_keep = u_cov[:, s_cov > tol_cov]
            if u_keep.shape[1] > 0:
                u_keep = u_keep - np.mean(u_keep, axis=0, keepdims=True)
                q_cov, _ = np.linalg.qr(u_keep, mode="reduced")
                q_cov = q_cov - np.mean(q_cov, axis=0, keepdims=True)
                q_cov, _ = np.linalg.qr(q_cov, mode="reduced")
                z_cov = q_cov * math.sqrt(float(n_samples))
                c1 = np.ascontiguousarray(
                    np.column_stack([np.ones(n_samples, dtype=np.float64), z_cov])
                )
            else:
                c1 = np.ones((n_samples, 1), dtype=np.float64)
        else:
            c1 = np.ones((n_samples, 1), dtype=np.float64)
    else:
        c1 = np.ones((n_samples, 1), dtype=np.float64)

    k1 = int(c1.shape[1])
    if n_samples <= 1 + k1:
        return None
    tri_u, tri_v = np.triu_indices(k1)
    cov1_indices = np.array([0] + list(range(2, 1 + k1)), dtype=np.int64)
    b_null = np.zeros(k1, dtype=np.float64)

    c1_t = np.ascontiguousarray(c1.T)

    n_cases = int(np.sum(y_binary))
    if (not covar_full_rank) or n_cases <= 0 or n_cases >= n_samples:
        return _LogisticCovarPrecomputed(
            c1=c1,
            c1_t=c1_t,
            c1_quad=None,
            tri_u=tri_u,
            tri_v=tri_v,
            cov1_indices=cov1_indices,
            covar_full_rank=covar_full_rank,
            null_ok=False,
            b_null=b_null,
            w0=None,
            r0=None,
            icc_inv=None,
            v0=None,
        )

    c1_quad = None
    cache_bytes = _LOGISTIC_COVAR_PAIR_CACHE_BYTES
    if memory_mib is not None:
        cache_bytes = min(cache_bytes, int(memory_mib) * 1024 * 1024 // 4)
    if n_samples * tri_u.size * c1.itemsize <= cache_bytes:
        c1_quad = np.empty((n_samples, tri_u.size), dtype=np.float64)
        for i, (u, v) in enumerate(zip(tri_u, tri_v)):
            np.multiply(c1[:, u], c1[:, v], out=c1_quad[:, i])

    b_null[0] = _logit(float(np.mean(y)))
    null_conv = False
    for _ in range(50):
        eta0 = c1 @ b_null
        mu0 = _expit(eta0)
        w0 = mu0 * (1.0 - mu0)
        r0 = y - mu0
        score0 = c1_t @ r0
        info0 = c1_t @ (c1 * w0[:, None])
        try:
            d0 = np.linalg.solve(info0, score0)
        except np.linalg.LinAlgError:
            null_conv = False
            break
        if not np.all(np.isfinite(d0)):
            null_conv = False
            break
        max_abs = float(np.max(np.abs(d0)))
        if max_abs > 5.0:
            d0 = d0 * (5.0 / max_abs)
            max_abs = 5.0
        b_null = b_null + d0
        if max_abs < 1e-11:
            null_conv = True
            break

    if (not null_conv) or float(np.max(np.abs(b_null))) > _LOGISTIC_MAX_ABS_PARAM:
        return _LogisticCovarPrecomputed(
            c1=c1,
            c1_t=c1_t,
            c1_quad=c1_quad,
            tri_u=tri_u,
            tri_v=tri_v,
            cov1_indices=cov1_indices,
            covar_full_rank=covar_full_rank,
            null_ok=False,
            b_null=b_null,
            w0=None,
            r0=None,
            icc_inv=None,
            v0=None,
        )

    eta0 = c1 @ b_null
    mu0 = _expit(eta0)
    w0 = mu0 * (1.0 - mu0)
    r0 = y - mu0
    s_c = c1_t @ r0
    info_cc = c1_t @ (c1 * w0[:, None])
    eig_cc = np.linalg.eigvalsh(info_cc)
    if (
        not np.all(np.isfinite(eig_cc))
        or float(eig_cc[0]) <= _LOGISTIC_MIN_INFO_EIG
        or float(eig_cc[0]) < _LOGISTIC_MIN_INFO_RCOND * float(eig_cc[-1])
    ):
        return _LogisticCovarPrecomputed(
            c1=c1,
            c1_t=c1_t,
            c1_quad=c1_quad,
            tri_u=tri_u,
            tri_v=tri_v,
            cov1_indices=cov1_indices,
            covar_full_rank=covar_full_rank,
            null_ok=False,
            b_null=b_null,
            w0=None,
            r0=None,
            icc_inv=None,
            v0=None,
        )
    try:
        icc_inv = np.linalg.inv(info_cc)
    except np.linalg.LinAlgError:
        return _LogisticCovarPrecomputed(
            c1=c1,
            c1_t=c1_t,
            c1_quad=c1_quad,
            tri_u=tri_u,
            tri_v=tri_v,
            cov1_indices=cov1_indices,
            covar_full_rank=covar_full_rank,
            null_ok=False,
            b_null=b_null,
            w0=None,
            r0=None,
            icc_inv=None,
            v0=None,
        )
    if not np.all(np.isfinite(icc_inv)):
        return _LogisticCovarPrecomputed(
            c1=c1,
            c1_t=c1_t,
            c1_quad=c1_quad,
            tri_u=tri_u,
            tri_v=tri_v,
            cov1_indices=cov1_indices,
            covar_full_rank=covar_full_rank,
            null_ok=False,
            b_null=b_null,
            w0=None,
            r0=None,
            icc_inv=None,
            v0=None,
        )
    v0 = icc_inv @ s_c
    return _LogisticCovarPrecomputed(
        c1=c1,
        c1_t=c1_t,
        c1_quad=c1_quad,
        tri_u=tri_u,
        tri_v=tri_v,
        cov1_indices=cov1_indices,
        covar_full_rank=covar_full_rank,
        null_ok=True,
        b_null=b_null,
        w0=w0,
        r0=r0,
        icc_inv=icc_inv,
        v0=v0,
    )


def _assemble_logistic_info(
    w: np.ndarray,
    wg: np.ndarray,
    g_rows: np.ndarray,
    state: _LogisticCovarPrecomputed,
    p: int,
    i_gg_pre: Optional[np.ndarray] = None,
) -> np.ndarray:
    m_rows = w.shape[0]
    info = np.empty((m_rows, p, p), dtype=np.float64)
    idx_u = state.cov1_indices[state.tri_u]
    idx_v = state.cov1_indices[state.tri_v]
    if state.c1_quad is None:
        # Reuse one weighted design for each variant when the pair cache is too large.
        weighted_covar = np.empty_like(state.c1)
        for row, weights in zip(info, w):
            np.multiply(state.c1, weights[:, None], out=weighted_covar)
            covar_info = state.c1_t @ weighted_covar
            quad_vals = covar_info[state.tri_u, state.tri_v]
            row[idx_u, idx_v] = quad_vals
            row[idx_v, idx_u] = quad_vals
    else:
        quad_vals = w @ state.c1_quad
        info[:, idx_u, idx_v] = quad_vals
        info[:, idx_v, idx_u] = quad_vals

    i_gc = wg @ state.c1
    info[:, 1, state.cov1_indices] = i_gc
    info[:, state.cov1_indices, 1] = i_gc
    info[:, 1, 1] = i_gg_pre if i_gg_pre is not None else np.einsum("ij,ij->i", wg, g_rows)
    return info


def _fit_logistic_batch_with_covariates(
    dosage_batch: np.ndarray,
    y_binary: np.ndarray,
    covar_matrix: np.ndarray,
    max_iter: int = 50,
    tol: float = 1e-8,
    precomputed: Optional[_LogisticCovarPrecomputed] = None,
    *,
    memory_mib: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    W, n_samples = dosage_batch.shape
    n_covar_raw = int(covar_matrix.shape[1])

    beta_out = np.full(W, np.nan, dtype=np.float64)
    se_out = np.full(W, np.nan, dtype=np.float64)
    z_out = np.full(W, np.nan, dtype=np.float64)
    p_out = np.full(W, np.nan, dtype=np.float64)
    test_out = np.full(W, "ADD", dtype=object)
    errcode_out = np.full(W, ".", dtype=object)

    if n_samples <= 2 + n_covar_raw and precomputed is None:
        covar_tmp = covar_matrix.astype(np.float64, copy=False)
        precomputed = _prepare_logistic_covar_state(
            y_binary, covar_tmp, memory_mib=memory_mib,
        )
    covar = covar_matrix.astype(np.float64, copy=False)
    state = precomputed if precomputed is not None else _prepare_logistic_covar_state(
        y_binary, covar, memory_mib=memory_mib,
    )
    if state is None:
        errcode_out[:] = "NO_OBS"
        return beta_out, se_out, z_out, p_out, test_out, errcode_out

    n_covar = int(state.c1.shape[1] - 1)
    p = 2 + n_covar
    if n_samples <= p:
        errcode_out[:] = "NO_OBS"
        return beta_out, se_out, z_out, p_out, test_out, errcode_out

    y = np.ascontiguousarray(y_binary, dtype=np.float64)
    n_cases = int(np.sum(y_binary))
    if n_cases <= 0 or n_cases >= n_samples:
        errcode_out[:] = "NO_CASE_CTRL"
        return beta_out, se_out, z_out, p_out, test_out, errcode_out

    g = np.ascontiguousarray(dosage_batch, dtype=np.float64)
    g_sq = np.einsum("ij,ij->i", g, g)
    if state.covar_full_rank:
        g_proj = g @ state.c1
        g_var = g_sq - np.einsum("ij,ij->i", g_proj, g_proj) / float(n_samples)
        for r_i in np.flatnonzero(g_var <= 1e-8 * np.maximum(g_sq, 1.0)).tolist():
            r_vec = g[r_i] - state.c1 @ (g_proj[r_i] / float(n_samples))
            r_vec = r_vec - state.c1 @ ((state.c1_t @ r_vec) / float(n_samples))
            g_var[r_i] = float(r_vec @ r_vec)
        no_var = g_var <= 1e-12 * np.maximum(g_sq, 1.0)
    else:
        g_mean = np.mean(g, axis=1)
        g_var = g_sq - n_samples * (g_mean * g_mean)
        no_var = g_var <= 1e-12
        if np.any(no_var):
            for r_i in np.flatnonzero(no_var).tolist():
                if not np.all(g[r_i] == g[r_i, 0]):
                    no_var[r_i] = False
    errcode_out[no_var] = "NO_VARIATION"
    fit_idx = np.where(~no_var)[0]
    if fit_idx.size == 0:
        return beta_out, se_out, z_out, p_out, test_out, errcode_out

    firth_covar = state.c1[:, 1:] if state.covar_full_rank else covar
    if not state.covar_full_rank:
        for idx in fit_idx.tolist():
            firth = _fit_firth_logistic_with_covariates(
            g[idx],
            y_binary,
            firth_covar,
            covar_orthonormal=state.covar_full_rank,
        )
            if firth is not None:
                beta_out[idx] = firth.beta
                se_out[idx] = firth.se
                z_out[idx] = firth.z
                p_out[idx] = firth.p
                test_out[idx] = "FIRTH"
                errcode_out[idx] = "."
            else:
                test_out[idx] = "FIRTH"
                errcode_out[idx] = "NONCONVERGENCE"
        return beta_out, se_out, z_out, p_out, test_out, errcode_out

    step_tol = min(float(tol), 1e-10)
    beta = np.zeros((W, p), dtype=np.float64)
    converged = np.zeros(W, dtype=bool)
    aborted = np.zeros(W, dtype=bool)

    max_fit = fit_idx.size
    mu_buf = np.empty((max_fit, n_samples), dtype=np.float64)
    w_buf = np.empty((max_fit, n_samples), dtype=np.float64)
    r_buf = np.empty((max_fit, n_samples), dtype=np.float64)
    wg_buf = np.empty((max_fit, n_samples), dtype=np.float64)
    sg_buf = np.empty(max_fit, dtype=np.float64)
    igg_buf = np.empty(max_fit, dtype=np.float64)
    score_buf = np.empty((max_fit, p), dtype=np.float64)

    start_iter = 0
    if (
        state.null_ok
        and state.w0 is not None
        and state.r0 is not None
        and state.icc_inv is not None
        and state.v0 is not None
    ):
        beta[:, 0] = state.b_null[0]
        if n_covar > 0:
            beta[:, 2:] = state.b_null[1:][None, :]

        # Iteration-0 Schur-complement Newton step from the covariate-only null MLE
        g_f = g if max_fit == W else g[fit_idx]
        s_g = g_f @ state.r0
        wg0 = wg_buf[:max_fit]
        np.multiply(g_f, state.w0[None, :], out=wg0)
        i_gc = wg0 @ state.c1
        i_gg = np.einsum("ij,ij->i", wg0, g_f)
        u_mat = i_gc @ state.icc_inv
        schur = i_gg - np.einsum("ij,ij->i", u_mat, i_gc)

        good0 = np.isfinite(schur) & (schur > _LOGISTIC_MIN_INFO_EIG)
        bad0 = ~good0
        if np.any(bad0):
            aborted[fit_idx[bad0]] = True
        if np.any(good0):
            good_rows = np.flatnonzero(good0)
            active0 = fit_idx[good_rows]
            schur_g = schur[good_rows]
            i_gc_g = i_gc[good_rows]
            u_mat_g = u_mat[good_rows]

            d_snp = (s_g[good_rows] - (i_gc_g @ state.v0)) / schur_g
            d_cov1 = state.v0[None, :] - d_snp[:, None] * u_mat_g

            delta0 = np.empty((good_rows.size, p), dtype=np.float64)
            delta0[:, 0] = d_cov1[:, 0]
            delta0[:, 1] = d_snp
            if n_covar > 0:
                delta0[:, 2:] = d_cov1[:, 1:]

            finite0 = np.all(np.isfinite(delta0), axis=1)
            if np.any(~finite0):
                aborted[active0[~finite0]] = True
            if np.any(finite0):
                act_ok = active0[finite0]
                del_ok = delta0[finite0]
                max_abs0 = np.max(np.abs(del_ok), axis=1)
                scale0 = np.minimum(1.0, 5.0 / np.maximum(max_abs0, 1e-12))
                del_ok = del_ok * scale0[:, None]
                beta[act_ok] += del_ok
                step_max0 = np.max(np.abs(del_ok), axis=1)
                converged[act_ok[step_max0 < step_tol]] = True
        start_iter = 1
    else:
        beta[:, 0] = _logit(float(np.mean(y)))

    for _ in range(start_iter, max_iter):
        active = fit_idx[(~converged[fit_idx]) & (~aborted[fit_idx])]
        n_act = active.size
        if n_act == 0:
            break

        g_a = g if n_act == W else g[active]
        b_a = beta if n_act == W else beta[active]

        b_cov1 = b_a[:, state.cov1_indices]
        eta = b_cov1 @ state.c1_t
        w = w_buf[:n_act]
        r = r_buf[:n_act]
        wg = wg_buf[:n_act]
        s_g_iter = sg_buf[:n_act]
        i_gg_iter = igg_buf[:n_act]
        score = score_buf[:n_act]

        np.multiply(b_a[:, 1:2], g_a, out=wg)
        eta += wg
        mu = _expit_into(eta, mu_buf[:n_act])
        np.subtract(1.0, mu, out=w)
        w *= mu
        np.subtract(y[None, :], mu, out=r)
        np.multiply(w, g_a, out=wg)
        np.einsum("ij,ij->i", r, g_a, out=s_g_iter)
        np.einsum("ij,ij->i", wg, g_a, out=i_gg_iter)

        score[:, state.cov1_indices] = r @ state.c1
        score[:, 1] = s_g_iter
        info = _assemble_logistic_info(w, wg, g_a, state, p, i_gg_pre=i_gg_iter)

        delta = np.full((n_act, p), np.nan, dtype=np.float64)
        try:
            delta[:] = np.linalg.solve(info, score[..., None])[..., 0]
        except np.linalg.LinAlgError:
            for j in range(n_act):
                try:
                    delta[j] = np.linalg.solve(info[j], score[j])
                except np.linalg.LinAlgError:
                    continue

        finite = np.all(np.isfinite(delta), axis=1)
        if np.any(~finite):
            aborted[active[~finite]] = True
        if not np.any(finite):
            break

        active_good = active[finite]
        delta_good = delta[finite]
        max_abs = np.max(np.abs(delta_good), axis=1)
        scale = np.minimum(1.0, 5.0 / np.maximum(max_abs, 1e-12))
        delta_good = delta_good * scale[:, None]
        beta[active_good] += delta_good

        # Early-exit diverging separation trajectories so they go straight to Firth
        diverged = (
            (np.abs(beta[active_good, 1]) > (_LOGISTIC_MAX_ABS_BETA + 5.0))
            | (np.max(np.abs(beta[active_good]), axis=1) > (_LOGISTIC_MAX_ABS_PARAM + 5.0))
        )
        if np.any(diverged):
            aborted[active_good[diverged]] = True

        step_max = np.max(np.abs(delta_good), axis=1)
        just_converged = (~diverged) & (step_max < step_tol)
        if np.any(just_converged):
            converged[active_good[just_converged]] = True

    conv_idx = fit_idx[converged[fit_idx] & (~aborted[fit_idx])]
    fallback_idx: List[int] = fit_idx[(~converged[fit_idx]) | aborted[fit_idx]].tolist()

    if conv_idx.size > 0:
        b_conv = beta[conv_idx]
        bounded = (
            np.all(np.isfinite(b_conv), axis=1)
            & (np.abs(b_conv[:, 1]) <= _LOGISTIC_MAX_ABS_BETA)
            & (np.max(np.abs(b_conv), axis=1) <= _LOGISTIC_MAX_ABS_PARAM)
        )
        if np.any(~bounded):
            fallback_idx.extend(conv_idx[~bounded].tolist())

        cand_idx = conv_idx[bounded]
        if cand_idx.size > 0:
            # Evaluate Fisher information, conditioning, score residual, and SE at the final BETA
            n_c = cand_idx.size
            g_c = g[cand_idx]
            b_c = beta[cand_idx]
            eta = b_c[:, state.cov1_indices] @ state.c1_t
            w = w_buf[:n_c]
            r = r_buf[:n_c]
            wg = wg_buf[:n_c]
            s_g_post = sg_buf[:n_c]
            i_gg_post = igg_buf[:n_c]

            np.multiply(b_c[:, 1:2], g_c, out=wg)
            eta += wg
            mu = _expit_into(eta, mu_buf[:n_c])
            np.subtract(1.0, mu, out=w)
            w *= mu
            np.subtract(y[None, :], mu, out=r)
            np.multiply(w, g_c, out=wg)
            np.einsum("ij,ij->i", r, g_c, out=s_g_post)
            np.einsum("ij,ij->i", wg, g_c, out=i_gg_post)

            info_final = _assemble_logistic_info(w, wg, g_c, state, p, i_gg_pre=i_gg_post)
            eigvals = np.linalg.eigvalsh(info_final)
            cond_ok = (
                np.all(np.isfinite(eigvals), axis=1)
                & (eigvals[:, 0] > _LOGISTIC_MIN_INFO_EIG)
                & (eigvals[:, 0] >= _LOGISTIC_MIN_INFO_RCOND * eigvals[:, -1])
            )

            rhs_post = np.zeros((n_c, p, 2), dtype=np.float64)
            rhs_post[:, state.cov1_indices, 0] = r @ state.c1
            rhs_post[:, 1, 0] = s_g_post
            rhs_post[:, 1, 1] = 1.0

            se2_final = np.full(n_c, np.nan, dtype=np.float64)
            rem_step = np.full(n_c, np.inf, dtype=np.float64)
            well_rows = np.flatnonzero(cond_ok)
            if well_rows.size > 0:
                try:
                    sol_post = np.linalg.solve(info_final[well_rows], rhs_post[well_rows])
                    rem_step[well_rows] = np.max(np.abs(sol_post[:, :, 0]), axis=1)
                    se2_final[well_rows] = sol_post[:, 1, 1]
                except np.linalg.LinAlgError:
                    for rw in well_rows.tolist():
                        try:
                            sol_rw = np.linalg.solve(info_final[rw], rhs_post[rw])
                            rem_step[rw] = float(np.max(np.abs(sol_rw[:, 0])))
                            se2_final[rw] = float(sol_rw[1, 1])
                        except np.linalg.LinAlgError:
                            continue

            valid = (
                cond_ok
                & (rem_step <= max(float(tol) * 100.0, 1e-6))
                & np.isfinite(se2_final)
                & (se2_final > 0.0)
                & (se2_final <= (_LOGISTIC_MAX_SE * _LOGISTIC_MAX_SE))
            )
            if np.any(valid):
                good_idx = cand_idx[valid]
                se_vals = np.sqrt(se2_final[valid])
                beta_vals = beta[good_idx, 1]
                z_vals = beta_vals / se_vals
                p_vals = 2.0 * stats.norm.sf(np.abs(z_vals))
                p_vals[~np.isfinite(p_vals)] = np.nan
                beta_out[good_idx] = beta_vals
                se_out[good_idx] = se_vals
                z_out[good_idx] = z_vals
                p_out[good_idx] = p_vals

            if np.any(~valid):
                fallback_idx.extend(cand_idx[~valid].tolist())

    seen_fallback: Set[int] = set()
    for idx in fallback_idx:
        if idx in seen_fallback:
            continue
        seen_fallback.add(idx)
        firth = _fit_firth_logistic_with_covariates(
            g[idx],
            y_binary,
            firth_covar,
            covar_orthonormal=state.covar_full_rank,
        )
        if firth is not None:
            beta_out[idx] = firth.beta
            se_out[idx] = firth.se
            z_out[idx] = firth.z
            p_out[idx] = firth.p
            test_out[idx] = "FIRTH"
            errcode_out[idx] = "."
        else:
            test_out[idx] = "FIRTH"
            errcode_out[idx] = "NONCONVERGENCE"

    return beta_out, se_out, z_out, p_out, test_out, errcode_out


def _odds_ratio_batch(beta: np.ndarray) -> np.ndarray:
    finite = np.isfinite(beta)
    safe_beta = np.where(finite, np.clip(beta, -700, 700), 0.0)
    result = np.exp(safe_beta)
    result[~finite] = np.nan
    result[finite & (beta > 700)] = np.inf
    result[finite & (beta < -700)] = 0.0
    return result


def _compute_effective_chunk_size(
    batch_size: int,
    n_samples: int,
    memory_mib: Optional[int],
    covariates_present: bool = False,
    quantitative: bool = False,
    n_covar: int = 0,
) -> int:
    base_chunk = max(1, int(batch_size))
    if memory_mib is None:
        return base_chunk
    if memory_mib < 1:
        raise ValueError("--memory must be >= 1 MiB.")

    if not covariates_present:
        bytes_per_sample = 16
    elif quantitative:
        bytes_per_sample = 32
    else:
        bytes_per_sample = 56

    bytes_per_window = max(1, int(n_samples) * bytes_per_sample)
    if covariates_present and not quantitative:
        # Budget the information matrix and its copies during batched solves.
        bytes_per_window += 3 * (2 + n_covar) ** 2 * np.dtype(np.float64).itemsize
    budget_bytes = int(memory_mib) * 1024 * 1024
    usable_bytes = max(1, int(budget_bytes * 0.30))
    memory_chunk = max(1, usable_bytes // bytes_per_window)
    return max(1, min(base_chunk, int(memory_chunk)))


def _get_process_rss_mb() -> float:
    if psutil is not None:
        try:
            return float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0)
        except (psutil.Error, PermissionError):
            pass

    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(rss) / (1024.0 * 1024.0)
    return float(rss) / 1024.0


def _enforce_memory_budget(
    memory_mib: Optional[int],
    rss_baseline_mb: Optional[float],
    context: str,
) -> None:
    if memory_mib is None or rss_baseline_mb is None:
        return

    rss_now_mb = _get_process_rss_mb()
    rss_delta_mb = rss_now_mb - rss_baseline_mb
    budget_mb = float(memory_mib)
    tolerance_mb = max(30.0, budget_mb * 0.05)
    if rss_delta_mb > (budget_mb + tolerance_mb):
        raise MemoryError(
            f"Internal memory budget exceeded during {context}: "
            f"RSS delta {rss_delta_mb:.2f} MiB > --memory {int(memory_mib)} MiB "
            f"(tolerance {tolerance_mb:.2f} MiB)."
        )


def _fisher_info_inverse(n: np.ndarray, mu: np.ndarray, x: np.ndarray) -> Optional[Tuple[np.ndarray, float]]:
    w = n * mu * (1.0 - mu)
    i00 = float(np.sum(w))
    i01 = float(np.sum(w * x))
    i11 = float(np.sum(w * x * x))
    det = i00 * i11 - i01 * i01
    if det <= 1e-12:
        return None
    inv = np.array([[i11, -i01], [-i01, i00]], dtype=np.float64) / det
    return inv, det


def _logit(p: float) -> float:
    eps = 1e-12
    p_clip = min(max(p, eps), 1.0 - eps)
    return math.log(p_clip / (1.0 - p_clip))


def _expit(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _penalized_loglik(beta: np.ndarray, n: np.ndarray, c: np.ndarray, x: np.ndarray) -> float:
    eta = beta[0] + beta[1] * x
    mu = np.clip(_expit(eta), 1e-12, 1.0 - 1e-12)
    ll = float(np.sum(c * np.log(mu) + (n - c) * np.log(1.0 - mu)))
    info = _fisher_info_inverse(n, mu, x)
    if info is None:
        return float("-inf")
    _, det = info
    return ll + 0.5 * math.log(det)


def _fit_firth_logistic_grouped(
    n: np.ndarray, c: np.ndarray, max_iter: int = 100, tol: float = 1e-8
) -> Optional[_RegressionResult]:
    x = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    n_total = float(np.sum(n))
    case_rate = float(np.sum(c) / n_total)
    beta = np.array([_logit(case_rate), 0.0], dtype=np.float64)

    converged = False
    for _ in range(max_iter):
        eta = beta[0] + beta[1] * x
        mu = _expit(eta)
        info = _fisher_info_inverse(n, mu, x)
        if info is None:
            return None
        inv_i, _ = info

        w_individual = mu * (1.0 - mu)
        quad = inv_i[0, 0] + (2.0 * inv_i[0, 1] * x) + (inv_i[1, 1] * x * x)
        h_individual = w_individual * quad
        adjusted = c - n * mu + n * h_individual * (0.5 - mu)
        score = np.array([np.sum(adjusted), np.sum(adjusted * x)], dtype=np.float64)
        delta = inv_i @ score

        current_ll = _penalized_loglik(beta, n, c, x)
        step = 1.0
        accepted = False
        while step > 1e-8:
            candidate = beta + step * delta
            candidate_ll = _penalized_loglik(candidate, n, c, x)
            if candidate_ll >= current_ll:
                beta = candidate
                accepted = True
                break
            step *= 0.5

        if not accepted:
            return None

        if float(np.max(np.abs(step * delta))) < tol:
            converged = True
            break

    if not converged or not np.all(np.isfinite(beta)):
        return None

    eta = beta[0] + beta[1] * x
    mu = _expit(eta)
    info = _fisher_info_inverse(n, mu, x)
    if info is None:
        return None
    inv_i, _ = info

    se2 = float(inv_i[1, 1])
    if (not np.isfinite(se2)) or se2 <= 0.0:
        return None
    se = math.sqrt(se2)
    z = float(beta[1] / se)
    p = float(2.0 * stats.norm.sf(abs(z)))
    if not np.isfinite(p):
        p = float("nan")

    return _RegressionResult(
        beta=float(beta[1]),
        se=se,
        z=z,
        p=p,
        test="FIRTH",
        errcode=".",
    )


def _confidence_interval_label(ci: float) -> str:
    pct = ci * 100.0
    rounded = round(pct)
    if abs(pct - rounded) < 1e-8:
        return str(int(rounded))
    text = f"{pct:.2f}".rstrip("0").rstrip(".")
    return text


def _compute_logistic_ci_or(
    beta: np.ndarray,
    se: np.ndarray,
    ci: float,
) -> Tuple[np.ndarray, np.ndarray]:
    alpha = 1.0 - ci
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    lower = _odds_ratio_batch(beta - z_crit * se)
    upper = _odds_ratio_batch(beta + z_crit * se)
    invalid = ~np.isfinite(beta) | ~np.isfinite(se) | (se < 0.0)
    lower[invalid] = np.nan
    upper[invalid] = np.nan
    return lower, upper


def _compute_linear_ci_beta(
    beta: np.ndarray,
    se: np.ndarray,
    ci: float,
    df: float,
) -> Tuple[np.ndarray, np.ndarray]:
    if df <= 0.0:
        return (
            np.full(beta.shape[0], np.nan, dtype=np.float64),
            np.full(beta.shape[0], np.nan, dtype=np.float64),
        )
    alpha = 1.0 - ci
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df))
    lower = beta - t_crit * se
    upper = beta + t_crit * se
    invalid = ~np.isfinite(beta) | ~np.isfinite(se) | (se < 0.0)
    lower[invalid] = np.nan
    upper[invalid] = np.nan
    return lower, upper


def _compute_multiple_testing_adjustments(p_values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    p = p_values.astype(np.float64, copy=False)
    n = p.shape[0]
    bonf = np.full(n, np.nan, dtype=np.float64)
    fdr = np.full(n, np.nan, dtype=np.float64)
    valid = np.isfinite(p) & (p >= 0.0) & (p <= 1.0)
    m = int(np.sum(valid))
    if m == 0:
        return bonf, fdr

    p_valid = p[valid]
    bonf[valid] = np.minimum(p_valid * m, 1.0)

    order = np.argsort(p_valid, kind="mergesort")
    sorted_p = p_valid[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    bh_sorted = sorted_p * (m / ranks)
    bh_sorted = np.minimum.accumulate(bh_sorted[::-1])[::-1]
    bh_sorted = np.clip(bh_sorted, 0.0, 1.0)

    fdr_valid = np.empty(m, dtype=np.float64)
    fdr_valid[order] = bh_sorted
    fdr[valid] = fdr_valid
    return bonf, fdr


def _apply_multiple_testing_adjustment(
    output_file: Union[str, Path],
    p_values: Sequence[float],
) -> None:
    p_arr = np.asarray(p_values, dtype=np.float64)
    bonf, fdr = _compute_multiple_testing_adjustments(p_arr)

    src = Path(output_file)
    tmp = src.with_suffix(src.suffix + ".tmp")
    row_count = 0
    use_gzip = str(src).endswith(".gz")
    with _open_tsv_for_read(src) as in_handle:
        reader = csv.reader(in_handle, delimiter="\t")
        header = next(reader)
        if "ERRCODE" in header:
            err_idx = header.index("ERRCODE")
        else:
            err_idx = len(header)
        new_header = header[:err_idx] + ["BONF", "FDR_BH"] + header[err_idx:]

        if use_gzip:
            out_handle_ctx = gzip.open(
                tmp, mode="wt", encoding="utf-8", newline="", compresslevel=1
            )
        else:
            out_handle_ctx = tmp.open("w", encoding="utf-8", newline="")
        with out_handle_ctx as out_handle:
            writer = csv.writer(out_handle, delimiter="\t")
            writer.writerow(new_header)
            for idx, row in enumerate(reader):
                if idx >= p_arr.size:
                    raise ValueError("Output row count exceeds collected p-value count.")
                row_new = row[:err_idx] + [bonf[idx], fdr[idx]] + row[err_idx:]
                writer.writerow(row_new)
                row_count += 1

    if row_count != p_arr.size:
        raise ValueError(
            f"Collected {p_arr.size} p-values, but output contains {row_count} data rows."
        )
    tmp.replace(src)


def _resolve_output_path(
    results_path: Union[str, Path],
    phe_id: str,
    default_suffix: str = "_admixmap.tsv.gz",
) -> Path:
    text = str(results_path)
    path = Path(text)

    if path.suffix in {".tsv", ".gz"}:
        path.parent.mkdir(parents=True, exist_ok=True)
        return path
    if text.endswith("/") or path.is_dir() or path.suffix == "":
        path.mkdir(parents=True, exist_ok=True)
        return path / f"{phe_id}{default_suffix}"

    out = Path(text + f"{phe_id}{default_suffix}")
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


@contextmanager
def _open_tsv_for_read(path: Union[str, Path]):
    p = Path(path)
    if str(p).endswith(".gz"):
        with gzip.open(p, mode="rt", encoding="utf-8", newline="") as handle:
            yield handle
    else:
        with p.open("r", encoding="utf-8", newline="") as handle:
            yield handle


@contextmanager
def _open_tsv_for_write(path: Union[str, Path], *, compresslevel: int = 1):
    """Text TSV writer; gzip with fast compression when path ends with '.gz'."""
    p = Path(path)
    if str(p).endswith(".gz"):
        with gzip.open(
            p,
            mode="wt",
            encoding="utf-8",
            newline="",
            compresslevel=int(compresslevel),
        ) as handle:
            yield handle
    else:
        with p.open("w", encoding="utf-8", newline="") as handle:
            yield handle
