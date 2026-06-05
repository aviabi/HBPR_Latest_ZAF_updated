"""
InnoImpact Incrementality Module — South Africa (ZAF) Beer Portfolio
=====================================================================
Computes counterfactual predictions, portfolio-level incrementality,
two-stage SKU-level allocation, and monthly outputs.

Model: v7 — 3-gamma logspace (softplus gamma_exist, unified gamma_cross, SKU-level gamma_own)
Signal: 3-channel structured interaction (own, same_brand_cross, diff_brand_cross)
Gammas (v7):
  gamma_own (per-inno-SKU, positive via log-space): innovation SKU's own distribution lift
  gamma_cross (per-brand, unified tight prior): cross-innovation effects on innovation SKUs (ch1+ch2)
  gamma_exist (per-brand, ≤0 via -SCALE*softplus): existing SKU response to diff_brand innovation (ch2 only)

Counterfactual logic:
  All SKUs: set all 3 inno signal channels = 0
  Innovation SKUs: additionally zero lag (no prior-month momentum in CF world)

Incrementality = model_predicted - model_counterfactual
  (pure model-driven, eliminates residual noise from observed vs predicted gap)

SKU Allocation (Two-Stage):
  Stage 1: Portfolio-level lift from Bayesian counterfactual (this module)
  Stage 2: Bounded regularized ridge regression on L2-normalized innovation
            volumes to allocate portfolio lift across SKUs (two_stage_v1.py).
            Budget-balanced to sum exactly to model_incrementality.

Outputs:
  - monthly_portfolio.csv
  - two_stage_allocation.csv
  - sku_level_incrementality.csv
  - portfolio_incrementality.json
"""

import numpy as np
import pandas as pd
import arviz as az
import os
import json
import logging

from inno_impact_preprocessing import (
    prepare_joint_data, fourier_features,
    INNOVATION_MAP, INNOVATION_SKUS, INNOVATION_CODES, N_INNOVATIONS, INNO_BRAND,
    INNOVATION_LAUNCH_MONTHS,
    SKU_CONTINUOUS_REGRESSORS, X_COLS,
    N_REGRESSORS, N_SKU_CONT, N_BRAND_FEAT, N_INNO_SIGNAL, N_DUMMY, N_CONT,
    FOURIER_K, FOURIER_PERIOD, DATA_FILE,
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# TRACE LOADING
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

def load_trace(sku_name: str, trace_dir: str = 'model_artifacts/traces') -> az.InferenceData:
    """Load per-SKU trace from NetCDF file."""
    safe_name = sku_name.replace(' ', '_').replace("'", "")
    filepath = os.path.join(trace_dir, f"{safe_name}_trace.nc")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Trace file not found: {filepath}")
    return az.from_netcdf(filepath)


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# POSTERIOR EXTRACTION
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

def extract_posterior_arrays(trace: az.InferenceData) -> dict:
    """
    Extract posterior parameter arrays from per-SKU trace.

    Returns dict with keys:
      intercept, slope, beta_cont, beta_brand_feat, beta_event,
      beta_fourier, gamma_own, gamma_cross,
      gamma_exist, sigma_obs, n_samples,
      is_innovation
    """
    posterior = trace.posterior
    n_chains = posterior.dims['chain']
    n_draws = posterior.dims['draw']
    n_samples = n_chains * n_draws

    intercept = posterior['intercept'].values.flatten()
    slope = posterior['slope'].values.flatten()

    # Beta cont (13)
    beta_cont_xr = posterior['beta_cont']
    beta_cont_dims = [d for d in beta_cont_xr.dims if d not in ('chain', 'draw')]
    if beta_cont_dims:
        n_b = beta_cont_xr.sizes[beta_cont_dims[0]]
        beta_cont = beta_cont_xr.values.reshape(n_samples, n_b).T  # (13, n_samples)
    else:
        beta_cont = beta_cont_xr.values.flatten().reshape(1, n_samples)

    # Beta brand feat (1)
    beta_bf_xr = posterior['beta_brand_feat']
    bf_dims = [d for d in beta_bf_xr.dims if d not in ('chain', 'draw')]
    if bf_dims:
        n_bf = beta_bf_xr.sizes[bf_dims[0]]
        beta_brand_feat = beta_bf_xr.values.reshape(n_samples, n_bf).T
    else:
        beta_brand_feat = beta_bf_xr.values.flatten().reshape(1, n_samples)

    # Beta event (3)
    beta_ev_xr = posterior['beta_event']
    ev_dims = [d for d in beta_ev_xr.dims if d not in ('chain', 'draw')]
    if ev_dims:
        n_ev = beta_ev_xr.sizes[ev_dims[0]]
        beta_event = beta_ev_xr.values.reshape(n_samples, n_ev).T
    else:
        beta_event = beta_ev_xr.values.flatten().reshape(1, n_samples)

    # Fourier
    beta_fourier_xr = posterior['beta_fourier']
    f_dims = [d for d in beta_fourier_xr.dims if d not in ('chain', 'draw')]
    if f_dims:
        n_f = beta_fourier_xr.sizes[f_dims[0]]
        beta_fourier = beta_fourier_xr.values.reshape(n_samples, n_f).T
    else:
        beta_fourier = beta_fourier_xr.values.flatten().reshape(1, n_samples)

    # Gammas —: 3 structured gammas (gamma_cross unified)
    gamma_own = posterior['gamma_own'].values.flatten()              # (n_samples,)
    gamma_cross = posterior['gamma_cross'].values.flatten()          # (n_samples,)
    gamma_exist = posterior['gamma_exist'].values.flatten()            # (n_samples,)

    # Noise
    sigma_obs = posterior['sigma_obs'].values.flatten()

    # Is innovation (from trace attrs)
    is_innovation = bool(posterior.attrs.get('is_innovation', 0))

    return {
        'intercept': intercept,
        'slope': slope,
        'beta_cont': beta_cont,
        'beta_brand_feat': beta_brand_feat,
        'beta_event': beta_event,
        'beta_fourier': beta_fourier,
        'gamma_own': gamma_own,
        'gamma_cross': gamma_cross,
        'gamma_exist': gamma_exist,
        'sigma_obs': sigma_obs,
        'n_samples': n_samples,
        'is_innovation': is_innovation,
    }


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# SKU PREDICTION
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

def predict_sku(sku_data: dict, params: dict,
                inno_override: np.ndarray = None,
                zero_innovation: bool = False,
                zero_lag: bool = False,
                iterative_cf_lag: bool = True,
                n_samples_use: int = None,
                sample_indices: np.ndarray = None,
                trend_dampen_phi: float = None,
                train_end_ym: int = None) -> dict:
    """
    Generate predictions for a single SKU (3-channel inno signal).

    Args:
      sku_data: dict from get_sku_data()
      params: dict from extract_posterior_arrays()
      inno_override: if provided, (T, 3) array to override 3 inno channels
      zero_innovation: if True, set all 3 inno channels = 0 (counterfactual)
      zero_lag: if True, zero the log_volume_lag1 feature (legacy)
      iterative_cf_lag: if True, iteratively recompute lag from CF predictions
      n_samples_use: limit posterior samples
      sample_indices: explicit indices for paired comparison
      trend_dampen_phi: if set (e.g. 0.90), apply Holt-Winters style damping
          to slope contributions for months beyond training. The slope at
          OOS step h is multiplied by sum(phi^1..phi^h)/h to gradually
          attenuate the trend extrapolation.
      train_end_ym: year-month of training end (e.g. 202412). Required if
          trend_dampen_phi is set.

    Returns dict with y_pred_point, y_vol_point, y_pred_samples, y_vol_samples, y_vol_median.
    """
    intercept = params['intercept']
    slope = params['slope']
    beta_cont = params['beta_cont']
    beta_brand_feat = params['beta_brand_feat']
    beta_event = params['beta_event']
    beta_fourier = params['beta_fourier']
    gamma_own = params['gamma_own']             # (n_samples,)
    gamma_cross = params['gamma_cross']          # (n_samples,)
    gamma_exist = params['gamma_exist']            # (n_samples,)
    n_samples = params['n_samples']
    is_innovation = params['is_innovation']

    if sample_indices is not None:
        intercept = intercept[sample_indices]
        slope = slope[sample_indices]
        beta_cont = beta_cont[:, sample_indices]
        beta_brand_feat = beta_brand_feat[:, sample_indices]
        beta_event = beta_event[:, sample_indices]
        beta_fourier = beta_fourier[:, sample_indices]
        gamma_own = gamma_own[sample_indices]
        gamma_cross = gamma_cross[sample_indices]
        gamma_exist = gamma_exist[sample_indices]
        n_samples = len(sample_indices)
    elif n_samples_use and n_samples_use < n_samples:
        idx = np.random.choice(n_samples, n_samples_use, replace=False)
        intercept = intercept[idx]
        slope = slope[idx]
        beta_cont = beta_cont[:, idx]
        beta_brand_feat = beta_brand_feat[:, idx]
        beta_event = beta_event[:, idx]
        beta_fourier = beta_fourier[:, idx]
        gamma_own = gamma_own[idx]
        gamma_cross = gamma_cross[idx]
        gamma_exist = gamma_exist[idx]
        n_samples = n_samples_use

    X = sku_data['X'].copy()  # (T, 19)
    X_fourier = sku_data['X_fourier']  # (T, n_fourier)
    T = sku_data['n_obs']
    t_norm = sku_data['t_norm']

    # Extract sub-blocks from X
    X_sku_cont = X[:, :N_SKU_CONT].copy()                                      # (T, 10)
    X_brand_f = X[:, N_SKU_CONT:N_SKU_CONT + N_BRAND_FEAT]                    # (T, 1)
    X_inno = X[:, N_SKU_CONT + N_BRAND_FEAT:
                  N_SKU_CONT + N_BRAND_FEAT + N_INNO_SIGNAL].copy()            # (T, 3)
    X_dum = X[:, N_SKU_CONT + N_BRAND_FEAT + N_INNO_SIGNAL:]                  # (T, 5)

    # Apply counterfactual logic
    if zero_innovation:
        X_inno[:, :] = 0.0
    elif inno_override is not None:
        X_inno[:, :] = inno_override[:T, :]

    # Lag column index for iterative CF propagation
    lag_col_idx = SKU_CONTINUOUS_REGRESSORS.index('log_volume_lag1')

    # Legacy zero_lag (only if iterative_cf_lag is not used)
    if zero_lag and not iterative_cf_lag and is_innovation:
        X_sku_cont[:, lag_col_idx] = 0.0

    # Lag scaling stats for iterative CF
    lag_mean = sku_data.get('lag_mean', 0.0)
    lag_std = sku_data.get('lag_std', 1.0)

    def _compute_inno_effect_point(X_inno_t, gamma_own_m, gamma_cross_m, gamma_exist_m):
        """Compute inno effect for a single time step (point estimate)."""
        if is_innovation:
            return (gamma_own_m * X_inno_t[0]
                    + gamma_cross_m * (X_inno_t[1] + X_inno_t[2]))
        else:
            return gamma_exist_m * X_inno_t[2]

    def _compute_inno_effect_sample(X_inno_t, g_own, g_cross, g_exist):
        """Compute inno effect for a single time step and sample."""
        if is_innovation:
            return g_own * X_inno_t[0] + g_cross * (X_inno_t[1] + X_inno_t[2])
        else:
            return g_exist * X_inno_t[2]

    # Pre-compute non-lag continuous features contribution (shared logic)
    # Split X_sku_cont into lag and non-lag parts for vectorized computation
    non_lag_mask = np.ones(N_SKU_CONT, dtype=bool)
    non_lag_mask[lag_col_idx] = False
    X_non_lag = X_sku_cont[:, non_lag_mask]        # (T, N_SKU_CONT-1)
    beta_cont_non_lag = beta_cont[non_lag_mask, :]  # (N_SKU_CONT-1, n_samples)
    beta_lag = beta_cont[lag_col_idx, :]            # (n_samples,)

    # Pre-compute innovation effect for all samples at all time steps: (T, n_samples)
    if is_innovation:
        inno_effect_all = (X_inno[:, 0:1] * gamma_own[None, :]
                          + (X_inno[:, 1:2] + X_inno[:, 2:3]) * gamma_cross[None, :])  # (T, n_samples)
    else:
        inno_effect_all = (X_inno[:, 2:3] * gamma_exist[None, :])  # (T, n_samples)

    # Pre-compute all time-step contributions that don't depend on lag: (T, n_samples)
    # trend: intercept + slope*t
    trend_all = (intercept[None, :]
                 + slope[None, :] * t_norm[:, None])  # (T, n_samples)

    # Apply Holt-Winters style trend dampening for OOS months
    _dampen_ratios = None  # per-timestep dampening ratios for point estimates
    if trend_dampen_phi is not None and train_end_ym is not None:
        year_months = sku_data['year_months']
        # Find the last training month index
        train_indices = np.where(year_months <= train_end_ym)[0]
        if len(train_indices) > 0:
            last_train_idx = train_indices[-1]
            phi = trend_dampen_phi
            # Trend at the training boundary (anchor point)
            trend_at_boundary = (intercept[None, :]
                                 + slope[None, :] * t_norm[last_train_idx])  # (1, n_samples)
            # Pre-compute dampening ratios for point estimates
            _dampen_ratios = np.ones(T)
            for t in range(last_train_idx + 1, T):
                h = t - last_train_idx  # steps beyond training
                # Damped cumulative factor: phi + phi^2 + ... + phi^h
                damped_factor = phi * (1 - phi**h) / (1 - phi)
                damping_ratio = damped_factor / h
                _dampen_ratios[t] = damping_ratio
                # Apply to trend_all (used by per-sample predictions)
                trend_all[t, :] = trend_at_boundary + (trend_all[t, :] - trend_at_boundary) * damping_ratio

    # fourier: X_fourier (T, n_fourier) @ beta_fourier (n_fourier, n_samples) -> (T, n_samples)
    fourier_all = X_fourier @ beta_fourier  # (T, n_samples)

    # non-lag continuous: X_non_lag (T, K) @ beta_cont_non_lag (K, n_samples) -> (T, n_samples)
    cont_non_lag_all = X_non_lag @ beta_cont_non_lag  # (T, n_samples)

    # brand feat: X_brand_f (T, 1) @ beta_brand_feat (1, n_samples) -> (T, n_samples)
    brand_feat_all = X_brand_f @ beta_brand_feat  # (T, n_samples)

    # dummies: X_dum (T, 5) @ beta_event (5, n_samples) -> (T, n_samples)
    dummy_all = X_dum @ beta_event  # (T, n_samples)

    # Base prediction (everything except the lag contribution): (T, n_samples)
    base_all = (trend_all + fourier_all + cont_non_lag_all
                + brand_feat_all + inno_effect_all + dummy_all)

    if iterative_cf_lag:
        # -- Iterative CF lag propagation (point estimate) --
        beta_cont_mean = beta_cont.mean(axis=1)
        beta_bf_mean = beta_brand_feat.mean(axis=1)
        beta_ev_mean = beta_event.mean(axis=1)
        beta_four_mean = beta_fourier.mean(axis=1)
        intercept_mean = intercept.mean()
        slope_mean = slope.mean()
        gamma_own_mean = gamma_own.mean()
        gamma_cross_mean = gamma_cross.mean()
        gamma_exist_mean = gamma_exist.mean()

        pred_point = np.zeros(T)
        X_cont_iter = X_sku_cont.copy()

        for t in range(T):
            if t > 0:
                cf_lag_raw = pred_point[t - 1]
                X_cont_iter[t, lag_col_idx] = (cf_lag_raw - lag_mean) / lag_std

            inno_eff = _compute_inno_effect_point(
                X_inno[t], gamma_own_mean, gamma_cross_mean, gamma_exist_mean)

            pred_point[t] = (intercept_mean + slope_mean * t_norm[t]
                             + X_fourier[t] @ beta_four_mean
                             + X_cont_iter[t] @ beta_cont_mean
                             + X_brand_f[t] @ beta_bf_mean
                             + inno_eff
                             + X_dum[t] @ beta_ev_mean)

            # Apply trend dampening to point estimate if active
            if _dampen_ratios is not None and _dampen_ratios[t] < 1.0:
                trend_undamped = (intercept_mean + slope_mean * t_norm[t])
                trend_boundary = (intercept_mean + slope_mean * t_norm[last_train_idx])
                trend_damped = trend_boundary + (trend_undamped - trend_boundary) * _dampen_ratios[t]
                pred_point[t] += (trend_damped - trend_undamped)

        y_vol_point = np.clip(np.exp(pred_point) - 1, 0, None)

        # -- Per-sample iterative predictions (vectorized across samples) --
        # Loop over T only; all n_samples computed simultaneously per time step
        y_pred_samples = np.zeros((T, n_samples))
        # Original lag feature value (scaled) from data for t=0
        data_lag_scaled_t0 = X_sku_cont[0, lag_col_idx]

        for t in range(T):
            if t > 0:
                # Iteratively propagate: lag = previous prediction, z-scored
                lag_scaled = (y_pred_samples[t - 1, :] - lag_mean) / lag_std  # (n_samples,)
            else:
                # First time step: use the data's original lag value
                lag_scaled = np.full(n_samples, data_lag_scaled_t0)

            # Full prediction for time t, all samples at once
            y_pred_samples[t, :] = base_all[t, :] + lag_scaled * beta_lag  # (n_samples,)

    else:
        # -- Standard (non-iterative) prediction --
        if is_innovation:
            inno_effect_vec = (gamma_own.mean() * X_inno[:, 0]
                              + gamma_cross.mean() * (X_inno[:, 1] + X_inno[:, 2]))
        else:
            inno_effect_vec = (gamma_exist.mean() * X_inno[:, 2])

        pred_point = (intercept.mean() + slope.mean() * t_norm
                      + X_fourier @ beta_fourier.mean(axis=1)
                      + X_sku_cont @ beta_cont.mean(axis=1)
                      + X_brand_f @ beta_brand_feat.mean(axis=1)
                      + inno_effect_vec
                      + X_dum @ beta_event.mean(axis=1))

        # Apply trend dampening to point estimate if active
        if _dampen_ratios is not None:
            trend_undamped = (intercept.mean() + slope.mean() * t_norm)
            trend_boundary_val = (intercept.mean() + slope.mean() * t_norm[last_train_idx])
            trend_damped = trend_boundary_val + (trend_undamped - trend_boundary_val) * _dampen_ratios
            pred_point += (trend_damped - trend_undamped)
        y_vol_point = np.clip(np.exp(pred_point) - 1, 0, None)

        # Vectorized: use original data lag (no iterative propagation)
        lag_scaled_all = X_sku_cont[:, lag_col_idx:lag_col_idx+1]  # (T, 1)
        lag_contrib_all = lag_scaled_all * beta_lag[None, :]  # (T, n_samples)
        y_pred_samples = base_all + lag_contrib_all  # (T, n_samples)

    y_vol_samples = np.clip(np.exp(y_pred_samples) - 1, 0, None)
    y_vol_median = np.median(y_vol_samples, axis=1)

    return {
        'y_pred_point': pred_point,
        'y_vol_point': y_vol_point,
        'y_pred_samples': y_pred_samples,
        'y_vol_samples': y_vol_samples,
        'y_vol_median': y_vol_median,
    }


# ══════════════════════════════════════════════════════════════════════════
# DATE UTILITIES
# ══════════════════════════════════════════════════════════════════════════

def _subtract_months(ym: int, n: int) -> int:
    """Subtract n months from a YYYYMM integer. E.g. _subtract_months(202501, 11) -> 202402."""
    y, m = divmod(ym, 100)
    total = y * 12 + (m - 1) - n
    return (total // 12) * 100 + (total % 12) + 1


def _detect_eval_window(joint_data: dict, n_months: int = 12) -> tuple:
    """Auto-detect evaluation window: latest n_months from the data."""
    all_yms = set()
    for sku_name in joint_data['sku_list']:
        sd = joint_data['sku_data'][sku_name]
        all_yms.update(sd['year_months'].tolist())
    last_ym = int(max(all_yms))
    first_ym = _subtract_months(last_ym, n_months - 1)
    return first_ym, last_ym


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# PORTFOLIO INCREMENTALITY
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

def compute_incrementality(joint_data: dict,
                            trace_dir: str = 'model_artifacts/traces',
                            eval_start: int = None,
                            eval_end: int = None,
                            n_samples_use: int = None) -> dict:
    """
    Compute portfolio-level incrementality.

    Pure incrementality = Predicted portfolio (all SKUs) - CF portfolio (all SKUs).
    CF is computed for ALL SKUs with all 3 inno signal channels set to 0.
    Symmetric observed lag for ALL SKUs (both factual & CF): lag is identical
    in both, so it cancels in subtraction. Only the direct gamma × innovation_signal
    effect remains. Innovation SKUs still contribute non-zero CF volume from their
    intercept/trend/features baseline.

    Also accumulates per-posterior-draw monthly portfolio lift samples for
    Stage 2 two-stage allocation.
    """
    # Auto-detect eval window if not specified
    if eval_start is None or eval_end is None:
        eval_start, eval_end = _detect_eval_window(joint_data, n_months=12)
        logger.info(f"  Auto-detected eval window: {eval_start} – {eval_end}")

    sku_list = joint_data['sku_list']
    sku_data_all = joint_data['sku_data']
    existing_skus = joint_data['existing_skus']
    innovation_skus = joint_data['innovation_skus']

    sku_results = []
    monthly_rows = []

    # For two-stage allocation: collect per-draw monthly lift
    # and innovation SKU observed monthly volumes
    # Build full eval time grid from eval_start to eval_end
    _start_y, _start_m = eval_start // 100, eval_start % 100
    _end_y, _end_m = eval_end // 100, eval_end % 100
    eval_year_months = np.array([
        y * 100 + m
        for y in range(_start_y, _end_y + 1)
        for m in range(1, 13)
        if _start_y * 100 + _start_m <= y * 100 + m <= _end_y * 100 + _end_m
    ])
    monthly_lift_samples_by_sku = {}  # sku -> (T_eval, n_draw) factual - CF samples
    inno_monthly_vols = {}  # sku -> (T_eval,) observed volume
    actual_n_draw = None

    for sku_name in sku_list:
        try:
            trace = load_trace(sku_name, trace_dir)
            params = extract_posterior_arrays(trace)
        except Exception as e:
            logger.warning(f"  Skipping {sku_name}: {e}")
            continue

        sd = sku_data_all[sku_name]
        year_months = sd['year_months']
        eval_mask = (year_months >= eval_start) & (year_months <= eval_end)

        if eval_mask.sum() == 0:
            continue

        is_inno = sd['is_innovation']

        # Use full posterior draws for Stage 2 allocation
        if actual_n_draw is None:
            actual_n_draw = params['n_samples']

        # Factual prediction (use actual observed lag)
        pred_factual = predict_sku(sd, params, zero_innovation=False,
                                   iterative_cf_lag=False,
                                   n_samples_use=n_samples_use)

        # Observed volume (from raw data)
        observed_vol = np.exp(sd['y']) - 1  # full series
        obs_eval = observed_vol[eval_mask]
        # Posterior predictive mean (proper mean under nonlinear exp transform)
        pred_eval = pred_factual['y_vol_samples'][eval_mask, :actual_n_draw].mean(axis=1)

        # Counterfactual: zero innovation pressure for all SKUs.
        # Symmetric observed lag (no zero_lag): lag is identical in factual & CF,
        # cancels in subtraction so only direct gamma × signal effect remains.
        pred_cf = predict_sku(sd, params, zero_innovation=True,
                              iterative_cf_lag=False,
                              n_samples_use=n_samples_use)
        cf_eval = pred_cf['y_vol_samples'][eval_mask, :actual_n_draw].mean(axis=1)

        total_obs = float(obs_eval.sum())
        total_pred = float(pred_eval.sum())
        total_cf = float(cf_eval.sum())
        model_effect = total_pred - total_cf

        sku_results.append({
            'sku_name': sku_name,
            'is_innovation': is_inno,
            'observed_volume_hl': total_obs,
            'predicted_volume_hl': total_pred,
            'cf_volume_hl': total_cf,
            'model_effect_hl': model_effect,
        })

        # Monthly detail
        eval_ym = year_months[eval_mask]
        for i, ym in enumerate(eval_ym):
            monthly_rows.append({
                'sku_name': sku_name,
                'year_month': int(ym),
                'is_innovation': is_inno,
                'observed_vol': float(obs_eval[i]),
                'predicted_vol': float(pred_eval[i]),
                'cf_vol': float(cf_eval[i]),
                'model_effect': float(pred_eval[i] - cf_eval[i]),
            })

        # Collect per-draw samples for two-stage allocation
        # Align to full eval grid (some SKUs may have fewer months)
        sku_eval_ym = year_months[eval_mask]
        factual_samples = pred_factual['y_vol_samples'][eval_mask, :actual_n_draw]
        cf_samples = pred_cf['y_vol_samples'][eval_mask, :actual_n_draw]
        lift_raw = factual_samples - cf_samples  # (T_sku, n_draw)

        # Map to full eval grid positions
        sku_month_indices = np.array([
            np.where(eval_year_months == ym)[0][0] for ym in sku_eval_ym
            if ym in eval_year_months
        ])
        lift_aligned = np.zeros((len(eval_year_months), actual_n_draw))
        lift_aligned[sku_month_indices] = lift_raw
        monthly_lift_samples_by_sku[sku_name] = lift_aligned

        # Collect innovation SKU observed monthly volumes (aligned to full grid)
        if is_inno:
            vol_aligned = np.zeros(len(eval_year_months))
            vol_aligned[sku_month_indices] = obs_eval
            inno_monthly_vols[sku_name] = vol_aligned

    sku_df = pd.DataFrame(sku_results)
    monthly_df = pd.DataFrame(monthly_rows)

    # â”€â”€ Monthly portfolio aggregation â”€â”€
    monthly_portfolio = _aggregate_monthly_portfolio(monthly_df)

    # â”€â”€ Portfolio decomposition â”€â”€
    inno_df = sku_df[sku_df['is_innovation']]
    exist_df = sku_df[~sku_df['is_innovation']]

    inno_gross = float(inno_df['observed_volume_hl'].sum())
    total_portfolio_obs = float(sku_df['observed_volume_hl'].sum())
    total_portfolio_pred = float(sku_df['predicted_volume_hl'].sum())
    total_portfolio_cf = float(sku_df['cf_volume_hl'].sum())

    # Incrementality = model_predicted - model_counterfactual (model-driven)
    model_incr = total_portfolio_pred - total_portfolio_cf
    model_cannib = inno_gross - model_incr

    model_incr_pct = (model_incr / total_portfolio_pred * 100) if total_portfolio_pred > 0 else 0.0
    model_incr_rate = (model_incr / inno_gross * 100) if inno_gross > 0 else 0.0

    portfolio = {
        'inno_gross_hl': inno_gross,
        'pure_incr_hl': model_incr,
        'cannib_hl': model_cannib,
        'total_portfolio_hl': total_portfolio_obs,
        'incrementality_pct': model_incr_pct,
        'incrementality_rate': model_incr_rate,
        'eval_start': eval_start,
        'eval_end': eval_end,
    }

    logger.info("\n" + "=" * 60)
    logger.info("PORTFOLIO INCREMENTALITY (v8.0 -- Structured-Inno-Interaction)")
    logger.info("=" * 60)
    logger.info(f"  Evaluation window: {eval_start} -- {eval_end}")
    logger.info(f"  Innovation gross (pred):  {inno_gross:>12,.0f} HL")
    logger.info(f"  Model incrementality:     {model_incr:>12,.0f} HL ({model_incr_pct:.2f}% of portfolio)")
    logger.info(f"  Model cannibalization:   -{model_cannib:>12,.0f} HL")
    logger.info(f"  Model incr. rate:         {model_incr_rate:.1f}% of innovation volume")
    logger.info(f"  Portfolio total (obs):    {total_portfolio_obs:>12,.0f} HL")
    logger.info(f"  Portfolio total (pred):   {total_portfolio_pred:>12,.0f} HL")
    logger.info(f"  Portfolio total (CF):     {total_portfolio_cf:>12,.0f} HL")

    # Aggregate monthly_lift_samples across all SKUs for portfolio lift per draw
    T_eval = len(eval_year_months)
    if T_eval > 0 and monthly_lift_samples_by_sku:
        monthly_lift_samples = np.zeros((T_eval, actual_n_draw))
        for sku_name, lift_arr in monthly_lift_samples_by_sku.items():
            monthly_lift_samples += lift_arr
    else:
        monthly_lift_samples = None

    return {
        'sku_level': sku_df,
        'monthly_detail': monthly_df,
        'monthly_portfolio': monthly_portfolio,
        'portfolio': portfolio,
        # Two-stage allocation inputs
        'monthly_lift_samples': monthly_lift_samples,
        'inno_monthly_vols': inno_monthly_vols,
        'n_draw': actual_n_draw,
    }


def _aggregate_monthly_portfolio(monthly_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate SKU-level monthly data into portfolio-level monthly output."""
    rows = []
    for ym, grp in monthly_df.groupby('year_month'):
        obs = grp['observed_vol'].sum()
        pred = grp['predicted_vol'].sum()
        cf = grp['cf_vol'].sum()
        inno_grp = grp[grp['is_innovation']]
        inno_gross = float(inno_grp['predicted_vol'].sum())
        inno_gross_obs = float(inno_grp['observed_vol'].sum())
        model_incr = pred - cf
        n_skus = len(grp['sku_name'].unique())

        rows.append({
            'year_month': int(ym),
            'observed_vol_hl': float(obs),
            'predicted_vol_hl': float(pred),
            'cf_vol_hl': float(cf),
            'inno_gross_hl': inno_gross,
            'inno_gross_obs_hl': inno_gross_obs,
            'pure_incr_hl': float(model_incr),
            'n_skus': n_skus,
        })

    return pd.DataFrame(rows).sort_values('year_month').reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════
# PLACEBO CHECK
# ══════════════════════════════════════════════════════════════════

def run_placebo_check(joint_data: dict,
                      trace_dir: str = 'model_artifacts/traces',
                      placebo_start: int = None,
                      placebo_end: int = None) -> pd.DataFrame:
    """
    Placebo check: for existing SKUs in the pre-innovation window,
    factual and counterfactual should be nearly identical (< 3% deviation).

    If placebo_start/placebo_end are not provided, the window is automatically
    derived as the 12 months ending just before the earliest innovation launch.
    """
    existing_skus = joint_data['existing_skus']
    sku_data_all = joint_data['sku_data']

    # Auto-derive placebo window if not specified
    if placebo_start is None or placebo_end is None:
        # Use explicit launch_month from data (INNOVATION_LAUNCH_MONTHS)
        if INNOVATION_LAUNCH_MONTHS:
            earliest_launch = min(INNOVATION_LAUNCH_MONTHS.values())
        else:
            # Fallback: derive from first non-zero own-dist signal
            innovation_skus = joint_data['innovation_skus']
            earliest_launch = None
            for sku_name in innovation_skus:
                sd = sku_data_all[sku_name]
                ym = sd['year_months']
                inno_idx = sd['inno_signal_indices'][0]
                own_dist = sd['X'][:, inno_idx]
                nonzero = np.where(own_dist > 0)[0]
                if len(nonzero) > 0:
                    launch_ym = int(ym[nonzero[0]])
                else:
                    launch_ym = int(ym[0])
                if earliest_launch is None or launch_ym < earliest_launch:
                    earliest_launch = launch_ym

        if earliest_launch is None:
            raise ValueError("Cannot determine placebo window: no innovation SKUs found.")

        # placebo_end = month before earliest launch
        y, m = divmod(earliest_launch, 100)
        total = y * 12 + (m - 1) - 1  # subtract 1 month
        placebo_end = (total // 12) * 100 + (total % 12) + 1

        # placebo_start = 12 months before placebo_end (inclusive)
        total_start = (placebo_end // 100) * 12 + (placebo_end % 100 - 1) - 11
        placebo_start = (total_start // 12) * 100 + (total_start % 12) + 1

        logger.info(f"  Auto-derived placebo window: {placebo_start}–{placebo_end} "
                    f"(12 months before earliest innovation launch {earliest_launch})")

    results = []
    for sku_name in existing_skus:
        try:
            trace = load_trace(sku_name, trace_dir)
            params = extract_posterior_arrays(trace)
        except Exception as e:
            continue

        sd = sku_data_all[sku_name]
        year_months = sd['year_months']
        mask = (year_months >= placebo_start) & (year_months <= placebo_end)
        if mask.sum() == 0:
            continue

        pred_factual = predict_sku(sd, params, zero_innovation=False, iterative_cf_lag=False)
        pred_cf = predict_sku(sd, params, zero_innovation=True, iterative_cf_lag=False)

        vol_fact = pred_factual['y_vol_point'][mask]
        vol_cf = pred_cf['y_vol_point'][mask]

        pct_diff = np.mean(np.abs(vol_fact - vol_cf) / (vol_fact.clip(min=1))) * 100

        results.append({
            'sku_name': sku_name,
            'mean_pct_deviation': pct_diff,
            'pass': pct_diff < 3.0,
        })

    df = pd.DataFrame(results)
    n_pass = df['pass'].sum()
    logger.info(f"\n  Placebo check: {n_pass}/{len(df)} SKUs pass (<3% deviation)")
    return df


# ══════════════════════════════════════════════════════════════════
# TWO-STAGE SKU ALLOCATION (Ridge, budget-balanced)
# β*-centered ridge with CV-based λ selection + Brent LOO-CV cross-check
# ══════════════════════════════════════════════════════════════════

def _cv_based_lambda(V, delta):
    """
    Select λ via coefficient-of-variation (CV) method.

    Lambda is proportional to the variability in innovation volumes:
      λ = CV_eff² × (||δ||² / ||V||_F²)

    Where CV_eff combines temporal volatility and cross-sectional dispersion:
      CV_eff = sqrt(CV_temporal² + CV_cross²)

    This is data-driven, instant to compute, and auto-adapts to any market scale.

    Args:
      V: (T_eval, n_inno) volume matrix
      delta: (T_eval,) mean portfolio lift vector

    Returns:
      (lambda_cv, diagnostics_dict)
    """
    T_eval, n_inno = V.shape

    # Step 1: Per-SKU temporal CV
    sku_means = V.mean(axis=0)
    sku_stds = V.std(axis=0, ddof=0)
    cv_per_sku = np.where(sku_means > 0, sku_stds / sku_means, 0.0)

    # Step 2: Volume-weighted average temporal CV
    total_vols = V.sum(axis=0)
    total_vol_sum = total_vols.sum()
    if total_vol_sum > 0:
        vol_weights_cv = total_vols / total_vol_sum
        cv_temporal = float(np.dot(vol_weights_cv, cv_per_sku))
    else:
        cv_temporal = 0.0

    # Step 3: Cross-sectional CV (dispersion of total SKU volumes)
    mean_total_vol = total_vols.mean()
    std_total_vol = total_vols.std(ddof=0)
    cv_cross = float(std_total_vol / mean_total_vol) if mean_total_vol > 0 else 0.0

    # Step 4: Effective CV (Euclidean combination)
    cv_eff = float(np.sqrt(cv_temporal**2 + cv_cross**2))

    # Step 5: Scale ratio (signal-to-feature normalization)
    d_norm_sq = float(np.sum(delta**2))
    v_norm_sq = float(np.sum(V**2))
    scale_ratio = d_norm_sq / v_norm_sq if v_norm_sq > 0 else 1.0

    # Step 6: Final lambda
    lambda_cv = cv_eff**2 * scale_ratio
    lambda_cv = max(lambda_cv, 1e-6)

    diagnostics = {
        'cv_per_sku': cv_per_sku,
        'cv_temporal': cv_temporal,
        'cv_cross': cv_cross,
        'cv_eff': cv_eff,
        'scale_ratio': scale_ratio,
        'd_norm_sq': d_norm_sq,
        'v_norm_sq': v_norm_sq,
        'lambda_cv': lambda_cv,
    }
    return lambda_cv, diagnostics


def _loocv_lambda(V, delta, beta_star, vol_weights, r):
    """
    LOO-CV cross-check via Brent optimization.

    For each candidate λ, computes leave-one-month-out RMSE:
      - Hold out month t
      - Fit bounded ridge on remaining T-1 months
      - Predict held-out month and record squared error

    Uses data-adaptive search interval + coarse scan + Brent refinement.

    Args:
      V: (T_eval, n_inno) volume matrix
      delta: (T_eval,) mean portfolio lift
      beta_star: (n_inno,) shrinkage center
      vol_weights: (n_inno,) volume-adaptive weights
      r: portfolio-average rate (fallback center)

    Returns:
      (lambda_brent, info_dict)
    """
    from scipy.optimize import minimize_scalar, minimize

    T_eval, n_inno = V.shape
    VtV = V.T @ V
    diag_VtV = np.diag(VtV).copy()
    diag_VtV = np.where(diag_VtV > 0, diag_VtV, 1.0)

    BETA_FLOOR = 0.01
    bounds = [(BETA_FLOOR, 1.0)] * n_inno

    # Data-adaptive midpoint for search interval
    d_norm_sq = float(np.sum(delta**2))
    v_norm_sq = float(np.sum(V**2))
    log10_mid = np.log10(max(d_norm_sq / v_norm_sq, 1e-10))

    def _loo_rmse(log10_lam):
        """Compute LOO-CV RMSE for a given log10(lambda)."""
        lam = 10.0 ** log10_lam
        errors = []

        for t in range(T_eval):
            # Train on all months except t
            mask = np.ones(T_eval, dtype=bool)
            mask[t] = False
            V_train = V[mask]
            delta_train = delta[mask]

            # Recompute penalty on training fold
            VtV_train = V_train.T @ V_train
            diag_VtV_train = np.diag(VtV_train).copy()
            diag_VtV_train = np.where(diag_VtV_train > 0, diag_VtV_train, 1.0)
            Lambda_diag_train = lam * diag_VtV_train * vol_weights

            H_train = VtV_train + np.diag(Lambda_diag_train)
            center_vec_train = Lambda_diag_train * beta_star
            g_train = V_train.T @ delta_train + center_vec_train

            def _obj(beta):
                return 0.5 * beta @ H_train @ beta - g_train @ beta

            def _grad(beta):
                return H_train @ beta - g_train

            res = minimize(_obj, x0=beta_star.copy(), jac=_grad,
                           method='L-BFGS-B', bounds=bounds,
                           options={'maxiter': 200, 'ftol': 1e-12})
            beta_fit = res.x

            # Predict held-out month
            pred_t = float(V[t] @ beta_fit)
            errors.append((delta[t] - pred_t)**2)

        return float(np.sqrt(np.mean(errors)))

    # Coarse scan: 8 log-spaced points around midpoint ±3 decades
    coarse_grid = np.linspace(log10_mid - 3.0, log10_mid + 3.0, 8)
    coarse_rmse = np.array([_loo_rmse(lg) for lg in coarse_grid])
    best_coarse_idx = int(np.argmin(coarse_rmse))

    # Bracket around best coarse point
    lo = coarse_grid[max(best_coarse_idx - 1, 0)]
    hi = coarse_grid[min(best_coarse_idx + 1, len(coarse_grid) - 1)]

    # Brent refinement
    res = minimize_scalar(_loo_rmse, bounds=(lo, hi),
                          method='bounded',
                          options={'xatol': 0.01, 'maxiter': 50})

    lambda_brent = float(10.0 ** res.x)

    info = {
        'lambda_brent': lambda_brent,
        'log10_lambda': float(res.x),
        'loo_rmse': float(res.fun),
        'coarse_grid': coarse_grid,
        'coarse_rmse': coarse_rmse,
    }
    return lambda_brent, info


def compute_two_stage_allocation(result: dict,
                                  lambda_shrinkage: float = None) -> pd.DataFrame:
    """
    Two-Stage SKU-level incrementality allocation.

    Uses per-posterior-draw monthly portfolio lift from Stage 1
    (compute_incrementality) and allocates it across individual
    innovation SKUs via bounded, regularized regression.

    For each posterior draw m:
      min_{beta} ||Delta_t^(m) - V * beta||^2
                + lambda * sum_j d_j^2 * w_j * (beta_j - r)^2
      s.t. 0 <= beta_j <= 1

    Where:
      Delta_t^(m) = monthly portfolio lift for draw m        (T_eval,)
      V           = innovation SKU monthly volumes           (T_eval, n_inno)
      d_j^2       = ||V_j||^2 = diag(V'V)_j                 (column signal)
      w_j         = mean_vol / vol_j                         (volume-adaptive)
      r           = portfolio-average incrementality rate
      lambda      = dimensionless shrinkage strength (auto-selected via CV-based method)

    Args:
      result: dict from compute_incrementality() containing:
        - monthly_lift_samples: (T_eval, n_draw) per-draw portfolio lift
        - inno_monthly_vols: dict {sku_name: (T_eval,) observed volume}
        - portfolio: dict with pure_incr_hl, inno_gross_hl
        - n_draw: number of posterior draws
      lambda_shrinkage: ridge penalty strength. If None (default), selected
                        automatically via CV-based method.

    Returns:
      DataFrame with one row per innovation SKU containing beta estimates,
      allocated HL, uncertainty intervals, and diagnostics.
    """
    from scipy.optimize import minimize

    monthly_lift_samples = result['monthly_lift_samples']  # (T_eval, n_draw)
    inno_monthly_vols = result['inno_monthly_vols']        # {name: (T_eval,)}
    portfolio = result['portfolio']
    n_draw = result['n_draw']

    pure_incr = portfolio['pure_incr_hl']
    inno_gross = portfolio['inno_gross_hl']

    # Portfolio-average rate (shrinkage target)
    r = pure_incr / inno_gross if inno_gross > 0 else 0.0
    r = np.clip(r, 0.0, 1.0)

    # Build SKU-level volume matrix
    inno_names = sorted(inno_monthly_vols.keys())
    n_inno = len(inno_names)
    T_eval = monthly_lift_samples.shape[0]
    V = np.column_stack([inno_monthly_vols[name] for name in inno_names])
    total_inno_vols = np.array([inno_monthly_vols[name].sum() for name in inno_names])

    name_to_code = {v: k for k, v in INNOVATION_MAP.items()}

    logger.info(f"\n  Two-Stage Allocation: {n_inno} SKUs, "
                f"{T_eval} eval months, {n_draw} draws")
    logger.info(f"  Portfolio-average rate r = {r:.4f}")

    # -- CV-based lambda selection (primary) --
    if lambda_shrinkage is None:
        delta_mean_for_cv = monthly_lift_samples.mean(axis=1)  # (T_eval,)
        lambda_shrinkage, cv_diag = _cv_based_lambda(V, delta_mean_for_cv)
        logger.info(f"  CV-based lambda selection:")
        logger.info(f"    CV_temporal (vol-weighted): {cv_diag['cv_temporal']:.4f}")
        logger.info(f"    CV_cross (across SKUs):     {cv_diag['cv_cross']:.4f}")
        logger.info(f"    CV_eff:                     {cv_diag['cv_eff']:.4f}")
        logger.info(f"    Scale ratio (||δ||²/||V||²_F): {cv_diag['scale_ratio']:.6f}")
        logger.info(f"    Per-SKU temporal CV:")
        for j, name in enumerate(inno_names):
            logger.info(f"      {name:<40s}  CV={cv_diag['cv_per_sku'][j]:.4f}")
        logger.info(f"    Selected lambda = {lambda_shrinkage:.6f}")
    else:
        logger.info(f"  Lambda (user-specified): {lambda_shrinkage}")

    # -- Collinearity diagnostics --
    if n_inno > 1:
        corr_matrix = np.corrcoef(V.T)
        mask = ~np.eye(n_inno, dtype=bool)
        max_corr = float(np.abs(corr_matrix[mask]).max()) if mask.sum() > 0 else 0.0
    else:
        max_corr = 0.0

    s_vals = np.linalg.svd(V, compute_uv=False)
    cond_number = float(s_vals[0] / s_vals[-1]) if s_vals[-1] > 0 else np.inf

    logger.info(f"  Condition number: {cond_number:.1f}")
    logger.info(f"  Max pairwise |correlation|: {max_corr:.3f}")

    # -- Volume-adaptive shrinkage weights (SKU level) --
    mean_vol = total_inno_vols.mean()
    vol_weights = mean_vol / np.where(total_inno_vols > 0, total_inno_vols, 1.0)

    logger.info(f"  Volume-adaptive weights (mean_vol / vol_j):")
    for j, name in enumerate(inno_names):
        logger.info(f"    {name:<40s}  w = {vol_weights[j]:.4f}")

    # -- Per-draw bounded ridge (SKU level, raw space) --
    bounds = [(0.0, 1.0)] * n_inno
    beta_draws = np.zeros((n_draw, n_inno))

    VtV = V.T @ V
    diag_VtV = np.diag(VtV).copy()
    diag_VtV = np.where(diag_VtV > 0, diag_VtV, 1.0)
    Lambda_diag = lambda_shrinkage * diag_VtV * vol_weights
    H = VtV + np.diag(Lambda_diag)
    r_vec = Lambda_diag * r
    x0 = np.full(n_inno, r)

    logger.info(f"  Penalty fraction range: "
                f"[{lambda_shrinkage * vol_weights.min() / (1 + lambda_shrinkage * vol_weights.min()):.4f}, "
                f"{lambda_shrinkage * vol_weights.max() / (1 + lambda_shrinkage * vol_weights.max()):.4f}]")

    for m in range(n_draw):
        delta_m = monthly_lift_samples[:, m]
        g = V.T @ delta_m + r_vec

        def _objective(beta):
            return 0.5 * beta @ H @ beta - g @ beta

        def _gradient(beta):
            return H @ beta - g

        res = minimize(_objective, x0=x0.copy(), jac=_gradient,
                       method='L-BFGS-B', bounds=bounds,
                       options={'maxiter': 200, 'ftol': 1e-12})
        beta_draws[m] = res.x

    # -- Aggregate results --
    beta_median = np.median(beta_draws, axis=0)
    beta_mean = np.mean(beta_draws, axis=0)
    beta_p2_5 = np.percentile(beta_draws, 2.5, axis=0)
    beta_p97_5 = np.percentile(beta_draws, 97.5, axis=0)

    # Raw allocated draws: beta_j * total_vol_j per draw
    allocated_draws_raw = beta_draws * total_inno_vols[None, :]

    raw_mean = np.mean(allocated_draws_raw, axis=0)
    raw_median = np.median(allocated_draws_raw, axis=0)
    raw_p2_5 = np.percentile(allocated_draws_raw, 2.5, axis=0)
    raw_p97_5 = np.percentile(allocated_draws_raw, 97.5, axis=0)

    # Strict positivity floor
    eps_floor = 1e-6
    raw_mean = np.where(raw_mean > 0, raw_mean, eps_floor * total_inno_vols)

    # Budget rescale: match sum to pure_incr_hl
    raw_total = float(raw_mean.sum())
    budget_scale = pure_incr / raw_total if raw_total > 0 else 1.0

    allocated_mean = raw_mean * budget_scale
    allocated_median = raw_median * budget_scale
    allocated_p2_5 = raw_p2_5 * budget_scale
    allocated_p97_5 = raw_p97_5 * budget_scale

    total_allocated = float(allocated_mean.sum())

    at_lower = np.mean(beta_draws <= 0.005, axis=0)
    at_upper = np.mean(beta_draws >= 0.995, axis=0)

    rows = []
    for j, inno_name in enumerate(inno_names):
        code = name_to_code.get(inno_name, '')
        allocated_share = (allocated_mean[j] / pure_incr) if pure_incr != 0 else 0.0

        boundary_flag = ''
        if at_lower[j] > 0.8:
            boundary_flag = 'LOWER_BOUND'
        elif at_upper[j] > 0.8:
            boundary_flag = 'UPPER_BOUND'

        rows.append({
            'sku_name': inno_name,
            'innovation_code': code,
            'observed_vol_hl': float(total_inno_vols[j]),
            'beta_median': float(beta_median[j]),
            'beta_mean': float(beta_mean[j]),
            'beta_p2_5': float(beta_p2_5[j]),
            'beta_p97_5': float(beta_p97_5[j]),
            'allocated_hl_mean': float(allocated_mean[j]),
            'allocated_hl_median': float(allocated_median[j]),
            'allocated_hl_p2_5': float(allocated_p2_5[j]),
            'allocated_hl_p97_5': float(allocated_p97_5[j]),
            'allocation_share': float(allocated_share),
            'pct_draws_at_lower': float(at_lower[j]) * 100,
            'pct_draws_at_upper': float(at_upper[j]) * 100,
            'boundary_flag': boundary_flag,
        })

    alloc_df = pd.DataFrame(rows)

    # -- Summary logging --
    logger.info(f"\n  Two-Stage Allocation Results (lambda={lambda_shrinkage}):")
    logger.info(f"  {'SKU':<40s} {'beta':>8s} {'Alloc HL':>12s} {'Share':>8s}")
    logger.info(f"  {'-'*70}")
    for _, row in alloc_df.iterrows():
        logger.info(f"  {row['sku_name']:<40s} {row['beta_median']:>8.3f} "
                     f"{row['allocated_hl_mean']:>12,.0f} "
                     f"{row['allocation_share']:>7.1%}")
    logger.info(f"  {'TOTAL':<40s} {'':>8s} {total_allocated:>12,.0f} "
                f"{total_allocated/pure_incr if pure_incr else 0:>7.1%}")

    logger.info(f"\n  Diagnostics:")
    logger.info(f"    Condition number: {cond_number:.1f}")
    logger.info(f"    Max |corr|: {max_corr:.3f}")
    logger.info(f"    Shrinkage lambda: {lambda_shrinkage}")
    logger.info(f"    Portfolio rate r: {r:.4f}")
    logger.info(f"    Mean vol-adaptive weight: {vol_weights.mean():.4f} "
                f"(range: [{vol_weights.min():.4f}, {vol_weights.max():.4f}])")
    logger.info(f"    Raw total (pre-rescale): {raw_total:,.0f} HL")
    logger.info(f"    Budget scale factor: {budget_scale:.6f}")
    logger.info(f"    Total allocated: {total_allocated:,.0f} HL "
                f"(pure_incr: {pure_incr:,.0f} HL)")

    return alloc_df


# ══════════════════════════════════════════════════════════════════
# SAVE OUTPUTS
# ══════════════════════════════════════════════════════════════════

def save_incrementality_outputs(result: dict,
                                 allocation_df: pd.DataFrame = None,
                                 placebo_df: pd.DataFrame = None,
                                 output_dir: str = 'model_artifacts'):
    """Save all incrementality outputs."""
    os.makedirs(output_dir, exist_ok=True)

    result['sku_level'].to_csv(
        os.path.join(output_dir, 'sku_level_incrementality.csv'), index=False)

    with open(os.path.join(output_dir, 'portfolio_incrementality.json'), 'w') as f:
        json.dump(result['portfolio'], f, indent=2)

    if result.get('monthly_portfolio') is not None:
        result['monthly_portfolio'].to_csv(
            os.path.join(output_dir, 'monthly_portfolio.csv'), index=False)

    if result.get('monthly_detail') is not None:
        result['monthly_detail'].to_csv(
            os.path.join(output_dir, 'monthly_detail.csv'), index=False)

    if allocation_df is not None:
        allocation_df.to_csv(
            os.path.join(output_dir, 'two_stage_allocation.csv'), index=False)

    if placebo_df is not None:
        placebo_df.to_csv(
            os.path.join(output_dir, 'placebo_check.csv'), index=False)

    portfolio_csv = pd.DataFrame([result['portfolio']])
    portfolio_csv.to_csv(
        os.path.join(output_dir, 'portfolio_incrementality.csv'), index=False)

    logger.info(f"  All outputs saved to {output_dir}/")


# ══════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════

def run_incrementality_pipeline(filepath: str,
                                 trace_dir: str = 'model_artifacts/traces',
                                 output_dir: str = 'model_artifacts',
                                 eval_start: int = None,
                                 eval_end: int = None,
                                 run_placebo: bool = True,
                                 lambda_shrinkage: float = None):
    """Full incrementality analysis pipeline with two-stage SKU allocation.
    
    Stage 1: Portfolio-level lift from Bayesian counterfactual model.
    Stage 2: Bounded ridge allocation across innovation SKUs (budget-balanced).
              v7.3: CV-based lambda, per-draw fitting, volume-adaptive shrinkage,
              r-centered penalty (portfolio-average rate).
    """

    logger.info("=" * 70)
    logger.info("INCREMENTALITY ANALYSIS (v7.3 -- CV-Based Lambda, r-Centered Ridge)")
    logger.info("=" * 70)

    joint_data = prepare_joint_data(filepath)
    logger.info(f"  Loaded {joint_data['n_skus']} SKUs")

    placebo_df = None
    if run_placebo:
        logger.info("\n--- Placebo Check ---")
        placebo_df = run_placebo_check(joint_data, trace_dir=trace_dir)

    logger.info("\n--- Portfolio Incrementality ---")
    result = compute_incrementality(
        joint_data, trace_dir=trace_dir,
        eval_start=eval_start, eval_end=eval_end)

    logger.info("\n--- Two-Stage SKU Allocation (v7.3) ---")
    allocation_df = compute_two_stage_allocation(result, lambda_shrinkage=lambda_shrinkage)

    # Verify budget balance
    total_allocated = float(allocation_df['allocated_hl_mean'].sum())
    model_incr = result['portfolio']['pure_incr_hl']
    logger.info(f"  Budget balance check: allocated={total_allocated:,.0f} HL, "
                f"model_incr={model_incr:,.0f} HL, "
                f"diff={total_allocated - model_incr:,.1f} HL")

    save_incrementality_outputs(result, allocation_df, placebo_df, output_dir)

    logger.info("\n" + "=" * 70)
    logger.info("INCREMENTALITY ANALYSIS COMPLETE")
    logger.info("=" * 70)

    return result, allocation_df, placebo_df


if __name__ == '__main__':
    result, allocation_df, placebo_df = run_incrementality_pipeline(
        DATA_FILE,
        trace_dir='model_artifacts/traces',
        output_dir='model_artifacts',
        run_placebo=True,
    )
