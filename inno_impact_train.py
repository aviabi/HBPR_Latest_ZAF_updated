"""
InnoImpact Training Module — South Africa (ZAF) Beer Portfolio
================================================================
Joint Hierarchical Bayesian Model: SKU → Brand → Portfolio
Model version: v5 — restructured gammas (3 gammas, non-centered hierarchical)

Fits ONE PyMC model for ALL 27 SKUs simultaneously with partial pooling.

MODEL HIERARCHY:
  Portfolio level:
    mu_intercept_port, mu_slope_port, mu_beta_port[10]

  Brand level (9):
    intercept_brand, slope_brand, beta_brand[9, 10]
    beta_brand_feat[9, 1]  — brand_price_premium (2-level)
    beta_event[9, 5]       — event dummies (2-level)

  SKU level (27):
    intercept_sku, slope_sku, beta_sku[27, 10]
    beta_fourier_sku[27, 10] — seasonality (2-level: port→SKU)

  Innovation Gammas (   — softplus gamma_exist, unified gamma_cross, SKU-level gamma_own):
    gamma_own            — innovation SKU's own distribution effect (positive, per-inno-SKU, log-space)
    gamma_cross          — unified cross-innovation effect on inno SKUs (per-brand, tight prior)
    gamma_exist          — existing SKU's response to diff-brand innovation pressure (≤0, -SCALE*softplus)

  Likelihood:
    Innovation SKUs:
      mu[s,t] = base + gamma_own[sku]*own_dist + gamma_cross[brand]*(same_brand_cross + diff_brand_cross)
    Existing SKUs:
      mu[s,t] = base + gamma_exist[brand]*diff_brand_cross
    y[s,t] ~ StudentT(nu=5, mu[s,t], sigma_obs[s])
"""

import os
# Ensure g++ is on PATH BEFORE PyTensor import (it checks at import time)
_mingw = r"C:\mingw64\bin"
if os.path.isdir(_mingw) and _mingw not in os.environ.get("PATH", ""):
    os.environ["PATH"] = os.environ.get("PATH", "") + ";" + _mingw

# Redirect numba cache to a short path (OneDrive paths exceed Windows MAX_PATH)
os.environ.setdefault("NUMBA_CACHE_DIR", r"C:\temp\numba_cache")

import pymc as pm
import numpy as np
import pandas as pd
import arviz as az
import pytensor.tensor as pt
import json
import logging
import time
from contextlib import contextmanager

from inno_impact_preprocessing import (
    prepare_joint_data, save_preprocessing_state, fourier_features,
    INNOVATION_SKUS, INNOVATION_MAP, FOURIER_K, FOURIER_PERIOD,
    INNOVATION_CODES, N_INNOVATIONS, INNO_BRAND,
    SKU_CONTINUOUS_REGRESSORS, BRAND_CROSS_FEATURES,
    N_SKU_CONT, N_BRAND_FEAT, N_INNO_SIGNAL, N_DUMMY,
    N_REGRESSORS, N_CONT, X_COLS,
    DOWNWEIGHT_MONTHS, DOWNWEIGHT_MULTIPLIER, DATA_FILE,
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Check sampler backend availability: nutpie > numpyro (JAX) > PyMC default
try:
    import nutpie  # noqa: F401
    NUTPIE_AVAILABLE = True
    logger.info("nutpie sampler available")
except ImportError:
    NUTPIE_AVAILABLE = False

try:
    import numpyro  # noqa: F401
    import jax      # noqa: F401
    NUMPYRO_AVAILABLE = True
    logger.info(f"numpyro sampler available (JAX {jax.__version__})")
except ImportError:
    NUMPYRO_AVAILABLE = False

if not NUTPIE_AVAILABLE and not NUMPYRO_AVAILABLE:
    logger.warning("Neither nutpie nor numpyro/JAX available — using PyMC default NUTS")

MODEL_VERSION = "three-gamma-logspace-softplus-exist"


# ══════════════════════════════════════════════════════════════════
# PRIOR SPECIFICATION
# ══════════════════════════════════════════════════════════════════

REGRESSOR_PRIORS = {
    'sku_media_adstocked':               (0.0, 0.3),
    'log_price_smooth':                  (-0.2, 0.2),
    'price_per_litre_deviation':         (0.0, 0.15),
    'avgtemp':                           (0.0, 0.2),
    'prcp':                              (0.0, 0.2),
    'inflation_rate':                    (-0.1, 0.08),
    'unemployment_rate':                 (-0.1, 0.08),
    'log_relative_price_smooth':         (-0.2, 0.2),
    'temp_range':                        (0.0, 0.2),
    'log_volume_lag1':                   (0.35, 0.10),
}


# ══════════════════════════════════════════════════════════════════
# TIMING
# ══════════════════════════════════════════════════════════════════

@contextmanager
def timer(section_name, store_dict=None):
    start = time.perf_counter()
    yield
    elapsed = time.perf_counter() - start
    logger.info(f"  TIMER {section_name}: {elapsed:.1f}s ({elapsed/60:.1f}min)")
    if store_dict is not None:
        store_dict[section_name] = elapsed


# ══════════════════════════════════════════════════════════════════
# JOINT HIERARCHICAL MODEL
# ══════════════════════════════════════════════════════════════════

def fit_joint_model(joint_data: dict,
                    samples: int = 1000, tune: int = 1500,
                    target_accept: float = 0.95, chains: int = 2,
                    show_progress: bool = True) -> az.InferenceData:
    """
    Fit the joint hierarchical Bayesian model for all SKUs.
    Structured gammas (v5): gamma_own, gamma_cross (→same/diff), gamma_exist.
    All non-centered hierarchical, per-brand.
    """
    # Unpack dimensions
    n_skus = joint_data['n_skus']
    n_brands = joint_data['n_brands']
    max_T = joint_data['max_T']
    n_fourier = joint_data['n_fourier']

    # Unpack arrays
    all_y = joint_data['all_y']
    all_X_fourier = joint_data['all_X_fourier']
    obs_mask = joint_data['obs_mask']
    t_norm = joint_data['t_norm']
    brand_of_sku = joint_data['brand_of_sku']
    is_innovation_mask = joint_data['is_innovation_mask']

    # 3a: Build innovation-SKU index arrays
    inno_sku_indices = np.where(is_innovation_mask)[0]  # indices of innovation SKUs in full list
    n_inno_skus = len(inno_sku_indices)
    brand_of_inno_sku = brand_of_sku[inno_sku_indices]  # brand index for each innovation SKU

    # X sub-blocks
    X_sku_cont = joint_data['all_X_sku_cont']      # (n_skus, max_T, 13)
    X_brand_feat = joint_data['all_X_brand_feat']  # (n_skus, max_T, 1)
    X_inno = joint_data['all_X_inno']              # (n_skus, max_T, 1)
    X_dummy = joint_data['all_X_dummy']            # (n_skus, max_T, 5)

    global_y_mean = float(np.mean([
        all_y[s, obs_mask[s]].mean()
        for s in range(n_skus) if obs_mask[s].any()
    ]))

    logger.info(f"\n  Building joint model: {n_skus} SKUs, {n_brands} brands")
    logger.info(f"  max_T={max_T}, n_fourier={n_fourier}")
    logger.info(f"  X blocks: sku_cont={N_SKU_CONT}, brand_feat={N_BRAND_FEAT}, "
                f"inno_signal={N_INNO_SIGNAL}, dummy={N_DUMMY}")
    logger.info(f"  Global y mean: {global_y_mean:.3f}")
    logger.info(f"  Innovation SKUs: {int(is_innovation_mask.sum())}, "
                f"Existing: {int((~is_innovation_mask).sum())}")

    # Build prior arrays for SKU-level betas (Block 1)
    prior_mu_sku = np.array([REGRESSOR_PRIORS[r][0] for r in SKU_CONTINUOUS_REGRESSORS])
    prior_sig_sku = np.array([REGRESSOR_PRIORS[r][1] for r in SKU_CONTINUOUS_REGRESSORS])

    with pm.Model() as model:
        # ==========================================================
        # PORTFOLIO LEVEL — intercept, slope
        # ==========================================================

        mu_intercept_port = pm.Normal("mu_intercept_port", mu=global_y_mean, sigma=0.5)
        sigma_intercept_brand = pm.HalfNormal("sigma_intercept_brand", sigma=0.2)

        mu_slope_port = pm.Normal("mu_slope_port", mu=0, sigma=0.10)
        sigma_slope_brand = pm.HalfNormal("sigma_slope_brand", sigma=0.08)

        # ==========================================================
        # BLOCK 1: SKU-level betas — 3-Level Hierarchy (13 features)
        # Portfolio → Brand → SKU
        # ==========================================================

        mu_beta_port = pm.Normal("mu_beta_port", mu=prior_mu_sku,
                                 sigma=prior_sig_sku, shape=N_SKU_CONT)

        # Brand level
        sigma_beta_brand = pm.HalfNormal("sigma_beta_brand", sigma=0.10, shape=N_SKU_CONT)
        beta_brand_raw = pm.Normal("beta_brand_raw", 0, 1, shape=(n_brands, N_SKU_CONT))
        beta_brand = pm.Deterministic(
            "beta_brand",
            mu_beta_port[None, :] + sigma_beta_brand[None, :] * beta_brand_raw)

        # SKU level — per-feature sigma priors (tight for OOS regularization)
        # Features: media, price, ppl_dev, temp, prcp, infl, unemp, rel_price, temp_range, lag1
        sigma_beta_sku_prior = np.array([0.08, 0.08, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.10])
        sigma_beta_sku = pm.HalfNormal("sigma_beta_sku", sigma=sigma_beta_sku_prior, shape=N_SKU_CONT)
        beta_sku_raw = pm.Normal("beta_sku_raw", 0, 1, shape=(n_skus, N_SKU_CONT))
        beta_sku_unconstrained = beta_brand[brand_of_sku] + sigma_beta_sku[None, :] * beta_sku_raw

        # Constrain log_volume_lag1 (index 9) to (0, 0.97) via sigmoid
        # Economic rationale: AR persistence must be positive and < 1 for stationarity
        LAG1_IDX = 9  # log_volume_lag1 position in SKU_CONTINUOUS_REGRESSORS
        beta_sku_lag1_capped = 0.97 * pt.sigmoid(beta_sku_unconstrained[:, LAG1_IDX])
        beta_sku_constrained = pt.set_subtensor(
            beta_sku_unconstrained[:, LAG1_IDX], beta_sku_lag1_capped)
        beta_sku = pm.Deterministic("beta_sku", beta_sku_constrained)

        # ==========================================================
        # BRAND LEVEL — intercept, slope (non-centered)
        # ==========================================================

        intercept_brand_raw = pm.Normal("intercept_brand_raw", 0, 1, shape=n_brands)
        intercept_brand = pm.Deterministic(
            "intercept_brand",
            mu_intercept_port + sigma_intercept_brand * intercept_brand_raw)

        slope_brand_raw = pm.Normal("slope_brand_raw", 0, 1, shape=n_brands)
        slope_brand = pm.Deterministic(
            "slope_brand",
            mu_slope_port + sigma_slope_brand * slope_brand_raw)

        # ==========================================================
        # SKU LEVEL — intercept, slope (non-centered)
        # ==========================================================

        # 3b: Separate intercept variance for innovation vs existing SKUs
        sigma_intercept_sku_exist = pm.HalfNormal("sigma_intercept_sku_exist", sigma=0.15)
        sigma_intercept_sku_inno = pm.HalfNormal("sigma_intercept_sku_inno", sigma=0.15)
        is_inno_vec = pt.as_tensor_variable(is_innovation_mask.astype(float))  # (n_skus,)
        sigma_intercept_per_sku = pt.switch(is_inno_vec, sigma_intercept_sku_inno, sigma_intercept_sku_exist)

        sigma_slope_sku = pm.HalfNormal("sigma_slope_sku", sigma=0.012)

        intercept_sku_raw = pm.Normal("intercept_sku_raw", 0, 1, shape=n_skus)
        intercept_sku = pm.Deterministic(
            "intercept_sku",
            intercept_brand[brand_of_sku] + sigma_intercept_per_sku * intercept_sku_raw)

        slope_sku_raw = pm.Normal("slope_sku_raw", 0, 1, shape=n_skus)
        slope_sku = pm.Deterministic(
            "slope_sku",
            slope_brand[brand_of_sku] + sigma_slope_sku * slope_sku_raw)

        # ==========================================================
        # BLOCK 2: Brand-level feature — 2-Level Hierarchy (1 feature)
        # brand_price_premium: Portfolio → Brand (non-centered)
        # ==========================================================

        mu_beta_brand_feat = pm.Normal("mu_beta_brand_feat", mu=0.0, sigma=0.3,
                                       shape=N_BRAND_FEAT)
        sigma_beta_brand_feat = pm.HalfNormal("sigma_beta_brand_feat",
                                               sigma=0.15, shape=N_BRAND_FEAT)
        beta_brand_feat_raw = pm.Normal("beta_brand_feat_raw", 0, 1,
                                         shape=(n_brands, N_BRAND_FEAT))
        beta_brand_feat = pm.Deterministic(
            "beta_brand_feat",
            mu_beta_brand_feat[None, :] + sigma_beta_brand_feat[None, :] * beta_brand_feat_raw)

        # ==========================================================
        # FOURIER — 2-Level Hierarchy (Portfolio → SKU, non-centered)
        # Fixed sigma=0.03 to eliminate convergence bottleneck
        # ==========================================================

        mu_fourier_port = pm.Normal('mu_fourier_port', mu=0, sigma=0.15,
                                     shape=n_fourier)
        beta_fourier_raw = pm.Normal('beta_fourier_raw', 0, 1,
                                      shape=(n_skus, n_fourier))
        beta_fourier_sku = pm.Deterministic(
            'beta_fourier_sku',
            mu_fourier_port[None, :] + 0.03 * beta_fourier_raw)

        # ==========================================================
        # GAMMAS — Structured Innovation Interaction (v6: SKU-level gamma_own)
        # gamma_own_sku:     per-innovation-SKU with brand partial pooling (log-space)
        # gamma_cross:       shared parent → same/diff splits, per-brand, unconstrained
        # gamma_exist:       per-brand hierarchical, negative-constrained
        # ==========================================================

        # 3a: SKU-level gamma_own with brand partial pooling (log-space)
        # Portfolio level
        mu_log_gamma_own = pm.Normal("mu_log_gamma_own", mu=np.log(0.25), sigma=0.025)
        # Brand level (non-centered)
        sigma_log_gamma_own = pm.HalfNormal("sigma_log_gamma_own", sigma=0.05)
        log_gamma_own_raw = pm.Normal("log_gamma_own_raw", mu=0.0, sigma=1.0, shape=n_brands)
        log_gamma_own_brand = pm.Deterministic(
            "log_gamma_own_brand",
            mu_log_gamma_own + sigma_log_gamma_own * log_gamma_own_raw)
        # SKU level — partial pooling within brand (only for innovation SKUs)
        sigma_log_gamma_own_sku = pm.HalfNormal("sigma_log_gamma_own_sku", sigma=0.15)
        log_gamma_own_sku_raw = pm.Normal("log_gamma_own_sku_raw", mu=0.0, sigma=1.0, shape=n_inno_skus)
        gamma_own_sku = pm.Deterministic(
            "gamma_own_sku",
            pt.exp(log_gamma_own_brand[brand_of_inno_sku]
                   + sigma_log_gamma_own_sku * log_gamma_own_sku_raw))

        # Hierarchical gamma_cross: unified (ch1+ch2), slightly wider prior
        mu_gamma_cross = pm.Normal("mu_gamma_cross", mu=0.0, sigma=0.025)
        sigma_gamma_cross = pm.HalfNormal("sigma_gamma_cross", sigma=0.018)
        gamma_cross_raw = pm.Normal("gamma_cross_raw", mu=0.0, sigma=1.0, shape=n_brands)
        gamma_cross_brand = pm.Deterministic(
            "gamma_cross_brand",
            mu_gamma_cross + sigma_gamma_cross * gamma_cross_raw)

        # Hierarchical gamma_exist: portfolio → brand (≤0 via −softplus)
        # Softplus ensures non-negative before negation; priors calibrated so
        # softplus(-8.0) ≈ 0.00034 → gamma_exist ≈ -0.00034
        mu_gamma_exist_raw = pm.Normal("mu_gamma_exist_raw", mu=-8.0, sigma=0.3)
        sigma_gamma_exist_raw = pm.HalfNormal("sigma_gamma_exist_raw", sigma=0.3)
        gamma_exist_raw = pm.Normal("gamma_exist_raw", mu=0.0, sigma=1.0, shape=n_brands)
        gamma_exist_brand = pm.Deterministic(
            "gamma_exist_brand",
            -pt.softplus(
                mu_gamma_exist_raw + sigma_gamma_exist_raw * gamma_exist_raw))

        # ==========================================================
        # EVENT DUMMIES — 2-Level Hierarchy (Portfolio → Brand)
        # 5 events: festive (Dec), covid (lockdown), sa_ban (alcohol bans),
        #           post_covid (post-lockdown rebound),
        #           post_ban (rebound after alcohol bans)
        # Informative priors: positive for volume-boosting events,
        #                     negative for volume-suppressing events
        # ==========================================================

        mu_beta_event = pm.Normal('mu_beta_event',
                                   mu=np.array([0.2, -0.5, -0.5, 0.2, 0.2]),
                                   sigma=np.array([0.10, 0.15, 0.15, 0.10, 0.10]),
                                   shape=N_DUMMY)
        sigma_beta_event = pm.HalfNormal('sigma_beta_event', sigma=0.10, shape=N_DUMMY)
        beta_event_raw = pm.Normal('beta_event_raw', 0, 1,
                                    shape=(n_brands, N_DUMMY))
        beta_event = pm.Deterministic(
            'beta_event',
            mu_beta_event[None, :] + sigma_beta_event[None, :] * beta_event_raw)

        # ==========================================================
        # MEAN FUNCTION
        # ==========================================================

        # Trend: single linear slope (n_skus, max_T)
        trend = (intercept_sku[:, None]
                 + slope_sku[:, None] * pt.as_tensor_variable(t_norm))

        # Fourier: (n_skus, max_T)
        fourier_contrib = pt.sum(
            beta_fourier_sku[:, None, :] * pt.as_tensor_variable(all_X_fourier),
            axis=-1)

        # Block 1: SKU-level continuous betas (13)
        cont_contrib = pt.sum(
            beta_sku[:, None, :] * pt.as_tensor_variable(X_sku_cont),
            axis=-1)

        # Block 2: Brand-level feature (brand_price_premium)
        beta_brand_per_sku = beta_brand_feat[brand_of_sku, :]  # (n_skus, 1)
        brand_feat_contrib = pt.sum(
            pt.as_tensor_variable(X_brand_feat) * beta_brand_per_sku[:, None, :],
            axis=-1)

        # Innovation signal contribution (structured 3-channel interaction)
        # Channel 0: own_dist, Channel 1: same_brand_cross, Channel 2: diff_brand_cross
        is_inno = pt.as_tensor_variable(is_innovation_mask)[:, None]  # (n_skus, 1)
        X_ch0 = pt.as_tensor_variable(X_inno[:, :, 0])  # (n_skus, max_T)
        X_ch1 = pt.as_tensor_variable(X_inno[:, :, 1])  # (n_skus, max_T)
        X_ch2 = pt.as_tensor_variable(X_inno[:, :, 2])  # (n_skus, max_T)

        # 3a: gamma_own is per-innovation-SKU; build full-size array for switch
        gamma_own_full = pt.zeros(n_skus)
        gamma_own_full = pt.set_subtensor(gamma_own_full[inno_sku_indices], gamma_own_sku)

        # gamma_cross is unified per-brand: index by brand_of_sku
        gamma_cross_per_sku = gamma_cross_brand[brand_of_sku]  # (n_skus,)

        # gamma_exist is per-brand: index by brand_of_sku
        gamma_exist_per_sku = gamma_exist_brand[brand_of_sku]  # (n_skus,)

        # Innovation SKUs: gamma_own_sku*ch0 + gamma_cross[brand]*(ch1 + ch2)
        # Existing SKUs: gamma_exist[brand]*ch2  (only total innovation pressure)
        inno_contrib = (
            pt.switch(is_inno, gamma_own_full[:, None], 0.0) * X_ch0
            + pt.switch(is_inno, gamma_cross_per_sku[:, None], 0.0) * (X_ch1 + X_ch2)
            + pt.switch(is_inno, 0.0, gamma_exist_per_sku[:, None]) * X_ch2
        )  # (n_skus, max_T)

        # Dummies (brand-level)
        beta_event_per_sku = beta_event[brand_of_sku, :]  # (n_skus, N_DUMMY)
        dummy_contrib = pt.sum(
            pt.as_tensor_variable(X_dummy) * beta_event_per_sku[:, None, :],
            axis=-1)

        # Full mean: (n_skus, max_T)
        mu_full = (trend + fourier_contrib + cont_contrib
                   + brand_feat_contrib + inno_contrib + dummy_contrib)

        # ==========================================================
        # LIKELIHOOD (only observed cells)
        # ==========================================================

        obs_rows, obs_cols = np.where(obs_mask)
        y_observed = all_y[obs_rows, obs_cols]
        mu_observed = mu_full[obs_rows, obs_cols]

        # Hierarchical sigma_obs: portfolio → SKU (partial pooling)
        mu_sigma_port = pm.HalfNormal("mu_sigma_port", sigma=0.3)
        sigma_sigma_sku = pm.HalfNormal("sigma_sigma_sku", sigma=0.1)
        sigma_obs_raw = pm.HalfNormal("sigma_obs_raw", sigma=1.0, shape=n_skus)
        sigma_obs = pm.Deterministic("sigma_obs",
                                      mu_sigma_port + sigma_sigma_sku * sigma_obs_raw)
        sigma_obs_vec = sigma_obs[obs_rows]

        # Likelihood downweighting: inflate sigma for COVID/recovery window
        # Reduces influence of disrupted months on slope & gamma estimation
        year_months_matrix = joint_data['year_months_matrix']
        obs_year_months = year_months_matrix[obs_rows, obs_cols]
        downweight_mask = np.isin(obs_year_months, list(DOWNWEIGHT_MONTHS))
        sigma_multiplier = np.where(downweight_mask, DOWNWEIGHT_MULTIPLIER, 1.0)
        n_downweighted = int(downweight_mask.sum())
        logger.info(f"  Likelihood downweighting: {n_downweighted}/{len(obs_year_months)} "
                    f"obs inflated by {DOWNWEIGHT_MULTIPLIER}x "
                    f"(months {min(DOWNWEIGHT_MONTHS)}–{max(DOWNWEIGHT_MONTHS)})")
        sigma_obs_vec = sigma_obs_vec * pt.as_tensor_variable(sigma_multiplier)

        # Fixed nu=5 for Student-T (heavy tails without sampling cost)
        nu_val = 5.0
        y_obs = pm.StudentT("y_obs", nu=nu_val, mu=mu_observed,
                             sigma=sigma_obs_vec, observed=y_observed)

    logger.info(f"  Model built. Observed data points: {len(y_observed)}")

    # ==========================================================
    # NUTS SAMPLING
    # ==========================================================
    logger.info(f"  Starting NUTS sampling: {samples} draws, {tune} tune, {chains} chains")

    with model:
        sampler_kwargs = dict(
            draws=samples, tune=tune, target_accept=target_accept,
            chains=chains, random_seed=42,
            progressbar=show_progress,
        )
        if NUTPIE_AVAILABLE:
            sampler_kwargs['nuts_sampler'] = 'nutpie'
            logger.info("  Sampler backend: nutpie")
        elif NUMPYRO_AVAILABLE:
            sampler_kwargs['nuts_sampler'] = 'numpyro'
            logger.info("  Sampler backend: numpyro (JAX)")
        else:
            sampler_kwargs['init'] = 'jitter+adapt_diag'
            logger.info("  Sampler backend: PyMC default NUTS")

        idata = pm.sample(**sampler_kwargs)

    return idata


# ══════════════════════════════════════════════════════════════════
# DIAGNOSTICS
# ══════════════════════════════════════════════════════════════════

def check_joint_diagnostics(idata) -> dict:
    """Check MCMC diagnostics for the joint model."""
    var_names = [
        "mu_intercept_port", "mu_slope_port", "mu_beta_port",
        "sigma_intercept_brand", "sigma_slope_brand",
        "sigma_beta_brand",
        "intercept_brand", "slope_brand",
        "sigma_beta_sku",
        "beta_brand", "beta_sku",
        "sigma_intercept_sku_exist", "sigma_intercept_sku_inno",
        "intercept_sku", "slope_sku",
        "mu_beta_brand_feat", "beta_brand_feat",
        "mu_fourier_port", "beta_fourier_sku",
        "mu_beta_event", "sigma_beta_event", "beta_event",
        "mu_log_gamma_own", "sigma_log_gamma_own", "log_gamma_own_brand",
        "sigma_log_gamma_own_sku", "gamma_own_sku",
        "mu_gamma_cross", "sigma_gamma_cross",
        "gamma_cross_brand",
        "mu_gamma_exist_raw", "sigma_gamma_exist_raw", "gamma_exist_brand",
        "mu_sigma_port", "sigma_sigma_sku", "sigma_obs",
    ]

    available_vars = [v for v in var_names if v in idata.posterior.data_vars]
    summary = az.summary(idata, var_names=available_vars)

    max_rhat = summary['r_hat'].max()
    min_ess = summary['ess_bulk'].min()
    divergences = idata.sample_stats['diverging'].sum().item()

    status = "PASS" if (max_rhat < 1.05 and min_ess > 400 and divergences == 0) else "WARN"

    logger.info(f"\n  Joint Model Diagnostics:")
    logger.info(f"    [{status}] R-hat max={max_rhat:.3f}, ESS min={min_ess:.0f}, "
                f"divergences={divergences}")

    return {
        'max_rhat': float(max_rhat),
        'min_ess': float(min_ess),
        'divergences': int(divergences),
        'status': status,
        'summary': summary,
    }


# ══════════════════════════════════════════════════════════════════
# IN-SAMPLE METRICS
# ══════════════════════════════════════════════════════════════════

def compute_joint_insample_metrics(idata, joint_data) -> pd.DataFrame:
    """Compute per-SKU in-sample fit metrics from the joint model."""
    posterior = idata.posterior
    sku_list = joint_data['sku_list']
    sku_data_all = joint_data['sku_data']
    n_skus = joint_data['n_skus']
    brand_of_sku = joint_data['brand_of_sku']
    is_innovation_mask = joint_data['is_innovation_mask']

    # Extract posterior means
    intercept_sku_vals = posterior["intercept_sku"].mean(dim=("chain", "draw")).values
    slope_sku_vals = posterior["slope_sku"].mean(dim=("chain", "draw")).values
    beta_sku_vals = posterior["beta_sku"].mean(dim=("chain", "draw")).values
    beta_fourier_vals = posterior["beta_fourier_sku"].mean(dim=("chain", "draw")).values
    beta_brand_feat_vals = posterior["beta_brand_feat"].mean(dim=("chain", "draw")).values
    beta_event_vals = posterior["beta_event"].mean(dim=("chain", "draw")).values
    gamma_own_sku_vals = posterior["gamma_own_sku"].mean(dim=("chain", "draw")).values  # (n_inno_skus,)
    gamma_cross_vals = posterior["gamma_cross_brand"].mean(dim=("chain", "draw")).values  # (n_brands,)
    gamma_exist_brand_vals = posterior["gamma_exist_brand"].mean(dim=("chain", "draw")).values  # (n_brands,)

    # Map innovation SKU local index
    inno_sku_indices = np.where(is_innovation_mask)[0]
    inno_local_map = {g: i for i, g in enumerate(inno_sku_indices)}  # global_idx → local_idx

    metrics = []
    for s, sku_name in enumerate(sku_list):
        sd = sku_data_all[sku_name]
        T_s = sd['n_obs']
        t_norm_s = sd['t_norm']

        X = sd['X']
        X_sku_cont = X[:, :N_SKU_CONT]
        X_brand_f = X[:, N_SKU_CONT:N_SKU_CONT + N_BRAND_FEAT]
        X_inno_sig = X[:, N_SKU_CONT + N_BRAND_FEAT:N_SKU_CONT + N_BRAND_FEAT + N_INNO_SIGNAL]  # (T, 3)
        X_dum = X[:, N_SKU_CONT + N_BRAND_FEAT + N_INNO_SIGNAL:]

        b_idx = brand_of_sku[s]
        if is_innovation_mask[s]:
            inno_local_idx = inno_local_map[s]
            inno_effect = (gamma_own_sku_vals[inno_local_idx] * X_inno_sig[:, 0]
                          + gamma_cross_vals[b_idx] * (X_inno_sig[:, 1] + X_inno_sig[:, 2]))
        else:
            inno_effect = gamma_exist_brand_vals[b_idx] * X_inno_sig[:, 2]

        pred = (intercept_sku_vals[s] + slope_sku_vals[s] * t_norm_s
                + sd['X_fourier'] @ beta_fourier_vals[s]
                + X_sku_cont @ beta_sku_vals[s]
                + X_brand_f @ beta_brand_feat_vals[b_idx]
                + inno_effect
                + X_dum @ beta_event_vals[b_idx])

        y_true = np.exp(sd['y']) - 1
        y_pred = np.clip(np.exp(pred) - 1, 0, None)

        mask = y_true > 0
        if mask.sum() > 0:
            sku_mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
            sku_wmape = np.sum(np.abs(y_true[mask] - y_pred[mask])) / np.sum(y_true[mask]) * 100
        else:
            sku_mape = sku_wmape = np.nan
        sku_rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))

        metrics.append({
            'sku_name': sku_name,
            'mape': sku_mape,
            'wmape': sku_wmape,
            'rmse': sku_rmse,
            'is_innovation': sd['is_innovation'],
            'n_obs': T_s,
        })

    return pd.DataFrame(metrics)


# ══════════════════════════════════════════════════════════════════
# SAVE ARTIFACTS
# ══════════════════════════════════════════════════════════════════

def save_joint_trace(idata, output_dir: str = 'model_artifacts'):
    """Save the joint model trace as a single NetCDF file."""
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, 'joint_model_trace.nc')
    az.to_netcdf(idata, filepath)
    logger.info(f"  Saved joint trace: {filepath}")
    return filepath


def save_per_sku_traces_from_joint(idata, joint_data,
                                    output_dir: str = 'model_artifacts/traces'):
    """
    Extract per-SKU parameter slices from the joint trace and save
    individual NetCDF files for the incrementality module.
    """
    os.makedirs(output_dir, exist_ok=True)
    import xarray as xr

    posterior = idata.posterior
    sku_list = joint_data['sku_list']
    n_skus = joint_data['n_skus']
    brand_of_sku = joint_data['brand_of_sku']
    is_innovation_mask = joint_data['is_innovation_mask']

    # Extract joint arrays
    intercept_all = posterior["intercept_sku"]
    slope_all = posterior["slope_sku"]
    beta_sku_all = posterior["beta_sku"]
    beta_fourier_all = posterior["beta_fourier_sku"]
    beta_brand_feat_all = posterior["beta_brand_feat"]
    beta_event_all = posterior["beta_event"]
    gamma_own_sku_all = posterior["gamma_own_sku"]  # (chain, draw, n_inno_skus)
    gamma_cross_brand_all = posterior["gamma_cross_brand"]
    gamma_exist_brand_all = posterior["gamma_exist_brand"]
    sigma_obs_all = posterior["sigma_obs"]

    # Build innovation local index map
    inno_sku_indices = np.where(is_innovation_mask)[0]
    inno_local_map = {int(g): i for i, g in enumerate(inno_sku_indices)}

    # Find dimension names dynamically
    def _find_dim(var, exclude=('chain', 'draw')):
        return [d for d in var.dims if d not in exclude]

    intercept_dims = _find_dim(intercept_all)
    slope_dims = _find_dim(slope_all)
    fourier_dims = _find_dim(beta_fourier_all)
    beta_sku_dims = _find_dim(beta_sku_all)
    brand_feat_dims = _find_dim(beta_brand_feat_all)
    event_dims = _find_dim(beta_event_all)
    gamma_own_sku_dims = _find_dim(gamma_own_sku_all)
    gamma_cross_brand_dims = _find_dim(gamma_cross_brand_all)
    gamma_exist_brand_dims = _find_dim(gamma_exist_brand_all)
    sigma_dims = _find_dim(sigma_obs_all)

    for s, sku_name in enumerate(sku_list):
        b_idx = int(brand_of_sku[s])
        is_inno = bool(is_innovation_mask[s])

        ds_dict = {
            'intercept': intercept_all.isel({intercept_dims[0]: s}),
            'slope': slope_all.isel({slope_dims[0]: s}),
            'beta_fourier': beta_fourier_all.isel({fourier_dims[0]: s}),
            'beta_cont': beta_sku_all.isel({beta_sku_dims[0]: s}),
            'beta_brand_feat': beta_brand_feat_all.isel({brand_feat_dims[0]: b_idx}),
            'beta_event': beta_event_all.isel({event_dims[0]: b_idx}),
            'gamma_own': gamma_own_sku_all.isel({gamma_own_sku_dims[0]: inno_local_map[s]}) if is_inno else gamma_own_sku_all.isel({gamma_own_sku_dims[0]: 0}) * 0,
            'gamma_cross': gamma_cross_brand_all.isel({gamma_cross_brand_dims[0]: b_idx}),
            'gamma_exist': gamma_exist_brand_all.isel({gamma_exist_brand_dims[0]: b_idx}),
            'sigma_obs': sigma_obs_all.isel({sigma_dims[0]: s}),
        }

        ds = xr.Dataset(ds_dict)
        ds.attrs['is_innovation'] = int(is_inno)
        ds.attrs['brand_index'] = b_idx
        sku_idata = az.InferenceData(posterior=ds)

        safe_name = sku_name.replace(' ', '_').replace("'", "")
        filepath = os.path.join(output_dir, f"{safe_name}_trace.nc")
        az.to_netcdf(sku_idata, filepath)

    logger.info(f"  Saved {n_skus} per-SKU traces to {output_dir}/")


# ══════════════════════════════════════════════════════════════════
# MAIN TRAINING ORCHESTRATION
# ══════════════════════════════════════════════════════════════════

def train_joint_model(filepath: str,
                      samples: int = 1000, tune: int = 1500,
                      target_accept: float = 0.95, chains: int = 2,
                      output_dir: str = 'model_artifacts'):
    """Full training pipeline for the joint hierarchical model."""
    global_start = time.perf_counter()
    timing_log = {}

    logger.info("=" * 70)
    logger.info("JOINT HIERARCHICAL MODEL TRAINING — South Africa Beer Portfolio")
    logger.info("=" * 70)
    logger.info(f"  Model version:  {MODEL_VERSION}")
    logger.info(f"  Nutpie:         {'ENABLED' if NUTPIE_AVAILABLE else 'DISABLED'}")
    logger.info(f"  Numpyro (JAX):  {'ENABLED' if NUMPYRO_AVAILABLE else 'DISABLED'}")
    logger.info(f"  Innovations:    {N_INNOVATIONS} ({', '.join(INNOVATION_CODES)})")
    logger.info(f"  Regressors:     {N_REGRESSORS} (SKU:{N_SKU_CONT}, Brand:{N_BRAND_FEAT}, "
                f"Inno:{N_INNO_SIGNAL}, Dummy:{N_DUMMY})")
    logger.info(f"  Gammas:         gamma_own_sku[log-space], gamma_cross[unified], gamma_exist[softplus]")
    logger.info(f"  MCMC:           {samples} draws, {tune} tune, {chains} chains")
    logger.info("=" * 70)

    # -- Preprocess --
    with timer("Preprocessing", timing_log):
        joint_data = prepare_joint_data(filepath)
        logger.info(f"  Loaded: {joint_data['n_skus']} SKUs, "
                     f"{joint_data['n_brands']} brands")
        logger.info(f"  max_T: {joint_data['max_T']}, "
                     f"regressors: {joint_data['n_regressors']}")

    # -- Save preprocessing --
    with timer("Saving Preprocessing", timing_log):
        save_preprocessing_state(
            joint_data['scaling_stats'], joint_data['sku_list'],
            joint_data['existing_skus'], joint_data['innovation_skus'],
            output_dir=output_dir
        )

    # -- Save model config --
    config = {
        'model_version': MODEL_VERSION,
        'n_innovations': N_INNOVATIONS,
        'innovation_codes': INNOVATION_CODES,
        'innovation_map': INNOVATION_MAP,
        'hierarchy': 'SKU → Brand → Portfolio',
        'n_brands': joint_data['n_brands'],
        'n_skus': joint_data['n_skus'],
        'brand_list': joint_data['brand_list'],
        'n_regressors': N_REGRESSORS,
        'gamma_structure': '(gamma_own_sku[log-space,per-inno-SKU], gamma_cross_brand[unified,tight], gamma_exist_brand[-SCALE*softplus])',
    }
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, 'model_config.json'), 'w') as f:
        json.dump(config, f, indent=2)

    # -- Fit model --
    with timer("Joint Model Fitting", timing_log):
        idata = fit_joint_model(
            joint_data,
            samples=samples, tune=tune,
            target_accept=target_accept, chains=chains,
        )

    # -- Diagnostics --
    with timer("Diagnostics", timing_log):
        diag = check_joint_diagnostics(idata)

    # -- In-sample metrics --
    with timer("In-sample Metrics", timing_log):
        metrics_df = compute_joint_insample_metrics(idata, joint_data)
        logger.info(f"\n  Per-SKU metrics summary:")
        logger.info(f"    Mean MAPE:  {metrics_df['mape'].mean():.1f}%")
        logger.info(f"    Mean WMAPE: {metrics_df['wmape'].mean():.1f}%")
        logger.info(f"    Mean RMSE:  {metrics_df['rmse'].mean():.0f}")

    # -- Save traces --
    with timer("Saving Traces", timing_log):
        save_joint_trace(idata, output_dir=output_dir)
        traces_dir = os.path.join(output_dir, 'traces')
        save_per_sku_traces_from_joint(idata, joint_data, output_dir=traces_dir)

    # -- Save diagnostics & metrics --
    with timer("Saving Results", timing_log):
        diag_df = pd.DataFrame([{
            'metric': 'joint_model',
            'max_rhat': diag['max_rhat'],
            'min_ess': diag['min_ess'],
            'divergences': diag['divergences'],
            'status': diag['status'],
        }])
        diag_df.to_csv(os.path.join(output_dir, 'diagnostics_summary.csv'), index=False)
        metrics_df.to_csv(os.path.join(output_dir, 'train_metrics_summary.csv'), index=False)

    # -- Print gamma summary --
    mu_log_gamma_own_post = float(idata.posterior["mu_log_gamma_own"].mean().values)
    gamma_own_sku_post = idata.posterior["gamma_own_sku"].mean(dim=("chain", "draw")).values
    gamma_cross_post = idata.posterior["gamma_cross_brand"].mean(dim=("chain", "draw")).values
    gamma_exist_brand_post = idata.posterior["gamma_exist_brand"].mean(dim=("chain", "draw")).values
    logger.info(f"\n  Gamma posterior means:")
    logger.info(f"    mu_log_gamma_own:  {mu_log_gamma_own_post:.5f} (exp={np.exp(mu_log_gamma_own_post):.4f})")
    inno_sku_indices_log = np.where(joint_data['is_innovation_mask'])[0]
    for i, g_idx in enumerate(inno_sku_indices_log):
        logger.info(f"    gamma_own_sku[{joint_data['sku_list'][g_idx]}]: {gamma_own_sku_post[i]:.5f}")
    logger.info(f"    gamma_cross (per-brand, unified):")
    for b_idx, brand_name in enumerate(joint_data['brand_list']):
        logger.info(f"      [{brand_name}]: {gamma_cross_post[b_idx]:.5f}")
    logger.info(f"    gamma_exist (per-brand):")
    for b_idx, brand_name in enumerate(joint_data['brand_list']):
        logger.info(f"      [{brand_name}]: {gamma_exist_brand_post[b_idx]:.5f}")

    # -- Timing --
    global_elapsed = time.perf_counter() - global_start
    logger.info("\n" + "=" * 63)
    logger.info("                   TRAINING TIMING SUMMARY                    ")
    logger.info("=" * 63)
    for section, elapsed in timing_log.items():
        logger.info(f"  {section:<50} {elapsed:>7.1f}s ({elapsed/60:>5.1f}min)")
    logger.info("-" * 63)
    logger.info(f"  {'TOTAL EXECUTION TIME':<50} {global_elapsed:>7.1f}s ({global_elapsed/60:>5.1f}min)")
    logger.info("=" * 63)

    logger.info("\n  TRAINING COMPLETE")

    return idata, joint_data, metrics_df


if __name__ == '__main__':
    idata, joint_data, metrics = train_joint_model(
        DATA_FILE,
        samples=3000,
        tune=3000,
        target_accept=0.95,
        chains=4,
        output_dir='model_artifacts',
    )
    print("\n" + "=" * 60)
    print("Training Metrics Summary:")
    print("=" * 60)
    print(metrics.to_string(index=False))
