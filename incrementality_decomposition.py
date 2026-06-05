"""
Incrementality Decomposition — Competitive Steal vs Category Growth
====================================================================
Post-processing script that decomposes portfolio-level pure incrementality
into two components:

  Pure Incrementality = Competitive Steal + Category Growth

Methodology:
  Step 1: Auto-classify each innovation SKU by comparing against existing
          portfolio → assign prior steal weights:
            - Brand entry       → 70% steal / 30% growth
            - Sub-brand entry   → 30% steal / 70% growth
            - Format extension  → 90% steal / 10% growth
            - Size extension    → 90% steal / 10% growth

  Step 2: Portfolio-level split — classification weights DRIVE the split,
          organic growth acts as a CEILING:
            raw_growth = Σ incr_i × (1 - steal_w_i)
            category_growth = min(raw_growth, max(0, organic_growth))
            competitive_steal = pure_incr - category_growth

          Organic growth = CF_final_year - CF_penultimate_year (CF-CF)
          where CF = counterfactual volumes from model re-run with
          innovation signals zeroed.

  Step 3: SKU-level constrained distribution preserving:
            Σ competitive_steal_sku = portfolio competitive steal
            Σ category_growth_sku   = portfolio category growth
            steal_i + growth_i = allocated_i (per SKU)

  Step 4: Monthly decomposition using identical methodology per month.

Inputs (read-only from model_artifacts/):
  - portfolio_incrementality.json
  - two_stage_allocation.csv
  - sku_level_incrementality.csv
  - monthly_detail.csv
  - traces/ (per-SKU posterior NetCDF files for CF re-run)

External input:
  - brazil_beer_model_template.csv (raw data for preprocessing)

Outputs:
  - model_artifacts/incrementality_decomposition.csv
  - model_artifacts/monthly_incrementality_decomposition.csv
  - model_artifacts/incrementality_decomposition.json
"""

import json
import logging
import os
import re

import numpy as np
import pandas as pd

from inno_impact_preprocessing import prepare_joint_data
from inno_impact_incrementality import (
    load_trace, extract_posterior_arrays, predict_sku
)

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Default paths
DATA_FILE = 'zaf_beer_model_template.csv'
ARTIFACTS_DIR = 'model_artifacts'

# Known formats and known sub-brand tokens
KNOWN_FORMATS = {'can', 'rgb', 'nrb'}

# Innovation type → competitive steal prior weight
TYPE_STEAL_WEIGHTS = {
    'brand_entry':    0.70,
    'subbrand_entry': 0.30,
    'format_ext':     0.90,
    'size_ext':       0.90,
}


# ═════════════════════════════════════════════════════════════════
# DATE HELPERS
# ═════════════════════════════════════════════════════════════════

def ym_offset(ym: int, months: int) -> int:
    """Offset a year_month integer by months."""
    y, m = divmod(ym, 100)
    total = y * 12 + (m - 1) + months
    return (total // 12) * 100 + (total % 12) + 1


def derive_windows(year_months):
    """
    Derive final-year and penultimate-year windows from data.

    Returns (final_start, final_end, penult_start, penult_end).
    """
    eval_end = int(np.max(year_months))
    eval_start = ym_offset(eval_end, -11)
    penult_end = ym_offset(eval_start, -1)
    penult_start = ym_offset(penult_end, -11)
    return eval_start, eval_end, penult_start, penult_end


# ═════════════════════════════════════════════════════════════════
# SKU NAME PARSING
# ═════════════════════════════════════════════════════════════════

def parse_sku_name(sku_name: str) -> dict:
    """
    Parse an SKU name into brand, sub_brand, format, size.

    Pattern: "brand [sub_brand] format size"
    Examples:
      "stella artois pure gold can 269" → brand=stella artois, sub_brand=pure gold, fmt=can, size=269
      "budweiser rgb 300"               → brand=budweiser, sub_brand=None, fmt=rgb, size=300
      "brahma chopp can 269"            → brand=brahma, sub_brand=chopp, fmt=can, size=269
    """
    tokens = sku_name.strip().lower().split()
    size = tokens[-1]
    fmt = tokens[-2]

    # Everything before format+size is brand + potential sub-brand
    prefix_tokens = tokens[:-2]

    # Find where the known brand ends and sub-brand begins.
    # Strategy: try progressively longer prefixes as brand, check if
    # a sub-brand token remains. Known brands are identified by checking
    # which prefix is a known brand from the existing SKU set.
    # For standalone parsing, we return the full prefix and let the
    # classifier split brand vs sub-brand using the existing SKU catalog.
    return {
        'full_prefix': ' '.join(prefix_tokens),
        'format': fmt,
        'size': size,
        'raw': sku_name,
    }


def identify_brand_subbrand(sku_name: str, all_brand_prefixes: set) -> tuple:
    """
    Split an SKU's prefix into (brand, sub_brand) using the catalog of
    known brand prefixes from existing SKUs.

    Returns (brand, sub_brand) where sub_brand may be None.
    """
    parsed = parse_sku_name(sku_name)
    prefix = parsed['full_prefix']
    prefix_tokens = prefix.split()

    # Try longest prefix first (greedy match against known brands)
    best_brand = None
    best_len = 0
    for n in range(1, len(prefix_tokens) + 1):
        candidate = ' '.join(prefix_tokens[:n])
        if candidate in all_brand_prefixes:
            if n > best_len:
                best_brand = candidate
                best_len = n

    if best_brand is None:
        # Fallback: entire prefix is the brand, no sub-brand
        return prefix, None

    remaining = prefix_tokens[best_len:]
    sub_brand = ' '.join(remaining) if remaining else None
    return best_brand, sub_brand


# ═════════════════════════════════════════════════════════════════
# AUTO-CLASSIFICATION
# ═════════════════════════════════════════════════════════════════

def auto_classify_innovations(innovation_skus: list,
                              existing_skus: list) -> pd.DataFrame:
    """
    Classify each innovation SKU by comparing against the existing portfolio.

    Returns DataFrame with columns:
      sku_name, brand, sub_brand, format, size, innovation_type, steal_weight
    """
    # Build brand prefix catalog from existing SKUs
    existing_parsed = [parse_sku_name(s) for s in existing_skus]
    existing_brands = set()
    for ep in existing_parsed:
        tokens = ep['full_prefix'].split()
        # Add all possible prefix lengths as candidate brands
        for n in range(1, len(tokens) + 1):
            existing_brands.add(' '.join(tokens[:n]))

    # Build existing attribute sets for comparison
    existing_attrs = []
    for s in existing_skus:
        brand, sub = identify_brand_subbrand(s, existing_brands)
        p = parse_sku_name(s)
        existing_attrs.append({
            'brand': brand,
            'sub_brand': sub,
            'format': p['format'],
            'size': p['size'],
        })

    exist_brand_set = {a['brand'] for a in existing_attrs}
    exist_brand_sub_set = {(a['brand'], a['sub_brand']) for a in existing_attrs}
    exist_brand_fmt_set = {(a['brand'], a['format']) for a in existing_attrs}
    exist_brand_sub_fmt_set = {(a['brand'], a['sub_brand'], a['format'])
                               for a in existing_attrs}

    rows = []
    for sku in innovation_skus:
        brand, sub = identify_brand_subbrand(sku, existing_brands)
        p = parse_sku_name(sku)
        fmt = p['format']
        size = p['size']

        if brand not in exist_brand_set:
            inno_type = 'brand_entry'
        elif (brand, sub) not in exist_brand_sub_set and sub is not None:
            inno_type = 'subbrand_entry'
        elif (brand, fmt) not in exist_brand_fmt_set:
            inno_type = 'format_ext'
        else:
            inno_type = 'size_ext'

        rows.append({
            'sku_name': sku,
            'brand': brand,
            'sub_brand': sub if sub else '',
            'format': fmt,
            'size': size,
            'innovation_type': inno_type,
            'steal_weight': TYPE_STEAL_WEIGHTS[inno_type],
        })

    return pd.DataFrame(rows)


# ═════════════════════════════════════════════════════════════════
# PENULTIMATE YEAR CF VOLUMES (MODEL RE-RUN)
# ═════════════════════════════════════════════════════════════════

def compute_penultimate_cf_volumes(data_file: str,
                                   penult_start: int,
                                   penult_end: int,
                                   trace_dir: str = 'model_artifacts/traces'
                                   ) -> pd.DataFrame:
    """
    Re-run the model with zero_innovation=True for the penultimate year
    to obtain CF (counterfactual) portfolio volumes.

    Returns DataFrame with columns: sku_name, year_month, cf_vol
    covering all SKUs for the penultimate year window.
    """
    logger.info("  Computing CF volumes for penultimate year "
                f"({penult_start}–{penult_end})...")

    joint_data = prepare_joint_data(data_file)
    sku_data_all = joint_data['sku_data']
    all_skus = joint_data['sku_list']

    rows = []
    n_skus = len(all_skus)
    for i, sku_name in enumerate(all_skus):
        if (i + 1) % 20 == 0 or (i + 1) == n_skus:
            logger.info(f"    Processing SKU {i+1}/{n_skus}: {sku_name}")

        sd = sku_data_all[sku_name]
        year_months = sd['year_months']

        # Check if penultimate year months exist for this SKU
        penult_mask = (year_months >= penult_start) & (year_months <= penult_end)
        if not penult_mask.any():
            continue

        try:
            trace = load_trace(sku_name, trace_dir=trace_dir)
            params = extract_posterior_arrays(trace)
        except FileNotFoundError:
            # SKU has no trace file — skip
            continue

        # CF prediction (innovation zeroed)
        pred_cf = predict_sku(sd, params, zero_innovation=True)
        cf_vol = pred_cf['y_vol_point']  # (T,) point estimate

        penult_months = year_months[penult_mask]
        penult_cf = cf_vol[penult_mask]

        for ym, vol in zip(penult_months, penult_cf):
            rows.append({
                'sku_name': sku_name,
                'year_month': int(ym),
                'cf_vol': float(vol),
            })

    result = pd.DataFrame(rows)
    logger.info(f"  CF penultimate year: {len(result)} SKU-month records, "
                f"{result['cf_vol'].sum():,.0f} total HL")
    return result


# ═════════════════════════════════════════════════════════════════
# PORTFOLIO-LEVEL SPLIT (WEIGHTS-DRIVEN, ORGANIC CEILING)
# ═════════════════════════════════════════════════════════════════

def compute_portfolio_split(monthly_detail: pd.DataFrame,
                            cf_penult: pd.DataFrame,
                            pure_incr: float,
                            classification_df: pd.DataFrame,
                            allocation_df: pd.DataFrame,
                            final_start: int, final_end: int,
                            penult_start: int, penult_end: int) -> dict:
    """
    Compute portfolio-level competitive steal vs category growth split.

    Two-signal approach:
      1. Classification weights DRIVE the split:
         raw_growth = Σ allocated_i × (1 - steal_w_i)
      2. Organic growth acts as a CEILING:
         organic_growth = CF_final_year - CF_penult_year  (CF-CF)
         category_growth = min(raw_growth, max(0, organic_growth))
         competitive_steal = pure_incr - category_growth

    Args:
        monthly_detail: eval year monthly_detail.csv (CF volumes)
        cf_penult: DataFrame from compute_penultimate_cf_volumes()
        pure_incr: annual pure incrementality in HL
        classification_df: auto-classification with steal_weight per SKU
        allocation_df: two_stage_allocation with allocated_hl_mean
        final_start, final_end: eval year window (YYYYMM)
        penult_start, penult_end: penultimate year window (YYYYMM)
    """
    # Final year: CF volume from monthly_detail (all SKUs, innovation zeroed)
    final_mask = ((monthly_detail['year_month'] >= final_start) &
                  (monthly_detail['year_month'] <= final_end))
    cf_final = monthly_detail.loc[final_mask, 'cf_vol'].sum()

    # Penultimate year: CF volume from model re-run
    cf_penult_total = cf_penult['cf_vol'].sum()

    # Organic growth: CF-CF year-over-year (pure baseline trend)
    organic_growth = cf_final - cf_penult_total

    # Classification-driven raw growth estimate
    merged = classification_df.merge(
        allocation_df[['sku_name', 'allocated_hl_mean']],
        on='sku_name', how='left')
    raw_growth = (merged['allocated_hl_mean'] * (1.0 - merged['steal_weight'])).sum()

    # Category growth = min(raw_growth, max(0, organic_growth))
    # Organic growth is a ceiling; weights drive the split
    category_growth = min(raw_growth, max(0.0, organic_growth))
    competitive_steal = pure_incr - category_growth

    steal_pct = (competitive_steal / pure_incr * 100) if pure_incr > 0 else 0.0
    growth_pct = (category_growth / pure_incr * 100) if pure_incr > 0 else 0.0

    result = {
        'cf_final_year_hl': float(cf_final),
        'cf_penult_year_hl': float(cf_penult_total),
        'organic_growth_hl': float(organic_growth),
        'raw_growth_from_weights_hl': float(raw_growth),
        'pure_incr_hl': float(pure_incr),
        'competitive_steal_hl': float(competitive_steal),
        'category_growth_hl': float(category_growth),
        'steal_pct': float(steal_pct),
        'growth_pct': float(growth_pct),
        'final_year': f"{final_start}-{final_end}",
        'penultimate_year': f"{penult_start}-{penult_end}",
    }
    return result


# ═════════════════════════════════════════════════════════════════
# SKU-LEVEL CONSTRAINED DISTRIBUTION
# ═════════════════════════════════════════════════════════════════

def distribute_to_skus(classification_df: pd.DataFrame,
                       allocation_df: pd.DataFrame,
                       portfolio_steal: float,
                       portfolio_growth: float) -> pd.DataFrame:
    """
    Distribute portfolio-level steal/growth across innovation SKUs.

    Guarantees for every SKU:
      competitive_steal_hl + category_growth_hl = allocated_hl_mean

    Method: apply an additive shift δ to each SKU's prior steal weight
    so the portfolio-level totals match, then clip effective weights to
    [0, 1] and redistribute any residual among non-clipped SKUs.

    Step 1: Merge classification with Stage-2 allocation.
    Step 2: Compute additive shift δ on steal weights.
    Step 3: Clip and redistribute to satisfy both per-SKU and portfolio
            constraints simultaneously.
    """
    merged = classification_df.merge(
        allocation_df[['sku_name', 'observed_vol_hl', 'allocated_hl_mean',
                        'allocation_share', 'beta_mean']],
        on='sku_name', how='left')

    allocated = merged['allocated_hl_mean'].values.copy()
    steal_w_prior = merged['steal_weight'].values.copy()
    total_allocated = allocated.sum()

    # If portfolio-level category growth is zero (or negative organic growth),
    # all allocated HL is competitive steal — no distribution needed.
    if portfolio_growth <= 0:
        merged['effective_steal_weight'] = 1.0
        merged['competitive_steal_hl'] = allocated.copy()
        merged['category_growth_hl'] = 0.0

        merged['steal_pct_of_sku'] = np.where(allocated > 0, 100.0, 0.0)
        merged['growth_pct_of_sku'] = 0.0

        return merged

    # Target steal share at portfolio level
    target_steal_ratio = portfolio_steal / total_allocated if total_allocated > 0 else 0.0

    # Additive shift: find δ such that Σ alloc_i * (w_i + δ) = portfolio_steal
    # δ = (portfolio_steal - Σ alloc_i * w_i) / Σ alloc_i
    raw_steal_total = (allocated * steal_w_prior).sum()
    delta = (portfolio_steal - raw_steal_total) / total_allocated if total_allocated > 0 else 0.0

    # Effective steal weight per SKU (shifted + clipped)
    effective_w = np.clip(steal_w_prior + delta, 0.0, 1.0)

    # After clipping, the total may not match exactly.
    # Iteratively redistribute the residual among non-clipped SKUs.
    for _ in range(10):
        current_steal = (allocated * effective_w).sum()
        residual = portfolio_steal - current_steal
        if abs(residual) < 0.01:
            break
        # Find SKUs that are not pinned at bounds
        free_mask = (effective_w > 0.0) & (effective_w < 1.0)
        free_alloc = allocated[free_mask].sum()
        if free_alloc <= 0:
            break
        adjustment = residual / free_alloc
        effective_w[free_mask] = np.clip(effective_w[free_mask] + adjustment, 0.0, 1.0)

    # Per-SKU decomposition (guaranteed: steal + growth = allocated)
    steal_hl = allocated * effective_w
    growth_hl = allocated - steal_hl

    merged['effective_steal_weight'] = effective_w
    merged['competitive_steal_hl'] = steal_hl
    merged['category_growth_hl'] = growth_hl

    merged['steal_pct_of_sku'] = np.where(
        allocated > 0,
        steal_hl / allocated * 100,
        0.0)
    merged['growth_pct_of_sku'] = np.where(
        allocated > 0,
        growth_hl / allocated * 100,
        0.0)

    return merged


# ═════════════════════════════════════════════════════════════════
# MONTHLY DECOMPOSITION
# ═════════════════════════════════════════════════════════════════

def _distribute_monthly_slice(incr_values: np.ndarray,
                              steal_w_prior: np.ndarray,
                              monthly_steal: float,
                              monthly_growth: float) -> tuple:
    """
    Distribute a single month's portfolio steal/growth across SKUs.

    Uses the same additive-shift method as the annual distribution.
    Guarantees: steal_i + growth_i = incr_i for each SKU.

    Args:
        incr_values: (n_skus,) monthly incremental HL per SKU
        steal_w_prior: (n_skus,) prior steal weights from classification
        monthly_steal: portfolio-level competitive steal for this month
        monthly_growth: portfolio-level category growth for this month

    Returns:
        (steal_hl, growth_hl) — each (n_skus,)
    """
    total_incr = incr_values.sum()

    if monthly_growth <= 0 or total_incr <= 0:
        return incr_values.copy(), np.zeros_like(incr_values)

    # Additive shift on steal weights
    raw_steal_total = (incr_values * steal_w_prior).sum()
    delta = (monthly_steal - raw_steal_total) / total_incr if total_incr > 0 else 0.0
    effective_w = np.clip(steal_w_prior + delta, 0.0, 1.0)

    # Iterative redistribution for clipped SKUs
    for _ in range(10):
        current_steal = (incr_values * effective_w).sum()
        residual = monthly_steal - current_steal
        if abs(residual) < 0.01:
            break
        free_mask = (effective_w > 0.0) & (effective_w < 1.0)
        free_incr = incr_values[free_mask].sum()
        if free_incr <= 0:
            break
        adjustment = residual / free_incr
        effective_w[free_mask] = np.clip(effective_w[free_mask] + adjustment, 0.0, 1.0)

    steal_hl = incr_values * effective_w
    growth_hl = incr_values - steal_hl
    return steal_hl, growth_hl


def compute_monthly_decomposition(monthly_sku_incr: pd.DataFrame,
                                  monthly_detail: pd.DataFrame,
                                  cf_penult: pd.DataFrame,
                                  classification_df: pd.DataFrame) -> pd.DataFrame:
    """
    Decompose monthly SKU-level incrementality into competitive steal
    and category growth.

    For each month in the eval year:
      1. Compute monthly organic growth: CF_eval_month - CF_penult_same_month
      2. Compute weights-driven raw growth for that month
      3. Category growth = min(raw_growth, max(0, organic_growth))
      4. Distribute across innovation SKUs using classification weights

    Guarantees for every (SKU, month):
      competitive_steal_hl + category_growth_hl = monthly_incr_hl

    Args:
        monthly_sku_incr: from monthly_sku_incrementality.csv
        monthly_detail: from monthly_detail.csv (all SKUs, eval year CF)
        cf_penult: from compute_penultimate_cf_volumes() (all SKUs, penult year CF)
        classification_df: from auto_classify_innovations()

    Returns:
        DataFrame with monthly decomposition per innovation SKU.
    """
    eval_months = sorted(monthly_sku_incr['year_month'].unique())
    inno_names = sorted(classification_df['sku_name'].tolist())
    steal_w_map = dict(zip(classification_df['sku_name'],
                           classification_df['steal_weight']))

    # Build CF portfolio per eval month (from monthly_detail, all SKUs)
    cf_by_month = (monthly_detail
                   .groupby('year_month')['cf_vol']
                   .sum()
                   .to_dict())

    # Build CF portfolio per penultimate year month (from model re-run)
    # Map by calendar month (1-12) for same-month comparison
    cf_penult_by_cal_month = (cf_penult
                              .assign(_cal_month=cf_penult['year_month'] % 100)
                              .groupby('_cal_month')['cf_vol']
                              .sum()
                              .to_dict())

    all_rows = []

    for ym in eval_months:
        cal_month = ym % 100

        # Monthly CF portfolio (eval year)
        cf_m = cf_by_month.get(ym, 0.0)
        # Monthly CF portfolio (penultimate year, same calendar month)
        cf_penult_m = cf_penult_by_cal_month.get(cal_month, 0.0)

        # Monthly organic growth: CF-CF comparison
        organic_growth_m = cf_m - cf_penult_m

        # Monthly portfolio incrementality (sum of all innovation SKUs)
        month_data = monthly_sku_incr[monthly_sku_incr['year_month'] == ym]
        monthly_pure_incr = month_data['monthly_incr_hl'].sum()

        # Build aligned arrays for this month
        incr_vals = np.array([float(month_data.loc[
            month_data['sku_name'] == s, 'monthly_incr_hl'].values[0])
            if s in month_data['sku_name'].values else 0.0
            for s in inno_names])
        obs_vals = np.array([float(month_data.loc[
            month_data['sku_name'] == s, 'monthly_observed_vol_hl'].values[0])
            if s in month_data['sku_name'].values else 0.0
            for s in inno_names])
        steal_w = np.array([steal_w_map.get(s, 0.5) for s in inno_names])

        # Weights-driven raw growth for this month
        raw_growth_m = (incr_vals * (1.0 - steal_w)).sum()

        # Category growth = min(raw_growth, max(0, organic_growth))
        if monthly_pure_incr <= 0:
            monthly_cat_growth = 0.0
            monthly_comp_steal = monthly_pure_incr
        else:
            monthly_cat_growth = min(raw_growth_m, max(0.0, organic_growth_m))
            monthly_comp_steal = monthly_pure_incr - monthly_cat_growth

        # Distribute
        steal_hl, growth_hl = _distribute_monthly_slice(
            incr_vals, steal_w, monthly_comp_steal, monthly_cat_growth)

        for j, s in enumerate(inno_names):
            # Get innovation_code from source data
            code_vals = month_data.loc[
                month_data['sku_name'] == s, 'innovation_code'].values
            code = code_vals[0] if len(code_vals) > 0 else ''

            observed = float(obs_vals[j])
            incr = float(incr_vals[j])
            all_rows.append({
                'year_month': ym,
                'sku_name': s,
                'innovation_code': code,
                'monthly_observed_vol_hl': observed,
                'monthly_incr_hl': incr,
                'cannibalized_vol_hl': observed - incr,
                'competitive_steal_hl': float(steal_hl[j]),
                'category_growth_hl': float(growth_hl[j]),
                'organic_growth_m_hl': float(organic_growth_m),
                'monthly_steal_pct': float(
                    steal_hl[j] / incr * 100
                    if incr > 0 else 0.0),
            })

    result = pd.DataFrame(all_rows)
    return result


# ═════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ═════════════════════════════════════════════════════════════════

def run_decomposition(data_file: str = DATA_FILE,
                      artifacts_dir: str = ARTIFACTS_DIR) -> dict:
    """
    Full decomposition pipeline: classify innovations, compute
    portfolio split, distribute across SKUs, save outputs.
    """
    logger.info("=" * 70)
    logger.info("INCREMENTALITY DECOMPOSITION — Competitive Steal vs Category Growth")
    logger.info("=" * 70)

    # ── Load artifacts ──
    portfolio_path = os.path.join(artifacts_dir, 'portfolio_incrementality.json')
    with open(portfolio_path) as f:
        portfolio = json.load(f)

    alloc_df = pd.read_csv(os.path.join(artifacts_dir, 'two_stage_allocation.csv'))
    sku_df = pd.read_csv(os.path.join(artifacts_dir, 'sku_level_incrementality.csv'))
    monthly_detail = pd.read_csv(os.path.join(artifacts_dir, 'monthly_detail.csv'))
    raw_data = pd.read_csv(data_file)

    pure_incr = portfolio['pure_incr_hl']
    inno_gross = portfolio['inno_gross_hl']

    logger.info(f"  Pure incrementality: {pure_incr:>12,.0f} HL")
    logger.info(f"  Innovation gross:    {inno_gross:>12,.0f} HL")

    # ── Derive date windows ──
    all_yms = monthly_detail['year_month'].unique()
    final_start, final_end, penult_start, penult_end = derive_windows(all_yms)

    logger.info(f"  Final year:       {final_start} – {final_end}")
    logger.info(f"  Penultimate year: {penult_start} – {penult_end}")

    # Validate penultimate year data exists
    raw_yms = raw_data['year_month'].unique()
    penult_coverage = np.sum((raw_yms >= penult_start) & (raw_yms <= penult_end))
    if penult_coverage < 12:
        logger.warning(f"  Penultimate year has only {penult_coverage}/12 months "
                       f"in raw data. Results may be approximate.")

    # ── Identify innovation vs existing SKUs ──
    # Handle boolean column that may be stored as string
    if sku_df['is_innovation'].dtype == object:
        sku_df['is_innovation'] = sku_df['is_innovation'].map({'True': True, 'False': False})
    inno_skus = sorted(sku_df.loc[sku_df['is_innovation'], 'sku_name'].tolist())
    exist_skus = sorted(sku_df.loc[~sku_df['is_innovation'], 'sku_name'].tolist())

    logger.info(f"  Innovation SKUs: {len(inno_skus)}")
    logger.info(f"  Existing SKUs:   {len(exist_skus)}")

    # ── Step 1: Auto-classify innovations ──
    logger.info("\n--- Step 1: Auto-Classification ---")
    classification_df = auto_classify_innovations(inno_skus, exist_skus)

    for _, row in classification_df.iterrows():
        logger.info(f"  {row['sku_name']:<42s} → {row['innovation_type']:<16s} "
                     f"(steal weight: {row['steal_weight']:.0%})")

    # ── Step 1b: Compute penultimate year CF volumes (model re-run) ──
    logger.info("\n--- Step 1b: Penultimate Year CF Volumes (Model Re-Run) ---")
    trace_dir = os.path.join(artifacts_dir, 'traces')
    cf_penult = compute_penultimate_cf_volumes(
        data_file, penult_start, penult_end, trace_dir=trace_dir)

    # ── Step 2: Portfolio-level split ──
    logger.info("\n--- Step 2: Portfolio-Level Split (Weights-Driven, Organic Ceiling) ---")
    split = compute_portfolio_split(
        monthly_detail, cf_penult, pure_incr,
        classification_df, alloc_df,
        final_start, final_end, penult_start, penult_end)

    logger.info(f"  CF portfolio (final year):        {split['cf_final_year_hl']:>14,.0f} HL")
    logger.info(f"  CF portfolio (penult year):       {split['cf_penult_year_hl']:>14,.0f} HL")
    logger.info(f"  Organic growth (CF-CF):           {split['organic_growth_hl']:>14,.0f} HL")
    logger.info(f"  Raw growth from weights:          {split['raw_growth_from_weights_hl']:>14,.0f} HL")
    logger.info(f"  ─────────────────────────────────────────────────")
    logger.info(f"  Pure incrementality:              {split['pure_incr_hl']:>14,.0f} HL")
    logger.info(f"    → Competitive steal:            {split['competitive_steal_hl']:>14,.0f} HL "
                f"({split['steal_pct']:.1f}%)")
    logger.info(f"    → Category growth:              {split['category_growth_hl']:>14,.0f} HL "
                f"({split['growth_pct']:.1f}%)")

    # ── Step 3: SKU-level distribution ──
    logger.info("\n--- Step 3: SKU-Level Distribution (Constrained) ---")
    result_df = distribute_to_skus(
        classification_df, alloc_df,
        split['competitive_steal_hl'], split['category_growth_hl'])

    logger.info(f"\n  {'SKU':<42s} {'Type':<16s} {'Alloc HL':>10s} "
                f"{'Steal HL':>10s} {'Growth HL':>10s} {'Steal%':>7s}")
    logger.info(f"  {'-' * 97}")
    for _, row in result_df.iterrows():
        logger.info(f"  {row['sku_name']:<42s} {row['innovation_type']:<16s} "
                     f"{row['allocated_hl_mean']:>10,.0f} "
                     f"{row['competitive_steal_hl']:>10,.0f} "
                     f"{row['category_growth_hl']:>10,.0f} "
                     f"{row['steal_pct_of_sku']:>6.1f}%")
    logger.info(f"  {'-' * 97}")
    logger.info(f"  {'TOTAL':<42s} {'':>16s} "
                f"{result_df['allocated_hl_mean'].sum():>10,.0f} "
                f"{result_df['competitive_steal_hl'].sum():>10,.0f} "
                f"{result_df['category_growth_hl'].sum():>10,.0f}")

    # ── Validation ──
    steal_check = result_df['competitive_steal_hl'].sum()
    growth_check = result_df['category_growth_hl'].sum()
    total_check = steal_check + growth_check
    logger.info(f"\n  Validation:")
    logger.info(f"    Σ steal  = {steal_check:>12,.0f} HL "
                f"(target: {split['competitive_steal_hl']:>12,.0f})")
    logger.info(f"    Σ growth = {growth_check:>12,.0f} HL "
                f"(target: {split['category_growth_hl']:>12,.0f})")
    logger.info(f"    Σ total  = {total_check:>12,.0f} HL "
                f"(pure_incr: {pure_incr:>12,.0f})")

    # ── Step 4: Monthly decomposition ──
    logger.info("\n--- Step 4: Monthly SKU-Level Decomposition ---")
    monthly_sku_path = os.path.join(artifacts_dir, 'monthly_sku_incrementality.csv')
    monthly_sku_incr = pd.read_csv(monthly_sku_path)

    monthly_decomp = compute_monthly_decomposition(
        monthly_sku_incr, monthly_detail, cf_penult, classification_df)

    # Monthly summary log
    monthly_summary = (monthly_decomp
                       .groupby('year_month')
                       .agg(monthly_incr=('monthly_incr_hl', 'sum'),
                            steal=('competitive_steal_hl', 'sum'),
                            growth=('category_growth_hl', 'sum'),
                            organic=('organic_growth_m_hl', 'first'))
                       .reset_index())

    logger.info(f"\n  {'Month':<10s} {'Incr HL':>12s} {'Steal HL':>12s} "
                f"{'Growth HL':>12s} {'Organic HL':>14s} {'Steal%':>7s}")
    logger.info(f"  {'-' * 69}")
    for _, r in monthly_summary.iterrows():
        s_pct = (r['steal'] / r['monthly_incr'] * 100
                 if r['monthly_incr'] > 0 else 0.0)
        logger.info(f"  {int(r['year_month']):<10d} {r['monthly_incr']:>12,.0f} "
                    f"{r['steal']:>12,.0f} {r['growth']:>12,.0f} "
                    f"{r['organic']:>14,.0f} {s_pct:>6.1f}%")
    logger.info(f"  {'-' * 69}")
    logger.info(f"  {'TOTAL':<10s} {monthly_summary['monthly_incr'].sum():>12,.0f} "
                f"{monthly_summary['steal'].sum():>12,.0f} "
                f"{monthly_summary['growth'].sum():>12,.0f}")

    # Monthly validation
    m_steal_total = monthly_decomp['competitive_steal_hl'].sum()
    m_growth_total = monthly_decomp['category_growth_hl'].sum()
    m_incr_total = monthly_decomp['monthly_incr_hl'].sum()
    logger.info(f"\n  Monthly validation:")
    logger.info(f"    Σ monthly steal  = {m_steal_total:>12,.0f} HL")
    logger.info(f"    Σ monthly growth = {m_growth_total:>12,.0f} HL")
    logger.info(f"    Σ monthly total  = {m_incr_total:>12,.0f} HL "
                f"(annual pure_incr: {pure_incr:>12,.0f})")

    # ── Save outputs ──
    output_cols = [
        'sku_name', 'brand', 'sub_brand', 'format', 'size',
        'innovation_type', 'steal_weight',
        'observed_vol_hl', 'allocated_hl_mean', 'allocation_share',
        'competitive_steal_hl', 'category_growth_hl',
        'steal_pct_of_sku', 'growth_pct_of_sku',
    ]
    out_csv = os.path.join(artifacts_dir, 'incrementality_decomposition.csv')
    result_df[output_cols].to_csv(out_csv, index=False)

    # Monthly output
    monthly_out_cols = [
        'year_month', 'sku_name', 'innovation_code',
        'monthly_observed_vol_hl', 'monthly_incr_hl', 'cannibalized_vol_hl',
        'competitive_steal_hl', 'category_growth_hl',
        'monthly_steal_pct', 'organic_growth_m_hl',
    ]
    monthly_csv = os.path.join(artifacts_dir,
                               'monthly_incrementality_decomposition.csv')
    monthly_decomp[monthly_out_cols].to_csv(monthly_csv, index=False)

    out_json = os.path.join(artifacts_dir, 'incrementality_decomposition.json')
    summary = {
        'pure_incr_hl': split['pure_incr_hl'],
        'competitive_steal_hl': split['competitive_steal_hl'],
        'category_growth_hl': split['category_growth_hl'],
        'steal_pct': split['steal_pct'],
        'growth_pct': split['growth_pct'],
        'organic_growth_hl': split['organic_growth_hl'],
        'cf_final_year_hl': split['cf_final_year_hl'],
        'cf_penult_year_hl': split['cf_penult_year_hl'],
        'raw_growth_from_weights_hl': split['raw_growth_from_weights_hl'],
        'final_year': split['final_year'],
        'penultimate_year': split['penultimate_year'],
        'n_innovation_skus': len(inno_skus),
        'type_counts': classification_df['innovation_type'].value_counts().to_dict(),
        'monthly_steal_total_hl': float(m_steal_total),
        'monthly_growth_total_hl': float(m_growth_total),
    }
    with open(out_json, 'w') as f:
        json.dump(summary, f, indent=2)

    logger.info(f"\n  Outputs saved:")
    logger.info(f"    {out_csv}")
    logger.info(f"    {monthly_csv}")
    logger.info(f"    {out_json}")
    logger.info("=" * 70)
    logger.info("DECOMPOSITION COMPLETE")
    logger.info("=" * 70)

    return {
        'classification': classification_df,
        'portfolio_split': split,
        'sku_decomposition': result_df,
        'monthly_decomposition': monthly_decomp,
        'summary': summary,
    }


if __name__ == '__main__':
    run_decomposition()
