"""
Monthly SKU-Level Incrementality
================================
Allocates portfolio-level monthly incremental volume across
individual innovation SKUs via constrained quadratic programming.

Constraints:
  1. Row sums  (monthly):  sum_s X(s,m) = pure_incr_hl(m)
  2. Column sums (yearly): sum_m X(s,m) = allocated_hl_mean(s)
  3. Upper bound:          X(s,m) <= observed_vol(s,m)
  4. Non-negativity:       X(s,m) >= 0

The objective minimises squared deviation from a proportional seed:
  min  sum_{s,m} (X(s,m) - X0(s,m))^2
where X0(s,m) = observed_vol(s,m) / sum_s(observed_vol(s,m)) * pure_incr_hl(m)

Inputs:
  - model_artifacts/monthly_portfolio.csv   (pure_incr_hl per month)
  - model_artifacts/two_stage_allocation.csv (allocated_hl_mean per SKU, yearly)
  - model_artifacts/monthly_detail.csv       (observed_vol per SKU per month)

Output:
  - model_artifacts/monthly_sku_incrementality.csv
"""

import numpy as np
import pandas as pd
import os
from scipy.optimize import minimize

ARTIFACT_DIR = 'model_artifacts'


def compute_monthly_sku_incrementality(artifact_dir: str = ARTIFACT_DIR) -> pd.DataFrame:
    # ── Load inputs ──
    portfolio = pd.read_csv(os.path.join(artifact_dir, 'monthly_portfolio.csv'))
    allocation = pd.read_csv(os.path.join(artifact_dir, 'sku_allocation.csv'))
    detail = pd.read_csv(os.path.join(artifact_dir, 'monthly_detail.csv'))

    # Monthly portfolio lift targets (row sums)
    months = portfolio['year_month'].values
    r = portfolio['pure_incr_hl'].values          # (M,)
    M = len(months)

    # Yearly SKU targets (column sums)
    alloc = allocation.sort_values('sku_name').reset_index(drop=True)
    sku_names = alloc['sku_name'].values
    inno_codes = alloc['innovation_code'].values
    c = alloc['allocated_hl_mean'].values          # (S,)
    S = len(sku_names)

    # Monthly observed volumes for innovation SKUs  (S x M matrix)
    inno_detail = detail[detail['is_innovation'] == True].copy()
    V_df = inno_detail.pivot_table(
        index='sku_name', columns='year_month',
        values='observed_vol', aggfunc='sum'
    ).reindex(index=sku_names, columns=months).fillna(0)
    V = V_df.values                                # (S, M)

    # ── Proportional seed ──
    month_totals = V.sum(axis=0)                   # (M,)
    with np.errstate(divide='ignore', invalid='ignore'):
        shares = np.where(month_totals > 0, V / month_totals, 1.0 / S)
    X0 = shares * r[np.newaxis, :]                 # (S, M)

    # ── Solve QP via L-BFGS-B ──
    n = S * M
    ub = V.ravel()                                 # upper bound = observed vol
    bounds = [(0.0, float(u)) for u in ub]

    def _objective(x):
        diff = x - X0.ravel()
        return 0.5 * np.dot(diff, diff)

    def _gradient(x):
        return x - X0.ravel()

    # Equality constraints: M row-sum constraints + S col-sum constraints
    # Scipy 'SLSQP' supports eq constraints + bounds
    row_constraints = []
    for m_idx in range(M):
        idx = [s * M + m_idx for s in range(S)]
        target = float(r[m_idx])
        row_constraints.append({
            'type': 'eq',
            'fun': lambda x, ix=idx, t=target: np.sum(x[ix]) - t,
            'jac': lambda x, ix=idx: _sparse_jac(ix, n),
        })

    col_constraints = []
    for s_idx in range(S):
        idx = list(range(s_idx * M, (s_idx + 1) * M))
        target = float(c[s_idx])
        col_constraints.append({
            'type': 'eq',
            'fun': lambda x, ix=idx, t=target: np.sum(x[ix]) - t,
            'jac': lambda x, ix=idx: _sparse_jac(ix, n),
        })

    constraints = row_constraints + col_constraints
    x0 = np.clip(X0.ravel(), 0.0, ub)

    res = minimize(_objective, x0, jac=_gradient,
                   method='SLSQP', bounds=bounds,
                   constraints=constraints,
                   options={'maxiter': 1000, 'ftol': 1e-12})

    X_opt = res.x.reshape(S, M)

    # ── Validation ──
    row_err = np.abs(X_opt.sum(axis=0) - r).max()
    col_err = np.abs(X_opt.sum(axis=1) - c).max()
    ub_viol = np.maximum(X_opt - V, 0).max()
    lb_viol = np.maximum(-X_opt, 0).max()
    print(f"QP converged: {res.success} | iter: {res.nit}")
    print(f"  Max row-sum error:   {row_err:.4f} HL")
    print(f"  Max col-sum error:   {col_err:.4f} HL")
    print(f"  Max upper-bd violation: {ub_viol:.4f} HL")
    print(f"  Max lower-bd violation: {lb_viol:.4f} HL")

    # ── Build output DataFrame ──
    rows = []
    for s_idx in range(S):
        for m_idx in range(M):
            rows.append({
                'year_month': int(months[m_idx]),
                'sku_name': sku_names[s_idx],
                'innovation_code': inno_codes[s_idx],
                'monthly_observed_vol_hl': float(V[s_idx, m_idx]),
                'monthly_incr_hl': float(X_opt[s_idx, m_idx]),
            })

    result = pd.DataFrame(rows)
    result.sort_values(['year_month', 'sku_name'], inplace=True)
    result.reset_index(drop=True, inplace=True)

    # Save
    out_path = os.path.join(artifact_dir, 'monthly_sku_incrementality.csv')
    result.to_csv(out_path, index=False)
    print(f"Saved {len(result)} rows to {out_path}")

    return result


def _sparse_jac(idx, n):
    """Sparse Jacobian row: 1 at positions in idx, 0 elsewhere."""
    g = np.zeros(n)
    g[idx] = 1.0
    return g


if __name__ == '__main__':
    df = compute_monthly_sku_incrementality()
    print(df.to_string(index=False))
