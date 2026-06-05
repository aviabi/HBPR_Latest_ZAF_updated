"""
Plot monthly portfolio volume (sum of all SKUs) over time.
"""
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from inno_impact_preprocessing import DATA_FILE, INNOVATION_LAUNCH_MONTHS, INNOVATION_MAP
from inno_impact_preprocessing import load_data


def main():
    df = load_data(DATA_FILE)

    # Aggregate volume by year_month
    monthly = (
        df.groupby('year_month')['volume_hl']
        .sum()
        .reset_index()
        .sort_values('year_month')
    )

    # Parse year_month to datetime for plotting
    monthly['date'] = pd.to_datetime(
        monthly['year_month'].astype(str).str[:4] + '-' +
        monthly['year_month'].astype(str).str[4:] + '-01'
    )

    # Innovation launch dates from data (populated by load_data → discover_innovations)
    inno_launches = {
        sku_name.replace('_', ' ').title(): lm
        for sku_name, lm in INNOVATION_LAUNCH_MONTHS.items()
    }

    fig, ax = plt.subplots(figsize=(16, 7))

    # Main volume line
    ax.plot(monthly['date'], monthly['volume_hl'] / 1e6,
            'o-', color='#1976D2', linewidth=2, markersize=4, label='Portfolio Volume')

    # Fill under curve
    ax.fill_between(monthly['date'], 0, monthly['volume_hl'] / 1e6,
                     alpha=0.08, color='#1976D2')

    # Mark innovation launches
    colors_inno = ['#E53935', '#FB8C00', '#43A047', '#8E24AA', '#00ACC1', '#F4511E']
    for i, (name, ym) in enumerate(inno_launches.items()):
        launch_date = pd.Timestamp(f'{str(ym)[:4]}-{str(ym)[4:]}-01')
        ax.axvline(launch_date, color=colors_inno[i % len(colors_inno)],
                   linestyle='--', alpha=0.6, linewidth=1.2)
        ax.text(launch_date, ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else monthly['volume_hl'].max() / 1e6 * 0.98,
                f' {name}', rotation=90, fontsize=7.5, color=colors_inno[i % len(colors_inno)],
                va='top', ha='right')

    # Formatting
    ax.set_title('ZAF Beer Portfolio — Monthly Volume (All SKUs)',
                 fontsize=14, fontweight='bold')
    ax.set_xlabel('Month', fontsize=12)
    ax.set_ylabel('Volume (Million HL)', fontsize=12)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x:.1f}'))
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=11, loc='upper left')

    # Summary stats
    total = monthly['volume_hl'].sum()
    avg = monthly['volume_hl'].mean()
    ax.text(0.98, 0.02,
            f'Total: {total/1e6:.1f}M HL | Avg/month: {avg/1e6:.2f}M HL | Months: {len(monthly)}',
            transform=ax.transAxes, fontsize=9, ha='right', va='bottom',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.8))

    plt.tight_layout()
    out_path = 'model_artifacts/portfolio_volume_timeseries.png'
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Plot saved: {out_path}")
    plt.show()


if __name__ == '__main__':
    main()
