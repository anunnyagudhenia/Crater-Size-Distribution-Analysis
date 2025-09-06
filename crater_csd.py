# crater_csd.py
"""
Crater Size-Frequency Distribution (CSD) analysis script.

Expect a CSV with at least one column: 'diameter_km'
Optional: provide the survey area in square kilometers (area_km2) to convert counts to densities.

Outputs:
 - log-log cumulative plot N(>D) vs D
 - fitted power-law slope (N(>D) ~ D^slope)
 - saved plot file 'crater_csd.png'
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import argparse
import os

def load_data(csv_path=None, col='diameter_km'):
    """
    Load crater diameters from CSV or generate a synthetic example if csv_path is None.
    Returns numpy array of diameters in km.
    """
    if csv_path and os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found in CSV. Available columns: {df.columns.tolist()}")
        diam = df[col].dropna().values.astype(float)
        print(f"Loaded {len(diam)} craters from {csv_path}")
    else:
        # generate synthetic data (power-law distributed diameters) as example
        np.random.seed(0)
        n = 1000
        # generate a power-law like distribution for diameters between 0.01 and 100 km
        alpha = 2.5  # power-law exponent for probability density; you'll see slope ~ -(alpha-1) on cumulative
        xmin, xmax = 0.01, 100
        r = np.random.rand(n)
        # inverse transform sampling for Pareto-ish
        diam = xmin * (1 - r) ** (-1/(alpha-1))
        diam = diam[diam <= xmax]
        print(f"No CSV provided or not found — using synthetic dataset ({len(diam)} samples).")
    return diam

def compute_cumulative_csd(diameters, bins=30, area_km2=None, bin_type='log'):
    """
    Compute cumulative CSD: N(>D) for each diameter bin edge.
    Params:
      diameters : array of diameters (km)
      bins : number of bins (int) or array of bin edges
      area_km2 : if provided, divide counts by this area to get density (per km^2)
      bin_type : 'log' or 'linear'
    Returns:
      D_mid : array of representative diameters (km) for plotting (we use bin left-edge)
      Ncum : cumulative counts/densities for diameters >= D_mid
      bin_edges : used bin edges
    """
    if isinstance(bins, int):
        if bin_type == 'log':
            min_d = max(np.min(diameters[(diameters>0)]), 1e-5)
            max_d = np.max(diameters)
            bin_edges = np.logspace(np.log10(min_d), np.log10(max_d), bins+1)
        else:
            bin_edges = np.linspace(np.min(diameters), np.max(diameters), bins+1)
    else:
        bin_edges = np.asarray(bins)

    # For cumulative N(>D) we compute number of craters with diameter >= left edge of each bin
    Ncum = []
    D_vals = bin_edges[:-1]  # use left edges as representative D
    for D in D_vals:
        count = np.sum(diameters >= D)
        if area_km2 is not None:
            count = count / area_km2
        Ncum.append(count)
    Ncum = np.array(Ncum)
    return D_vals, Ncum, bin_edges

def fit_power_law(D, Ncum, min_valid_counts=5):
    """
    Fit a linear relation in log-log space: log10(N) = m * log10(D) + c
    Returns slope m and intercept c and fit r-value.
    Skips bins with N <= 0.
    """
    mask = (Ncum > 0) & (~np.isnan(Ncum)) & (D>0)
    if np.sum(mask) < 3:
        return None, None, None  # not enough points
    x = np.log10(D[mask])
    y = np.log10(Ncum[mask])
    m, c, r_value, p_value, std_err = stats.linregress(x, y)
    return m, c, r_value

def plot_csd(D, Ncum, slope=None, intercept=None, r_value=None, out='crater_csd.png'):
    """
    Plot log-log cumulative CSD and annotate slope.
    """
    plt.figure(figsize=(7,6))
    plt.loglog(D, Ncum, 'o-', basex=10, basey=10)
    plt.xlabel('Diameter D (km)')
    plt.ylabel('Cumulative N(>D) (counts or counts per km²)')
    plt.title('Crater Cumulative Size-Frequency Distribution')
    plt.grid(which='both', linestyle='--', alpha=0.4)

    if slope is not None and intercept is not None:
        # plot fitted line across D range
        x_line = np.linspace(np.log10(np.min(D[D>0])), np.log10(np.max(D)), 100)
        y_line = slope * x_line + intercept
        plt.plot(10**x_line, 10**y_line, '--', label=f'fit slope={slope:.2f}, r={r_value:.2f}')
        plt.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=300)
    print(f"Plot saved to {out}")
    plt.show()

def main(args):
    diam = load_data(args.csv, col=args.col)
    if len(diam) == 0:
        raise SystemExit("No diameter data found.")

    D_vals, Ncum, bins = compute_cumulative_csd(diam, bins=args.bins, area_km2=args.area, bin_type=args.bintype)
    slope, intercept, r_value = fit_power_law(D_vals, Ncum)

    print("\n--- CSD Summary ---")
    print(f"Total craters (raw count): {len(diam)}")
    if args.area:
        print(f"Survey area provided: {args.area} km²  (densities shown in plot)")
    print(f"Bins used: {len(D_vals)}")
    if slope is not None:
        print(f"Log-log fit: slope = {slope:.4f}, intercept = {intercept:.4f}, r = {r_value:.4f}")
        print("Interpretation: On a log-log cumulative plot, slope ~ power-law exponent (negative for typical crater CSD).")
    else:
        print("Not enough valid points to fit power-law.")

    # show example visualization (plot)
    plot_csd(D_vals, Ncum, slope, intercept, r_value, out=args.out)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Crater Size-Frequency Distribution analysis.")
    parser.add_argument('--csv', type=str, default=None, help="Path to CSV file with crater diameters in km")
    parser.add_argument('--col', type=str, default='diameter_km', help="Column name for diameters in CSV")
    parser.add_argument('--bins', type=int, default=30, help="Number of diameter bins (log-spaced) to use")
    parser.add_argument('--area', type=float, default=None, help="Survey area in km^2 (optional) to convert counts to densities")
    parser.add_argument('--bintype', type=str, choices=['log', 'linear'], default='log', help="Use 'log' or 'linear' bins")
    parser.add_argument('--out', type=str, default='crater_csd.png', help="Output plot filename")
    args = parser.parse_args()
    main(args)
