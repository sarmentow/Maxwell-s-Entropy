"""
Module for plotting parameter sweep heatmaps.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


def create_blue_to_orange_colormap():
    """
    Creates a custom colormap from orange through a middle color to darker blue.
    Returns a LinearSegmentedColormap object.
    """
    # Convert hex colors to RGB (normalized 0-1)
    orange_rgb = (1.0, 0.55, 0.0)  # Standard orange (#FF8C00)
    middle_rgb = (1.0, 1.0, 1.0)  # White as middle color
    blue_rgb = (0x2E / 255.0, 0x7B / 255.0, 0xD3 / 255.0)  # Darker blue (#2E7BD3)
    
    # Create colormap with three colors: orange -> white -> darker blue
    colors = [orange_rgb, middle_rgb, blue_rgb]
    n_bins = 256
    cmap_name = 'blue_to_orange'
    
    # Create the colormap
    cmap = LinearSegmentedColormap.from_list(cmap_name, colors, N=n_bins)
    return cmap


def plot_parameter_sweep_heatmaps(cagr_matrix: np.ndarray,
                                  vol_matrix: np.ndarray,
                                  sharpe_matrix: np.ndarray,
                                  beta_matrix: np.ndarray,
                                  cagr_diff_matrix: np.ndarray,
                                  vol_diff_matrix: np.ndarray,
                                  sharpe_diff_matrix: np.ndarray,
                                  beta_deviation_matrix: np.ndarray,
                                  percentiles: np.ndarray,
                                  output_file: str = 'parameter_sweep_heatmap.png',
                                  benchmark_name: str = 'IBOV',
                                  benchmark_type: str = 'IBOV') -> None:
    """
    Creates a 4x2 heatmap visualization showing strategy metrics and differences vs benchmark.
    
    Args:
        cagr_matrix: Strategy CAGR matrix (n_percentiles x n_percentiles)
        vol_matrix: Strategy volatility matrix (n_percentiles x n_percentiles)
        sharpe_matrix: Strategy Sharpe ratio matrix (n_percentiles x n_percentiles)
        beta_matrix: Strategy Beta matrix (n_percentiles x n_percentiles)
        cagr_diff_matrix: CAGR difference matrix (strategy - benchmark)
        vol_diff_matrix: Volatility difference matrix (strategy - benchmark)
        sharpe_diff_matrix: Sharpe ratio difference matrix (strategy - benchmark)
        beta_deviation_matrix: Beta deviation matrix (beta - 1.0)
        percentiles: Array of percentile values used for axes
        output_file: Output filename for the saved plot
        benchmark_name: Name of the benchmark (for internal use)
        benchmark_type: Display name for the benchmark (for title labels)
    """
    n_percentiles = len(percentiles)
    
    # Create custom colormap
    blue_orange_cmap = create_blue_to_orange_colormap()
    
    # Create visualization with 4x2 layout (4 columns, 2 rows)
    fig, axes = plt.subplots(2, 4, figsize=(26, 14))
    
    # Top row: Strategy metrics
    # Plot 1: CAGR Heatmap
    im1 = axes[0, 0].imshow(cagr_matrix * 100, aspect='auto', origin='lower', 
                            cmap=blue_orange_cmap, interpolation='nearest')
    axes[0, 0].set_title('CAGR da Estratégia (%)', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Percentil de Risco', fontsize=12)
    axes[0, 0].set_ylabel('Percentil de Assimetria', fontsize=12)
    axes[0, 0].set_xticks(np.arange(n_percentiles))
    axes[0, 0].set_yticks(np.arange(n_percentiles))
    axes[0, 0].set_xticklabels([f'{p:.1f}' for p in percentiles])
    axes[0, 0].set_yticklabels([f'{p:.1f}' for p in percentiles])
    plt.colorbar(im1, ax=axes[0, 0], label='CAGR (%)')
    
    # Plot 2: Volatility Heatmap
    im2 = axes[0, 1].imshow(vol_matrix * 100, aspect='auto', origin='lower', 
                           cmap=blue_orange_cmap, interpolation='nearest')
    axes[0, 1].set_title('Volatilidade da Estratégia (%)', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Percentil de Risco', fontsize=12)
    axes[0, 1].set_ylabel('Percentil de Assimetria', fontsize=12)
    axes[0, 1].set_xticks(np.arange(n_percentiles))
    axes[0, 1].set_yticks(np.arange(n_percentiles))
    axes[0, 1].set_xticklabels([f'{p:.1f}' for p in percentiles])
    axes[0, 1].set_yticklabels([f'{p:.1f}' for p in percentiles])
    plt.colorbar(im2, ax=axes[0, 1], label='Volatilidade (%)')
    
    # Plot 3: Sharpe Ratio Heatmap
    im3 = axes[0, 2].imshow(sharpe_matrix, aspect='auto', origin='lower', 
                           cmap=blue_orange_cmap, interpolation='nearest')
    axes[0, 2].set_title('Índice Sharpe da Estratégia', fontsize=14, fontweight='bold')
    axes[0, 2].set_xlabel('Percentil de Risco', fontsize=12)
    axes[0, 2].set_ylabel('Percentil de Assimetria', fontsize=12)
    axes[0, 2].set_xticks(np.arange(n_percentiles))
    axes[0, 2].set_yticks(np.arange(n_percentiles))
    axes[0, 2].set_xticklabels([f'{p:.1f}' for p in percentiles])
    axes[0, 2].set_yticklabels([f'{p:.1f}' for p in percentiles])
    plt.colorbar(im3, ax=axes[0, 2], label='Índice Sharpe')
    
    # Plot 4: Beta Heatmap
    im4_beta = axes[0, 3].imshow(beta_matrix, aspect='auto', origin='lower', 
                                 cmap=blue_orange_cmap, interpolation='nearest')
    axes[0, 3].set_title('Beta da Estratégia', fontsize=14, fontweight='bold')
    axes[0, 3].set_xlabel('Percentil de Risco', fontsize=12)
    axes[0, 3].set_ylabel('Percentil de Assimetria', fontsize=12)
    axes[0, 3].set_xticks(np.arange(n_percentiles))
    axes[0, 3].set_yticks(np.arange(n_percentiles))
    axes[0, 3].set_xticklabels([f'{p:.1f}' for p in percentiles])
    axes[0, 3].set_yticklabels([f'{p:.1f}' for p in percentiles])
    plt.colorbar(im4_beta, ax=axes[0, 3], label='Beta')
    
    # Bottom row: Differences vs Benchmark
    # Plot 4: CAGR Difference Heatmap
    # Use diverging colormap for differences (orange = outperformance, blue = underperformance)
    max_diff = np.nanmax(np.abs(cagr_diff_matrix))
    if np.isnan(max_diff) or max_diff == 0:
        max_diff = 1.0  # Default range if all NaN or zero
    im4 = axes[1, 0].imshow(cagr_diff_matrix * 100, aspect='auto', origin='lower', 
                            cmap=blue_orange_cmap, interpolation='nearest',
                            vmin=-max_diff * 100, vmax=max_diff * 100)
    axes[1, 0].set_title(f'Diferença de CAGR vs {benchmark_type} (%)', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Percentil de Risco', fontsize=12)
    axes[1, 0].set_ylabel('Percentil de Assimetria', fontsize=12)
    axes[1, 0].set_xticks(np.arange(n_percentiles))
    axes[1, 0].set_yticks(np.arange(n_percentiles))
    axes[1, 0].set_xticklabels([f'{p:.1f}' for p in percentiles])
    axes[1, 0].set_yticklabels([f'{p:.1f}' for p in percentiles])
    plt.colorbar(im4, ax=axes[1, 0], label='Diferença de CAGR (%)')
    
    # Plot 5: Volatility Difference Heatmap
    # For volatility difference: negative is good (lower volatility), positive is bad
    # Reverse the colormap so blue (low) = good, orange (high) = bad
    max_vol_diff = np.nanmax(np.abs(vol_diff_matrix))
    if np.isnan(max_vol_diff) or max_vol_diff == 0:
        max_vol_diff = 1.0  # Default range if all NaN or zero
    # Create reversed colormap for volatility (since lower is better)
    blue_orange_cmap_reversed = blue_orange_cmap.reversed()
    im5 = axes[1, 1].imshow(vol_diff_matrix * 100, aspect='auto', origin='lower', 
                            cmap=blue_orange_cmap_reversed, interpolation='nearest',
                            vmin=-max_vol_diff * 100, vmax=max_vol_diff * 100)
    axes[1, 1].set_title(f'Diferença de Volatilidade vs {benchmark_type} (%)', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Percentil de Risco', fontsize=12)
    axes[1, 1].set_ylabel('Percentil de Assimetria', fontsize=12)
    axes[1, 1].set_xticks(np.arange(n_percentiles))
    axes[1, 1].set_yticks(np.arange(n_percentiles))
    axes[1, 1].set_xticklabels([f'{p:.1f}' for p in percentiles])
    axes[1, 1].set_yticklabels([f'{p:.1f}' for p in percentiles])
    plt.colorbar(im5, ax=axes[1, 1], label='Diferença de Volatilidade (%)')
    
    # Plot 6: Sharpe Ratio Difference Heatmap
    max_sharpe_diff = np.nanmax(np.abs(sharpe_diff_matrix))
    if np.isnan(max_sharpe_diff) or max_sharpe_diff == 0:
        max_sharpe_diff = 1.0  # Default range if all NaN or zero
    im6 = axes[1, 2].imshow(sharpe_diff_matrix, aspect='auto', origin='lower', 
                            cmap=blue_orange_cmap, interpolation='nearest',
                            vmin=-max_sharpe_diff, vmax=max_sharpe_diff)
    axes[1, 2].set_title(f'Diferença de Índice Sharpe vs {benchmark_type}', fontsize=14, fontweight='bold')
    axes[1, 2].set_xlabel('Percentil de Risco', fontsize=12)
    axes[1, 2].set_ylabel('Percentil de Assimetria', fontsize=12)
    axes[1, 2].set_xticks(np.arange(n_percentiles))
    axes[1, 2].set_yticks(np.arange(n_percentiles))
    axes[1, 2].set_xticklabels([f'{p:.1f}' for p in percentiles])
    axes[1, 2].set_yticklabels([f'{p:.1f}' for p in percentiles])
    plt.colorbar(im6, ax=axes[1, 2], label='Diferença de Índice Sharpe')
    
    # Plot 7: Beta Deviation Heatmap (beta - 1.0)
    max_beta_dev = np.nanmax(np.abs(beta_deviation_matrix))
    if np.isnan(max_beta_dev) or max_beta_dev == 0:
        max_beta_dev = 1.0  # Default range if all NaN or zero
    im7 = axes[1, 3].imshow(beta_deviation_matrix, aspect='auto', origin='lower', 
                            cmap=blue_orange_cmap, interpolation='nearest',
                            vmin=-max_beta_dev, vmax=max_beta_dev)
    axes[1, 3].set_title('Desvio do Beta em Relação ao Neutro (β - 1.0)', fontsize=14, fontweight='bold')
    axes[1, 3].set_xlabel('Percentil de Risco', fontsize=12)
    axes[1, 3].set_ylabel('Percentil de Assimetria', fontsize=12)
    axes[1, 3].set_xticks(np.arange(n_percentiles))
    axes[1, 3].set_yticks(np.arange(n_percentiles))
    axes[1, 3].set_xticklabels([f'{p:.1f}' for p in percentiles])
    axes[1, 3].set_yticklabels([f'{p:.1f}' for p in percentiles])
    plt.colorbar(im7, ax=axes[1, 3], label='Desvio do Beta')
    
    plt.tight_layout()
    
    # Save figure
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\nVisualização do varredura de parâmetros salva em '{output_file}'")
    
    plt.close()


def print_parameter_sweep_summary(cagr_matrix: np.ndarray,
                                  vol_matrix: np.ndarray,
                                  sharpe_matrix: np.ndarray,
                                  beta_matrix: np.ndarray,
                                  cagr_diff_matrix: np.ndarray,
                                  vol_diff_matrix: np.ndarray,
                                  sharpe_diff_matrix: np.ndarray,
                                  beta_deviation_matrix: np.ndarray,
                                  percentiles: np.ndarray) -> None:
    """
    Prints summary statistics for the parameter sweep results.
    
    Args:
        cagr_matrix: Strategy CAGR matrix
        vol_matrix: Strategy volatility matrix
        sharpe_matrix: Strategy Sharpe ratio matrix
        beta_matrix: Strategy Beta matrix
        cagr_diff_matrix: CAGR difference matrix
        vol_diff_matrix: Volatility difference matrix
        sharpe_diff_matrix: Sharpe ratio difference matrix
        beta_deviation_matrix: Beta deviation matrix
        percentiles: Array of percentile values
    """
    print(f"\n--- Parameter Sweep Summary ---")
    print(f"Best CAGR: {np.nanmax(cagr_matrix) * 100:.2f}%")
    print(f"  Location: Asymmetry={percentiles[np.unravel_index(np.nanargmax(cagr_matrix), cagr_matrix.shape)[0]]:.1f}, "
          f"Risk={percentiles[np.unravel_index(np.nanargmax(cagr_matrix), cagr_matrix.shape)[1]]:.1f}")
    print(f"Lowest Volatility: {np.nanmin(vol_matrix) * 100:.2f}%")
    print(f"  Location: Asymmetry={percentiles[np.unravel_index(np.nanargmin(vol_matrix), vol_matrix.shape)[0]]:.1f}, "
          f"Risk={percentiles[np.unravel_index(np.nanargmin(vol_matrix), vol_matrix.shape)[1]]:.1f}")
    if np.any(~np.isnan(sharpe_matrix)):
        print(f"Best Sharpe Ratio: {np.nanmax(sharpe_matrix):.2f}")
        print(f"  Location: Asymmetry={percentiles[np.unravel_index(np.nanargmax(sharpe_matrix), sharpe_matrix.shape)[0]]:.1f}, "
              f"Risk={percentiles[np.unravel_index(np.nanargmax(sharpe_matrix), sharpe_matrix.shape)[1]]:.1f}")
    if np.any(~np.isnan(beta_matrix)):
        print(f"Lowest Beta (Most Defensive): {np.nanmin(beta_matrix):.2f}")
        print(f"  Location: Asymmetry={percentiles[np.unravel_index(np.nanargmin(beta_matrix), beta_matrix.shape)[0]]:.1f}, "
              f"Risk={percentiles[np.unravel_index(np.nanargmin(beta_matrix), beta_matrix.shape)[1]]:.1f}")
        print(f"Highest Beta (Most Aggressive): {np.nanmax(beta_matrix):.2f}")
        print(f"  Location: Asymmetry={percentiles[np.unravel_index(np.nanargmax(beta_matrix), beta_matrix.shape)[0]]:.1f}, "
              f"Risk={percentiles[np.unravel_index(np.nanargmax(beta_matrix), beta_matrix.shape)[1]]:.1f}")
        # Find beta closest to 1.0 (market-neutral)
        abs_beta_dev = np.abs(beta_deviation_matrix)
        closest_to_neutral_idx = np.unravel_index(np.nanargmin(abs_beta_dev), abs_beta_dev.shape)
        closest_beta = beta_matrix[closest_to_neutral_idx]
        print(f"Closest to Market-Neutral (β≈1.0): {closest_beta:.2f}")
        print(f"  Location: Asymmetry={percentiles[closest_to_neutral_idx[0]]:.1f}, "
              f"Risk={percentiles[closest_to_neutral_idx[1]]:.1f}")
    if np.any(~np.isnan(cagr_diff_matrix)):
        print(f"\nBest CAGR Outperformance: {np.nanmax(cagr_diff_matrix) * 100:.2f}%")
        print(f"  Location: Asymmetry={percentiles[np.unravel_index(np.nanargmax(cagr_diff_matrix), cagr_diff_matrix.shape)[0]]:.1f}, "
              f"Risk={percentiles[np.unravel_index(np.nanargmax(cagr_diff_matrix), cagr_diff_matrix.shape)[1]]:.1f}")
        print(f"Best Volatility Reduction: {np.nanmin(vol_diff_matrix) * 100:.2f}%")
        print(f"  Location: Asymmetry={percentiles[np.unravel_index(np.nanargmin(vol_diff_matrix), vol_diff_matrix.shape)[0]]:.1f}, "
              f"Risk={percentiles[np.unravel_index(np.nanargmin(vol_diff_matrix), vol_diff_matrix.shape)[1]]:.1f}")
        if np.any(~np.isnan(sharpe_diff_matrix)):
            print(f"Best Sharpe Ratio Outperformance: {np.nanmax(sharpe_diff_matrix):.2f}")
            print(f"  Location: Asymmetry={percentiles[np.unravel_index(np.nanargmax(sharpe_diff_matrix), sharpe_diff_matrix.shape)[0]]:.1f}, "
                  f"Risk={percentiles[np.unravel_index(np.nanargmax(sharpe_diff_matrix), sharpe_diff_matrix.shape)[1]]:.1f}")

