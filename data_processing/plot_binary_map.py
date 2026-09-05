import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch

def main():
    parser = argparse.ArgumentParser(description="Plot a 3-class change map based on robust embeddings comparison.")
    parser.add_argument("comparison_dir", help="Path to the comparison folder (e.g. Tanot_Comparison/2026-05-22_vs_2026-08-10)")
    args = parser.parse_args()

    comp_dir = Path(args.comparison_dir)
    status_path = comp_dir / "status_matrix.npy"
    stats_path = comp_dir / "stats.json"

    if not status_path.exists() or not stats_path.exists():
        print(f"Error: Could not find status_matrix.npy or stats.json in {comp_dir}")
        return

    # Load matrix and stats
    status_matrix = np.load(status_path)
    with open(stats_path, "r") as f:
        stats = json.load(f)

    # Plot
    fig, ax = plt.subplots(figsize=(9, 7))
    
    # Custom colormap: 0=Match (Green), 1=Mismatch (Red), 2=Unknown/Cloud (Light Grey)
    cmap = mcolors.ListedColormap(['#2ecc71', '#e74c3c', '#d3d3d3'])
    bounds = [-0.5, 0.5, 1.5, 2.5]
    norm = mcolors.BoundaryNorm(bounds, cmap.N)

    im = ax.imshow(status_matrix, cmap=cmap, norm=norm, interpolation='nearest')
    
    # Legend
    legend_elements = [
        Patch(facecolor='#2ecc71', edgecolor='black', label=f'NO CHANGE (<= {stats["change_threshold"]})'),
        Patch(facecolor='#e74c3c', edgecolor='black', label=f'CHANGE (> {stats["change_threshold"]})'),
        Patch(facecolor='#d3d3d3', edgecolor='black', label=f'UNKNOWN / CLOUD (Valid < {stats["min_common_valid_ratio"]*100:.0f}%)')
    ]
    ax.legend(handles=legend_elements, loc='center left', bbox_to_anchor=(1, 0.5))

    # Detailed Title
    total = stats['num_compared_patches'] + stats['unknown_patches']
    title_str = (
        f"Change Map: {stats['date_a']} vs {stats['date_b']}\n"
        f"Valid Patches: {stats['num_compared_patches']}/{total} "
        f"({(stats['num_compared_patches']/total*100):.1f}%)\n"
        f"Change among valid: {stats['change_percentage_among_valid']:.1f}% "
        f"({stats['changed_patches']}/{stats['num_compared_patches']})"
    )
    ax.set_title(title_str)
    ax.set_xlabel("Column (Longitude)")
    ax.set_ylabel("Row (Latitude)")

    out_file = comp_dir / "robust_change_map.png"
    plt.tight_layout()
    plt.savefig(out_file, dpi=200, bbox_inches='tight')
    print(f"Saved robust 3-class change map to: {out_file}")

if __name__ == "__main__":
    main()
