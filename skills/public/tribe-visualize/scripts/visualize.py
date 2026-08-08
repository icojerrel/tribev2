#!/usr/bin/env python3
"""Visualize TRIBE v2 brain predictions on cortical surface.

Usage:
    python visualize.py --predictions preds.npy --ground-truth gt.npy --output map.png
    python visualize.py --results-tsv results.tsv --output progress.png --mode progress
"""

import argparse
import sys
import os

import numpy as np


def compute_pearson_per_vertex(predictions: np.ndarray, ground_truth: np.ndarray) -> np.ndarray:
    """Compute Pearson correlation per vertex (across timepoints).

    Args:
        predictions: (T, V) array of predicted fMRI
        ground_truth: (T, V) array of actual fMRI

    Returns:
        (V,) array of Pearson correlations per vertex
    """
    # Demean
    pred_centered = predictions - predictions.mean(axis=0, keepdims=True)
    gt_centered = ground_truth - ground_truth.mean(axis=0, keepdims=True)

    # Pearson correlation per vertex
    numerator = (pred_centered * gt_centered).sum(axis=0)
    denominator = np.sqrt((pred_centered ** 2).sum(axis=0) * (gt_centered ** 2).sum(axis=0))
    denominator = np.maximum(denominator, 1e-10)  # avoid division by zero

    return numerator / denominator


def plot_cortical_map(vertex_data: np.ndarray, output_path: str, title: str = "TRIBE v2 Prediction Accuracy"):
    """Render vertex data on fsaverage5 cortical surface.

    Args:
        vertex_data: (V,) array — one value per vertex on fsaverage5
        output_path: path to save the figure
        title: figure title
    """
    try:
        from nilearn import plotting, datasets
        import matplotlib.pyplot as plt

        fsaverage = datasets.fetch_surf_fsaverage(mesh="fsaverage5")

        fig, axes = plt.subplots(1, 2, figsize=(16, 6), subplot_kw={"projection": "3d"})

        n_vertices_lh = 10242  # fsaverage5 left hemisphere

        # Split into hemispheres
        lh_data = vertex_data[:n_vertices_lh] if len(vertex_data) > n_vertices_lh else vertex_data
        rh_data = vertex_data[n_vertices_lh:] if len(vertex_data) > n_vertices_lh else vertex_data

        for i, (hemi, data, mesh_key) in enumerate([
            ("left", lh_data, "pial_left"),
            ("right", rh_data, "pial_right"),
        ]):
            plotting.plot_surf_stat_map(
                fsaverage[mesh_key],
                data,
                hemi=hemi,
                title=f"{title} ({hemi})",
                colorbar=True,
                cmap="RdYlBu_r",
                vmax=max(0.5, float(np.percentile(vertex_data[vertex_data > 0], 95))) if (vertex_data > 0).any() else 0.5,
                threshold=0.01,
                figure=fig,
                axes=axes[i],
            )

        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved cortical map to {output_path}")

    except ImportError as e:
        print(f"Missing dependency for brain visualization: {e}")
        print("Install with: pip install nilearn nibabel matplotlib")
        # Fallback: save raw data
        fallback_path = output_path.replace(".png", ".npy")
        np.save(fallback_path, vertex_data)
        print(f"Saved raw vertex data to {fallback_path}")


def plot_experiment_progress(results_tsv: str, output_path: str):
    """Plot experiment progress from results.tsv."""
    try:
        import matplotlib.pyplot as plt

        commits = []
        pearsons = []
        statuses = []

        with open(results_tsv, "r") as f:
            header = f.readline()
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) >= 4:
                    commits.append(parts[0][:7])
                    pearsons.append(float(parts[1]))
                    statuses.append(parts[3])

        if not commits:
            print("No experiments found in results.tsv")
            return

        fig, ax = plt.subplots(figsize=(14, 6))

        colors = ["green" if s == "keep" else "red" if s == "crash" else "gray" for s in statuses]
        ax.bar(range(len(commits)), pearsons, color=colors, alpha=0.7)
        ax.set_xticks(range(len(commits)))
        ax.set_xticklabels(commits, rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("val/pearson")
        ax.set_title("TRIBE v2 AutoResearch Progress")
        ax.axhline(y=max(pearsons) if pearsons else 0, color="blue", linestyle="--", alpha=0.5, label="Best")
        ax.legend()

        # Add running best line
        running_best = []
        best = 0.0
        for p in pearsons:
            best = max(best, p)
            running_best.append(best)
        ax.plot(range(len(running_best)), running_best, "b-", alpha=0.5, linewidth=2)

        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        print(f"Saved progress chart to {output_path}")

    except ImportError:
        print("matplotlib required for progress chart. Install with: pip install matplotlib")


def main():
    parser = argparse.ArgumentParser(description="Visualize TRIBE v2 results")
    parser.add_argument("--predictions", type=str, help="Path to predictions .npy file")
    parser.add_argument("--ground-truth", type=str, help="Path to ground truth .npy file")
    parser.add_argument("--predictions-a", type=str, help="Predictions from experiment A (compare mode)")
    parser.add_argument("--predictions-b", type=str, help="Predictions from experiment B (compare mode)")
    parser.add_argument("--results-tsv", type=str, help="Path to results.tsv (progress mode)")
    parser.add_argument("--output", type=str, required=True, help="Output image path")
    parser.add_argument("--mode", choices=["single", "compare", "progress"], default="single")
    parser.add_argument("--title", type=str, default="TRIBE v2 Prediction Accuracy")
    args = parser.parse_args()

    if args.mode == "progress":
        if not args.results_tsv:
            parser.error("--results-tsv required for progress mode")
        plot_experiment_progress(args.results_tsv, args.output)

    elif args.mode == "compare":
        if not all([args.predictions_a, args.predictions_b, args.ground_truth]):
            parser.error("--predictions-a, --predictions-b, and --ground-truth required for compare mode")
        gt = np.load(args.ground_truth)
        corr_a = compute_pearson_per_vertex(np.load(args.predictions_a), gt)
        corr_b = compute_pearson_per_vertex(np.load(args.predictions_b), gt)
        diff = corr_b - corr_a
        plot_cortical_map(diff, args.output, title="Improvement (B - A)")

    else:  # single
        if not all([args.predictions, args.ground_truth]):
            parser.error("--predictions and --ground-truth required for single mode")
        preds = np.load(args.predictions)
        gt = np.load(args.ground_truth)
        correlations = compute_pearson_per_vertex(preds, gt)
        plot_cortical_map(correlations, args.output, title=args.title)


if __name__ == "__main__":
    main()
