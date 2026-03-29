#!/usr/bin/env python3
"""Analyze TRIBE v2 experiment results and recommend next steps.

Usage:
    python analyze.py --results results.tsv --mode summary
    python analyze.py --results results.tsv --mode recommend
    python analyze.py --results results.tsv --mode impact
"""

import argparse
import sys
from dataclasses import dataclass


@dataclass
class Experiment:
    commit: str
    val_pearson: float
    memory_gb: float
    status: str
    description: str


def load_results(path: str) -> list[Experiment]:
    """Load experiments from results.tsv."""
    experiments = []
    with open(path, "r") as f:
        header = f.readline()
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 5:
                experiments.append(Experiment(
                    commit=parts[0],
                    val_pearson=float(parts[1]),
                    memory_gb=float(parts[2]),
                    status=parts[3],
                    description=parts[4] if len(parts) > 4 else "",
                ))
    return experiments


def summary(experiments: list[Experiment]):
    """Print a summary of all experiments."""
    if not experiments:
        print("No experiments found.")
        return

    kept = [e for e in experiments if e.status == "keep"]
    discarded = [e for e in experiments if e.status == "discard"]
    crashed = [e for e in experiments if e.status == "crash"]

    best = max(experiments, key=lambda e: e.val_pearson)
    worst_non_crash = min((e for e in experiments if e.status != "crash"), key=lambda e: e.val_pearson, default=None)

    print("=" * 70)
    print("TRIBE v2 AutoResearch Summary")
    print("=" * 70)
    print(f"Total experiments:  {len(experiments)}")
    print(f"  Kept:             {len(kept)}")
    print(f"  Discarded:        {len(discarded)}")
    print(f"  Crashed:          {len(crashed)}")
    print()
    print(f"Best val/pearson:   {best.val_pearson:.6f} ({best.commit}: {best.description})")
    if worst_non_crash:
        print(f"Worst val/pearson:  {worst_non_crash.val_pearson:.6f} ({worst_non_crash.commit}: {worst_non_crash.description})")
    print(f"Avg memory (kept):  {sum(e.memory_gb for e in kept) / len(kept):.1f} GB" if kept else "")
    print()

    # Progress tracking
    if len(kept) >= 2:
        first_kept = kept[0].val_pearson
        last_kept = kept[-1].val_pearson
        improvement = last_kept - first_kept
        print(f"Total improvement:  {improvement:+.6f} ({improvement/first_kept*100:+.2f}%)" if first_kept > 0 else "")

    # Recent trend (last 5 experiments)
    recent = experiments[-5:]
    recent_kept = [e for e in recent if e.status == "keep"]
    recent_discarded = [e for e in recent if e.status == "discard"]
    print(f"\nLast 5 experiments: {len(recent_kept)} kept, {len(recent_discarded)} discarded")

    if len(recent_discarded) >= 4:
        print("WARNING: Most recent experiments are being discarded. Consider changing strategy.")

    print()
    print("Kept experiments (chronological):")
    print("-" * 70)
    for e in kept:
        print(f"  {e.commit}  {e.val_pearson:.6f}  {e.memory_gb:.1f}GB  {e.description}")


def recommend(experiments: list[Experiment]):
    """Recommend next experiment based on history."""
    if not experiments:
        print("No experiments yet. Start with a baseline run.")
        return

    kept = [e for e in experiments if e.status == "keep"]
    best = max(experiments, key=lambda e: e.val_pearson) if experiments else None
    descriptions = [e.description.lower() for e in experiments]

    print("=" * 70)
    print("Recommended Next Experiments")
    print("=" * 70)

    recommendations = []

    # Check what has been tried
    tried_lr = any("lr" in d or "learning rate" in d for d in descriptions)
    tried_depth = any("depth" in d for d in descriptions)
    tried_hidden = any("hidden" in d for d in descriptions)
    tried_dropout = any("dropout" in d for d in descriptions)
    tried_layers = any("layers_to_use" in d or "layer" in d for d in descriptions)
    tried_decay = any("weight_decay" in d or "decay" in d for d in descriptions)

    if not tried_lr:
        recommendations.append("1. LEARNING RATE SWEEP (highest expected impact)")
        recommendations.append("   Try: lr=5e-5, 1e-4, 3e-4, 5e-4, 1e-3")
    elif not tried_depth:
        recommendations.append("1. ENCODER DEPTH SEARCH")
        recommendations.append("   Try: depth=4, 6, 8, 10, 12")
    elif not tried_hidden:
        recommendations.append("1. HIDDEN DIMENSION SEARCH")
        recommendations.append("   Try: hidden=512, 768, 1024, 1536, 2048")
    elif not tried_dropout:
        recommendations.append("1. DROPOUT OPTIMIZATION")
        recommendations.append("   Try: modality_dropout=0.0, 0.1, 0.2, 0.4, 0.5")
    elif not tried_layers:
        recommendations.append("1. LAYER SELECTION")
        recommendations.append("   Try: layers_to_use=[1.0], [0.75,1.0], [0.5,0.75,1.0], [0.25,0.5,0.75,1.0]")
    elif not tried_decay:
        recommendations.append("1. WEIGHT DECAY")
        recommendations.append("   Try: weight_decay=0.01, 0.05, 0.1")
    else:
        recommendations.append("1. COMBINE BEST SETTINGS from previous experiments")
        recommendations.append("   Take the best lr, depth, hidden, dropout, and layer settings and combine them")

    # Check for plateau
    if len(kept) >= 5:
        recent_improvements = [kept[i].val_pearson - kept[i-1].val_pearson for i in range(max(1, len(kept)-3), len(kept))]
        if all(imp < 0.001 for imp in recent_improvements):
            recommendations.append("\n2. PLATEAU DETECTED - Consider more radical changes:")
            recommendations.append("   - Try a different optimizer (AdamW, SGD)")
            recommendations.append("   - Enable subject_embedding=True")
            recommendations.append("   - Add a combiner MLP")
            recommendations.append("   - Try different feature combinations")

    for r in recommendations:
        print(r)


def impact_analysis(experiments: list[Experiment]):
    """Analyze which parameter changes had the most impact."""
    if len(experiments) < 2:
        print("Need at least 2 experiments for impact analysis.")
        return

    print("=" * 70)
    print("Parameter Impact Analysis")
    print("=" * 70)

    baseline = experiments[0]
    print(f"\nBaseline: {baseline.val_pearson:.6f} ({baseline.description})")
    print()

    # Sort by improvement over baseline
    deltas = []
    for e in experiments[1:]:
        if e.status != "crash":
            delta = e.val_pearson - baseline.val_pearson
            deltas.append((delta, e))

    deltas.sort(key=lambda x: x[0], reverse=True)

    print("Top improvements over baseline:")
    for delta, e in deltas[:10]:
        marker = "+" if delta > 0 else ""
        print(f"  {marker}{delta:.6f}  {e.commit}  {e.description}")

    if any(d < 0 for d, _ in deltas):
        print("\nTop degradations from baseline:")
        for delta, e in deltas[-5:]:
            if delta < 0:
                print(f"  {delta:.6f}  {e.commit}  {e.description}")


def main():
    parser = argparse.ArgumentParser(description="Analyze TRIBE v2 experiments")
    parser.add_argument("--results", type=str, required=True, help="Path to results.tsv")
    parser.add_argument("--mode", choices=["summary", "recommend", "impact"], default="summary")
    args = parser.parse_args()

    experiments = load_results(args.results)

    if args.mode == "summary":
        summary(experiments)
    elif args.mode == "recommend":
        recommend(experiments)
    elif args.mode == "impact":
        impact_analysis(experiments)


if __name__ == "__main__":
    main()
