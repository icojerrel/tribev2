#!/usr/bin/env python3
"""Run a single TRIBE v2 experiment and output standardized results.

Usage:
    python run_experiment.py [--quick] [--study STUDY_NAME]

Outputs a standardized block:
    ---
    val_pearson:      0.4523
    peak_memory_mb:   24576.0
    n_epochs:         3
    status:           success
    ---
"""

import argparse
import sys
import os
import time
import traceback

# Add core to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "core", "tribev2"))


def run_experiment(quick: bool = False, study: str | None = None):
    """Run a TRIBE v2 experiment with the current defaults.py config."""
    try:
        import torch
        from tribev2.grids.defaults import default_config
        from tribev2.main import TribeExperiment

        config = dict(default_config)

        # Quick mode overrides
        if quick:
            config["n_epochs"] = 3
            config["data"] = dict(config["data"])
            config["data"]["duration_trs"] = 50
            config["limit_train_batches"] = 100
            config["enable_progress_bar"] = False

        # Single study override
        if study:
            config["data"] = dict(config["data"])
            config["data"]["study"] = dict(config["data"]["study"])
            config["data"]["study"]["names"] = [study]

        # Run
        start_time = time.time()
        exp = TribeExperiment(**config)
        exp.infra.clear_job()
        result = exp.run()
        elapsed = time.time() - start_time

        # Extract metrics
        val_pearson = 0.0
        if hasattr(result, "metrics"):
            val_pearson = result.metrics.get("val/pearson", 0.0)
        elif isinstance(result, dict):
            val_pearson = result.get("val/pearson", 0.0)

        peak_memory_mb = 0.0
        if torch.cuda.is_available():
            peak_memory_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)

        print("---")
        print(f"val_pearson:      {val_pearson:.6f}")
        print(f"peak_memory_mb:   {peak_memory_mb:.1f}")
        print(f"n_epochs:         {config.get('n_epochs', 'unknown')}")
        print(f"elapsed_seconds:  {elapsed:.1f}")
        print(f"status:           success")
        print("---")

    except Exception as e:
        print("---")
        print(f"val_pearson:      0.000000")
        print(f"peak_memory_mb:   0.0")
        print(f"status:           crash")
        print(f"error:            {str(e)}")
        print("---")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run a TRIBE v2 experiment")
    parser.add_argument("--quick", action="store_true", help="Quick mode: 3 epochs, reduced scope")
    parser.add_argument("--study", type=str, default=None, help="Single study name (e.g. Algonauts2025Bold)")
    args = parser.parse_args()
    run_experiment(quick=args.quick, study=args.study)
