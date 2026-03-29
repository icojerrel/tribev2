#!/usr/bin/env python3
"""Parse TRIBE v2 experiment results from run.log.

Usage:
    python parse_results.py run.log
    python parse_results.py run.log --format tsv --commit abc1234 --description "increased lr to 3e-4"

Extracts val_pearson and peak_memory from the standardized output block.
"""

import argparse
import re
import sys


def parse_log(log_path: str) -> dict:
    """Parse a run.log file and extract metrics."""
    results = {
        "val_pearson": 0.0,
        "peak_memory_mb": 0.0,
        "status": "crash",
        "error": None,
        "elapsed_seconds": 0.0,
    }

    try:
        with open(log_path, "r") as f:
            content = f.read()
    except FileNotFoundError:
        results["error"] = f"Log file not found: {log_path}"
        return results

    # Try standardized output format first (from run_experiment.py)
    for line in content.split("\n"):
        line = line.strip()
        if line.startswith("val_pearson:"):
            try:
                results["val_pearson"] = float(line.split(":")[1].strip())
            except (ValueError, IndexError):
                pass
        elif line.startswith("peak_memory_mb:"):
            try:
                results["peak_memory_mb"] = float(line.split(":")[1].strip())
            except (ValueError, IndexError):
                pass
        elif line.startswith("status:"):
            results["status"] = line.split(":")[1].strip()
        elif line.startswith("error:"):
            results["error"] = line.split(":", 1)[1].strip()
        elif line.startswith("elapsed_seconds:"):
            try:
                results["elapsed_seconds"] = float(line.split(":")[1].strip())
            except (ValueError, IndexError):
                pass

    # Fallback: try to parse PyTorch Lightning / W&B style logs
    if results["val_pearson"] == 0.0:
        # Look for val/pearson in various formats
        patterns = [
            r"val/pearson[:\s]+([0-9.]+)",
            r"val_pearson[:\s]+([0-9.]+)",
            r"'val/pearson':\s*([0-9.]+)",
        ]
        for pattern in patterns:
            match = re.search(pattern, content)
            if match:
                results["val_pearson"] = float(match.group(1))
                results["status"] = "success"
                break

    # Look for memory usage
    if results["peak_memory_mb"] == 0.0:
        mem_patterns = [
            r"peak_memory_mb[:\s]+([0-9.]+)",
            r"gpu_memory[:\s]+([0-9.]+)",
            r"max_memory_allocated[:\s]+([0-9.]+)",
        ]
        for pattern in mem_patterns:
            match = re.search(pattern, content)
            if match:
                results["peak_memory_mb"] = float(match.group(1))
                break

    return results


def main():
    parser = argparse.ArgumentParser(description="Parse TRIBE v2 experiment results")
    parser.add_argument("log_file", help="Path to run.log")
    parser.add_argument("--format", choices=["json", "tsv", "human"], default="human")
    parser.add_argument("--commit", type=str, default="unknown", help="Git commit hash")
    parser.add_argument("--description", type=str, default="", help="Experiment description")
    args = parser.parse_args()

    results = parse_log(args.log_file)

    if args.format == "json":
        import json
        print(json.dumps(results, indent=2))

    elif args.format == "tsv":
        memory_gb = results["peak_memory_mb"] / 1024
        status = "keep" if results["status"] == "success" else "crash"
        print(f"{args.commit}\t{results['val_pearson']:.6f}\t{memory_gb:.1f}\t{status}\t{args.description}")

    else:  # human
        print(f"val/pearson:    {results['val_pearson']:.6f}")
        print(f"peak memory:   {results['peak_memory_mb']:.1f} MB ({results['peak_memory_mb']/1024:.1f} GB)")
        print(f"status:        {results['status']}")
        print(f"elapsed:       {results['elapsed_seconds']:.1f}s")
        if results["error"]:
            print(f"error:         {results['error']}")


if __name__ == "__main__":
    main()
