"""TRIBE v2 experiment tools for DeerFlow agent integration.

These tools allow the DeerFlow agent to run, monitor, and analyze
TRIBE v2 brain encoding model experiments.
"""

import json
import os
import subprocess
import time
from pathlib import Path

from langchain.tools import tool

# Resolve project root (4 levels up from this file)
PROJECT_ROOT = Path(__file__).resolve().parents[6]
CORE_DIR = PROJECT_ROOT / "core" / "tribev2"
SKILLS_DIR = PROJECT_ROOT / "skills" / "public" / "tribe-autoresearch"
RESULTS_TSV = PROJECT_ROOT / "results.tsv"


@tool
def run_tribe_experiment(
    quick: bool = True,
    study: str = "",
    timeout_minutes: int = 30,
) -> str:
    """Run a TRIBE v2 brain encoding experiment with current configuration.

    This starts a training run using the settings in core/tribev2/tribev2/grids/defaults.py.
    Results are printed in a standardized format with val_pearson and peak_memory_mb.

    Args:
        quick: If True, runs a quick experiment (3 epochs, reduced scope). Default True.
        study: Specific study name to use (e.g., "Algonauts2025Bold"). Empty for all studies.
        timeout_minutes: Maximum runtime in minutes before killing the experiment.

    Returns:
        Experiment results including val_pearson, peak_memory_mb, and status.
    """
    script = SKILLS_DIR / "scripts" / "run_experiment.py"
    cmd = ["python", str(script)]

    if quick:
        cmd.append("--quick")
    if study:
        cmd.extend(["--study", study])

    log_path = PROJECT_ROOT / "run.log"

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_minutes * 60,
            cwd=str(CORE_DIR),
            env={**os.environ, "PYTHONPATH": str(CORE_DIR)},
        )

        # Save full output to log
        with open(log_path, "w") as f:
            f.write(result.stdout)
            if result.stderr:
                f.write("\n--- STDERR ---\n")
                f.write(result.stderr)

        # Extract results from stdout
        output = result.stdout
        if "val_pearson:" in output:
            return output
        else:
            return f"Experiment may have failed. Return code: {result.returncode}\nLast 20 lines:\n{chr(10).join(output.split(chr(10))[-20:])}"

    except subprocess.TimeoutExpired:
        return f"Experiment timed out after {timeout_minutes} minutes. Check run.log for partial results."
    except Exception as e:
        return f"Error running experiment: {e}"


@tool
def check_experiment_status() -> str:
    """Check the status of the current/last experiment by reading run.log.

    Returns:
        Current experiment status, including any available metrics or errors.
    """
    log_path = PROJECT_ROOT / "run.log"

    if not log_path.exists():
        return "No experiment log found. Run an experiment first."

    try:
        with open(log_path, "r") as f:
            content = f.read()

        # Check if experiment completed
        if "val_pearson:" in content:
            # Extract the results block
            lines = content.split("\n")
            result_lines = []
            in_block = False
            for line in lines:
                if line.strip() == "---":
                    in_block = not in_block
                    continue
                if in_block:
                    result_lines.append(line)

            if result_lines:
                return "Experiment COMPLETED:\n" + "\n".join(result_lines)

        # Check for errors
        if "Error" in content or "Traceback" in content:
            last_lines = content.split("\n")[-30:]
            return "Experiment FAILED:\n" + "\n".join(last_lines)

        # Still running or unclear
        last_lines = content.split("\n")[-10:]
        return "Experiment status UNKNOWN (may still be running):\n" + "\n".join(last_lines)

    except Exception as e:
        return f"Error reading log: {e}"


@tool
def get_experiment_results(last_n: int = 10) -> str:
    """Get recent experiment results from results.tsv.

    Args:
        last_n: Number of recent experiments to show. Default 10.

    Returns:
        Table of recent experiment results with val_pearson, memory, status, and description.
    """
    if not RESULTS_TSV.exists():
        return "No results.tsv found. No experiments have been logged yet."

    try:
        with open(RESULTS_TSV, "r") as f:
            lines = f.readlines()

        if len(lines) <= 1:
            return "No experiments logged yet (only header row)."

        header = lines[0].strip()
        experiments = lines[1:]

        # Get last N
        recent = experiments[-last_n:] if len(experiments) > last_n else experiments

        result = f"Last {len(recent)} experiments:\n{header}\n"
        result += "-" * 80 + "\n"

        best_pearson = 0.0
        for line in recent:
            result += line
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                try:
                    pearson = float(parts[1])
                    best_pearson = max(best_pearson, pearson)
                except ValueError:
                    pass

        result += f"\nBest val/pearson so far: {best_pearson:.6f}"
        result += f"\nTotal experiments: {len(experiments)}"

        return result

    except Exception as e:
        return f"Error reading results: {e}"


@tool
def modify_tribe_config(param_path: str, new_value: str) -> str:
    """Validate a TRIBE v2 configuration parameter change.

    This validates the parameter name and value type/range before the agent
    edits defaults.py directly.

    Args:
        param_path: Dot-notation path to the parameter (e.g., "brain_model_config.encoder.depth")
        new_value: New value as a string (will be parsed to appropriate Python type)

    Returns:
        Validation result — either confirmation that the change is valid, or an error message.
    """
    script = SKILLS_DIR / "scripts" / "modify_config.py"

    try:
        result = subprocess.run(
            ["python", str(script), "--param", param_path, "--value", new_value, "--dry-run"],
            capture_output=True,
            text=True,
            timeout=30,
        )

        if result.returncode == 0:
            return f"VALID: {param_path} = {new_value}\nYou can now edit defaults.py to apply this change."
        else:
            return f"INVALID: {result.stderr.strip()}"

    except Exception as e:
        return f"Validation error: {e}"


# Export tools for DeerFlow config.yaml registration
run_tribe_experiment_tool = run_tribe_experiment
check_experiment_status_tool = check_experiment_status
get_experiment_results_tool = get_experiment_results
modify_tribe_config_tool = modify_tribe_config
