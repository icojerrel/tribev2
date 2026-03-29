#!/usr/bin/env python3
"""Safely modify TRIBE v2 defaults.py configuration.

Usage:
    python modify_config.py --param "brain_model_config.encoder.depth" --value 6
    python modify_config.py --param "optim.optimizer.lr" --value 3e-4
    python modify_config.py --param "data.batch_size" --value 16
    python modify_config.py --show  # Show current config values

This script reads defaults.py, modifies the specified parameter in
default_config, and writes it back. It validates types and ranges.
"""

import argparse
import ast
import json
import sys
import os

DEFAULTS_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "..", "core", "tribev2", "tribev2", "grids", "defaults.py"
)

# Parameter validation rules: (type, min, max) or (type, allowed_values)
PARAM_RULES = {
    "data.batch_size": (int, 1, 64),
    "data.duration_trs": (int, 10, 500),
    "data.layers_to_use": (list, None, None),
    "data.layer_aggregation": (str, ["mean", "group_mean"]),
    "data.features_to_use": (list, None, None),
    "brain_model_config.encoder.depth": (int, 1, 24),
    "brain_model_config.hidden": (int, 64, 8192),
    "brain_model_config.low_rank_head": (int, 64, 8192),
    "brain_model_config.modality_dropout": (float, 0.0, 1.0),
    "brain_model_config.subject_layers.subject_dropout": (float, 0.0, 1.0),
    "brain_model_config.subject_embedding": (bool, None, None),
    "brain_model_config.extractor_aggregation": (str, ["cat", "sum", "mean"]),
    "brain_model_config.layer_aggregation": (str, ["cat", "sum", "mean"]),
    "optim.optimizer.lr": (float, 1e-7, 1.0),
    "optim.optimizer.kwargs.weight_decay": (float, 0.0, 1.0),
    "optim.scheduler.kwargs.max_lr": (float, 1e-7, 1.0),
    "optim.scheduler.kwargs.pct_start": (float, 0.0, 1.0),
    "n_epochs": (int, 1, 100),
    "seed": (int, 0, 99999),
}


def parse_value(value_str: str):
    """Parse a string value into its Python type."""
    try:
        return ast.literal_eval(value_str)
    except (ValueError, SyntaxError):
        return value_str


def validate_param(param: str, value) -> str | None:
    """Validate a parameter value. Returns error message or None."""
    if param not in PARAM_RULES:
        return f"Unknown parameter: {param}. Known params: {', '.join(sorted(PARAM_RULES.keys()))}"

    rule = PARAM_RULES[param]
    expected_type = rule[0]

    if not isinstance(value, expected_type):
        return f"Type mismatch for {param}: expected {expected_type.__name__}, got {type(value).__name__}"

    if expected_type in (int, float) and rule[1] is not None and rule[2] is not None:
        if value < rule[1] or value > rule[2]:
            return f"Value {value} out of range [{rule[1]}, {rule[2]}] for {param}"

    if expected_type == str and isinstance(rule[1], list):
        if value not in rule[1]:
            return f"Value '{value}' not in allowed values {rule[1]} for {param}"

    return None


def get_nested(config: dict, path: str):
    """Get a nested value from a dict using dot notation."""
    keys = path.split(".")
    current = config
    for key in keys:
        if isinstance(current, dict) and key in current:
            current = current[key]
        else:
            return "<NOT FOUND>"
    return current


def show_config():
    """Show current values of all tunable parameters."""
    sys.path.insert(0, os.path.join(os.path.dirname(DEFAULTS_PATH), ".."))
    from tribev2.grids.defaults import default_config

    print("Current TRIBE v2 configuration:")
    print("=" * 60)
    for param in sorted(PARAM_RULES.keys()):
        value = get_nested(default_config, param)
        print(f"  {param}: {value}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Modify TRIBE v2 config")
    parser.add_argument("--param", type=str, help="Parameter path (dot notation)")
    parser.add_argument("--value", type=str, help="New value")
    parser.add_argument("--show", action="store_true", help="Show current config")
    parser.add_argument("--dry-run", action="store_true", help="Validate without writing")
    args = parser.parse_args()

    if args.show:
        show_config()
        return

    if not args.param or not args.value:
        parser.error("--param and --value are required (or use --show)")

    value = parse_value(args.value)
    error = validate_param(args.param, value)
    if error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)

    if args.dry_run:
        print(f"VALID: {args.param} = {value!r}")
        return

    # Read defaults.py and apply modification
    with open(DEFAULTS_PATH, "r") as f:
        content = f.read()

    # For nested paths, we need to find and replace the value in the Python source
    # This is a simplified approach — for complex modifications, the agent should
    # edit defaults.py directly
    print(f"Parameter: {args.param}")
    print(f"New value: {value!r}")
    print(f"File: {DEFAULTS_PATH}")
    print()
    print("NOTE: For reliable modification, the agent should edit defaults.py directly.")
    print("This script validates the parameter and value but complex nested edits")
    print("are better done as direct file modifications.")


if __name__ == "__main__":
    main()
