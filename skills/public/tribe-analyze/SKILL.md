---
name: tribe-analyze
description: Analyze TRIBE v2 experiment results and recommend next experiments
license: MIT
---

# TRIBE v2 Results Analysis

Analyze experiment results from the AutoResearch loop to identify patterns, recommend next experiments, and generate summary reports.

## Capabilities

1. **Results Summary** — Parse results.tsv and generate human-readable summary
2. **Parameter Impact Analysis** — Identify which parameters have the most impact on val/pearson
3. **Trend Detection** — Detect whether improvements are plateauing
4. **Next Experiment Recommendation** — Based on results history, suggest promising parameter combinations
5. **Ablation Analysis** — Compare experiments that differ by a single parameter

## Usage

### Generate experiment summary
```bash
python skills/public/tribe-analyze/scripts/analyze.py --results results.tsv --mode summary
```

### Recommend next experiment
```bash
python skills/public/tribe-analyze/scripts/analyze.py --results results.tsv --mode recommend
```

### Parameter impact analysis
```bash
python skills/public/tribe-analyze/scripts/analyze.py --results results.tsv --mode impact
```

## Integration

The autoresearch agent should invoke this skill periodically (e.g., every 10 experiments) to get a fresh analysis and refine its search strategy.
