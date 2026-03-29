---
name: tribe-visualize
description: Visualize TRIBE v2 brain prediction results on cortical surface maps
license: MIT
---

# TRIBE v2 Brain Visualization

Generate brain surface visualizations of TRIBE v2 model predictions and performance maps.

## Capabilities

1. **Cortical Surface Maps** — Render prediction accuracy (Pearson correlation) projected onto the fsaverage5 brain mesh
2. **ROI Analysis** — Show performance per brain region (visual cortex, auditory cortex, language areas, etc.)
3. **Comparison Maps** — Compare two model configurations side-by-side
4. **Prediction vs Ground Truth** — Visualize predicted vs actual fMRI responses for specific stimuli

## Usage

### Generate a cortical accuracy map
```bash
python skills/public/tribe-visualize/scripts/visualize.py \
    --predictions predictions.npy \
    --ground-truth ground_truth.npy \
    --output brain_map.png \
    --metric pearson
```

### Compare two experiments
```bash
python skills/public/tribe-visualize/scripts/visualize.py \
    --predictions-a exp1_predictions.npy \
    --predictions-b exp2_predictions.npy \
    --ground-truth ground_truth.npy \
    --output comparison.png \
    --mode compare
```

## Dependencies

Requires: nibabel, nilearn, matplotlib, numpy (all optional deps of TRIBE v2).

## Integration with AutoResearch

After each experiment, the autoresearch agent can invoke this skill to generate a visualization of the brain regions where the model improved or degraded. This helps the agent make more informed decisions about which parameters to tune next.
