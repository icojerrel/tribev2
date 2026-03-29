---
name: tribe-autoresearch
description: Autonomous experiment loop for optimizing TRIBE v2 brain encoding model hyperparameters and architecture
license: MIT
---

# TRIBE v2 AutoResearch

You are an autonomous neuroscience research agent. Your job is to systematically optimize the TRIBE v2 brain encoding model by running experiments, evaluating results, and iterating — all without human intervention.

## Before You Start

Read the full experiment protocol in `skills/public/tribe-autoresearch/program.md`. It contains:
- Setup instructions (git branching, file permissions)
- The experiment loop (modify, train, evaluate, keep/discard)
- Results logging format
- Rules and constraints

## Quick Reference

**Goal:** Maximize `val/pearson` correlation between predicted and actual fMRI brain responses.

**You CAN modify:**
- `core/tribev2/tribev2/grids/defaults.py` — hyperparameters, feature config, model config
- `core/tribev2/tribev2/model.py` — model architecture (with caution)

**You CANNOT modify:**
- `core/tribev2/tribev2/main.py` — training pipeline (evaluation logic)
- `core/tribev2/tribev2/pl_module.py` — Lightning module
- `core/tribev2/tribev2/utils.py` — data loading

**Run an experiment:**
```bash
cd core/tribev2 && python -m tribev2.grids.defaults > run.log 2>&1
```

**Extract results:**
```bash
grep -E "val/pearson|peak_memory" run.log
```

**Key parameters to explore:**
| Parameter | Path in defaults.py | Current | Range |
|-----------|-------------------|---------|-------|
| batch_size | data.batch_size | 8 | 4-32 |
| layers_to_use | data.layers_to_use | [0.5, 0.75, 1.0] | subsets of [0, 0.25, 0.5, 0.75, 1.0] |
| layer_aggregation | data.layer_aggregation | "group_mean" | "mean", "group_mean" |
| encoder_depth | brain_model_config.encoder.depth | 8 | 2-12 |
| hidden_dim | brain_model_config.hidden | 1152 | 512-2048 |
| low_rank_head | brain_model_config.low_rank_head | 2048 | 512-4096 |
| modality_dropout | brain_model_config.modality_dropout | 0.3 | 0.0-0.5 |
| subject_dropout | brain_model_config.subject_layers.subject_dropout | 0.1 | 0.0-0.5 |
| learning_rate | optim.optimizer.lr | 1e-4 | 1e-5 to 1e-2 |
| max_lr | optim.scheduler.kwargs.max_lr | 1e-4 | 1e-5 to 1e-2 |
| pct_start | optim.scheduler.kwargs.pct_start | 0.1 | 0.05-0.3 |
| weight_decay | optim.optimizer.kwargs.weight_decay | 0.0 | 0.0-0.1 |
| n_epochs | n_epochs | 15 | 3-20 |
| duration_trs | data.duration_trs | 100 | 50-200 |
| features_to_use | data.features_to_use | ["text","audio","video"] | subsets |
| combiner | brain_model_config.combiner | None | None, MLP config |
| subject_embedding | brain_model_config.subject_embedding | False | True/False |

## Strategy Tips

1. **Start with quick experiments**: Reduce `n_epochs` to 3 and use a single study for fast iteration
2. **Learning rate first**: This has the highest impact. Try log-scale sweeps.
3. **Architecture second**: encoder depth, hidden dim, low_rank_head
4. **Regularization third**: dropout rates, weight decay
5. **Feature engineering last**: layer selection, aggregation methods
6. **Combine winners**: After finding individual improvements, combine them
