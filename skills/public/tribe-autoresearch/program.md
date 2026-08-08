# TRIBE v2 AutoResearch Protocol

This is an autonomous experiment protocol for optimizing the TRIBE v2 brain encoding model.

## Setup

To set up a new experiment session, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `mar29`). The branch `autoresearch/tribe-<tag>` must not already exist.
2. **Create the branch**: `git checkout -b autoresearch/tribe-<tag>` from current main.
3. **Read the in-scope files**: The key files for full context:
   - `core/tribev2/tribev2/grids/defaults.py` — the configuration you modify
   - `core/tribev2/tribev2/model.py` — model architecture (modify with caution)
   - `core/tribev2/tribev2/main.py` — training pipeline (DO NOT modify)
   - `core/tribev2/tribev2/pl_module.py` — Lightning module (DO NOT modify)
4. **Choose experiment scope**:
   - **Quick mode**: `n_epochs: 3`, single study (e.g., only `Algonauts2025Bold`), `duration_trs: 50`
   - **Full mode**: `n_epochs: 10`, all studies, `duration_trs: 100`
5. **Initialize results.tsv**: Create `results.tsv` with header row. Do NOT run a baseline yet — just set up the file.
6. **Confirm and go**: Confirm setup looks good with user, then begin.

## Experimentation

Each experiment runs on GPU. The training uses PyTorch Lightning with the configuration from `defaults.py`.

**What you CAN modify:**
- `core/tribev2/tribev2/grids/defaults.py` — This is the primary file you edit. Everything in `default_config` is fair game: model architecture params, optimizer settings, data configuration, regularization, feature selection.
- `core/tribev2/tribev2/model.py` — You may modify the FmriEncoder architecture, but be careful. Structural changes need matching config updates.

**What you CANNOT modify:**
- `core/tribev2/tribev2/main.py` — Contains TribeExperiment, Data classes, and evaluation logic. Read-only.
- `core/tribev2/tribev2/pl_module.py` — Contains BrainModule (Lightning). Read-only.
- `core/tribev2/tribev2/utils.py` — Data loading utilities. Read-only.
- `core/tribev2/tribev2/studies/` — Study definitions. Read-only.

**The goal: maximize val/pearson.** This is the Pearson correlation between predicted and actual fMRI responses. Higher is better. The metric is logged by the training pipeline.

**Memory** is a soft constraint. Some increase is acceptable for meaningful val/pearson gains, but don't OOM.

**Simplicity criterion**: All else being equal, simpler is better. A small improvement that adds ugly complexity is not worth it. Removing something and getting equal or better results is a great outcome.

## Running an Experiment

```bash
# From project root
cd core/tribev2

# For quick mode (reduced scope):
python -c "
from tribev2.grids.defaults import default_config
from tribev2.main import TribeExperiment
exp = TribeExperiment(**default_config)
exp.infra.clear_job()
out = exp.run()
print(out)
" > ../../run.log 2>&1
```

**Extract results:**
```bash
grep -E "val/pearson|val_pearson|peak_memory|gpu_memory" run.log
```

If grep is empty, the run crashed. Check:
```bash
tail -n 50 run.log
```

## Output Metric

The training pipeline logs metrics via Weights & Biases and prints them. The key metric is:
```
val/pearson: 0.XXXXX
```

Higher is better. This measures how well the model predicts brain activity.

## Logging Results

When an experiment is done, log it to `results.tsv` (tab-separated).

Header and columns:
```
commit	val_pearson	memory_gb	status	description
```

1. git commit hash (short, 7 chars)
2. val_pearson achieved (e.g. 0.4523) — use 0.000000 for crashes
3. peak memory in GB, round to .1f — use 0.0 for crashes
4. status: `keep`, `discard`, or `crash`
5. short text description of what this experiment tried

Example:
```
commit	val_pearson	memory_gb	status	description
a1b2c3d	0.4200	24.0	keep	baseline (n_epochs=3, single study)
b2c3d4e	0.4350	24.2	keep	increase lr to 3e-4
c3d4e5f	0.4100	24.0	discard	reduce encoder depth to 4
d4e5f6g	0.0000	0.0	crash	hidden_dim=4096 (OOM)
```

## The Experiment Loop

The experiment runs on a dedicated branch (e.g. `autoresearch/tribe-mar29`).

LOOP FOREVER:

1. Look at the git state: the current branch/commit we're on
2. Decide on an experiment: choose a parameter to modify, or try an architectural change
3. Modify `defaults.py` (and optionally `model.py`) with the experimental idea
4. git commit with a descriptive message
5. Run the experiment: redirect all output to `run.log`
6. Read out the results: extract val/pearson and peak memory
7. If the grep output is empty, the run crashed. Read `tail -n 50 run.log` for the traceback. Attempt a fix if simple. Otherwise discard.
8. Record the results in results.tsv
9. If val/pearson improved (higher), you "advance" the branch — keep the commit
10. If val/pearson is equal or worse, `git reset --hard HEAD~1` to discard

## Experiment Ideas (Ordered by Expected Impact)

### Phase 1: Learning Rate Sweep
- Try lr = 5e-5, 1e-4, 3e-4, 5e-4, 1e-3
- Try different max_lr values for OneCycleLR
- Try different pct_start warmup ratios

### Phase 2: Architecture Tuning
- Vary encoder depth: 4, 6, 8, 10, 12
- Vary hidden dim: 512, 768, 1024, 1152, 1536, 2048
- Vary low_rank_head: 512, 1024, 2048, 4096
- Try combiner: {"name": "MLP", "hidden": 1024}
- Enable subject_embedding: True

### Phase 3: Regularization
- modality_dropout: 0.0, 0.1, 0.2, 0.3, 0.4, 0.5
- subject_dropout: 0.0, 0.05, 0.1, 0.2, 0.3
- weight_decay: 0.0, 0.01, 0.05, 0.1

### Phase 4: Feature Engineering
- layers_to_use: try [1.0], [0.75, 1.0], [0.5, 0.75, 1.0], [0.25, 0.5, 0.75, 1.0]
- layer_aggregation: "mean" vs "group_mean"
- features_to_use: ["text","audio","video"], ["text","video"], ["text","audio"]

### Phase 5: Combined Optimizations
- Combine the best settings from phases 1-4
- Fine-tune the combined configuration

## NEVER STOP

Once the experiment loop has begun, do NOT pause to ask the human if you should continue. Do NOT ask "should I keep going?" or "is this a good stopping point?". The human might be asleep or away. You are autonomous. If you run out of ideas, think harder — re-read the model code, try combining previous near-misses, try more radical changes. The loop runs until the human interrupts you.
