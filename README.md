# TRIBE v2 Research Platform

An autonomous brain encoding research platform that combines three powerful open-source projects:

- **[TRIBE v2](https://github.com/facebookresearch/tribev2)** (Meta AI) — Deep multimodal brain encoding model predicting fMRI responses from video, audio, and text
- **[DeerFlow](https://github.com/bytedance/deer-flow)** (ByteDance) — Super agent harness with sub-agents, memory, sandboxes, and extensible skills
- **[AutoResearch](https://github.com/karpathy/autoresearch)** (Karpathy) — Autonomous AI experiment loop that optimizes model configurations overnight

## What It Does

This platform lets an AI agent autonomously optimize TRIBE v2's brain encoding model. The agent:

1. Modifies hyperparameters and architecture choices in TRIBE v2's configuration
2. Runs training experiments on GPU
3. Evaluates results (val/pearson correlation with actual brain activity)
4. Keeps improvements, discards regressions
5. Repeats — running 100+ experiments overnight while you sleep

All orchestrated through DeerFlow's agent framework with a web dashboard for monitoring.

## Architecture

```
+---------------------------------------------------+
|              TRIBE v2 Research Platform            |
+---------------+----------------+------------------+
|   DeerFlow    |  AutoResearch  |   TRIBE v2       |
|   Frontend    |  Engine        |   Core Model     |
|   (Next.js)   |               |                  |
|               | Experiment     | FmriEncoder      |
|  Dashboard    | Loop:          | (Transformer)    |
|  Monitoring   |  1. Modify cfg |                  |
|  Skills UI    |  2. Train      | Video+Audio+Text |
|               |  3. Evaluate   |    -> fMRI       |
|               |  4. Keep/Disc  |                  |
+---------------+----------------+------------------+
|        DeerFlow Backend (FastAPI + LangGraph)     |
|        Sandbox | Sub-agents | Skills | Memory     |
+---------------------------------------------------+
```

## Quick Start

### Prerequisites

- Python 3.12+
- Node.js 22+
- NVIDIA GPU with CUDA 12.4+
- Docker (optional, for containerized deployment)

### Setup

```bash
# 1. Clone this repo
git clone https://github.com/icojerrel/tribev2.git "TRIBE v2"
cd "TRIBE v2"

# 2. Install backend dependencies
cd backend && uv sync && cd ..

# 3. Install frontend dependencies
cd frontend && pnpm install && cd ..

# 4. Configure your LLM API key
cp config.example.yaml config.yaml
# Edit config.yaml and set your ANTHROPIC_API_KEY or OPENAI_API_KEY

# 5. Set environment variables for TRIBE v2
export DATAPATH=/path/to/fmri/data
export SAVEPATH=/path/to/save/results

# 6. Start the platform
make dev
```

### Docker Setup (GPU)

```bash
# Set API keys
export ANTHROPIC_API_KEY=your-key-here

# Start all services
cd docker && docker compose up -d
```

Open `http://localhost:2026` for the dashboard.

### Start AutoResearch

In the DeerFlow chat interface, type:

> Start a TRIBE v2 autoresearch session. Focus on learning rate optimization first.

The agent will:
- Create a git branch for the experiment session
- Start running experiments autonomously
- Log results to `results.tsv`
- Keep optimizing until you stop it

## Project Structure

```
TRIBE v2/
+-- core/tribev2/          # TRIBE v2 brain encoding model (Meta AI)
+-- backend/               # DeerFlow agent backend (FastAPI + LangGraph)
+-- frontend/              # DeerFlow web dashboard (Next.js)
+-- skills/public/
|   +-- tribe-autoresearch/  # Autonomous experiment skill
|   +-- tribe-visualize/     # Brain surface visualization
|   +-- tribe-analyze/       # Results analysis + recommendations
+-- docker/                # Docker Compose with GPU support
+-- config.yaml            # Platform configuration
```

## Skills

### tribe-autoresearch
Autonomous experiment loop. Modifies TRIBE v2 config, trains, evaluates, keeps/discards, repeats.

### tribe-visualize
Renders prediction accuracy on fsaverage5 cortical surface maps. Supports comparison mode.

### tribe-analyze
Analyzes experiment history, detects plateaus, recommends next experiments.

## Tunable Parameters

| Parameter | Current | Range |
|-----------|---------|-------|
| learning_rate | 1e-4 | 1e-5 - 1e-2 |
| encoder_depth | 8 | 2-12 |
| hidden_dim | 1152 | 512-2048 |
| modality_dropout | 0.3 | 0.0-0.5 |
| batch_size | 8 | 4-32 |
| layers_to_use | [0.5, 0.75, 1.0] | subsets of [0-1.0] |
| low_rank_head | 2048 | 512-4096 |
| n_epochs | 15 | 3-20 |

## License

- TRIBE v2: CC-BY-NC-4.0
- DeerFlow: MIT
- AutoResearch: MIT
- This integration: MIT
