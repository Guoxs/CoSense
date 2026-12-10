# Coordinatied Participatory Sensing in Cities with Large Language Model Agents

🌐 **Project Page**: https://guoxs.github.io/CoSense/

Official code release for **CoSense** — a coordination framework powered by large language model agents for participatory sensing in cities.

![CoSense insight](paper/figs/figure1.png)

## Installation

### Requirements

- Python 3.10+
- [Conda](https://docs.conda.io/en/latest/) (recommended)
- An OpenAI-compatible LLM API endpoint (required for CoSense and SingleLLM baselines)

### Setup

```bash
# Clone the repository
git clone <repo-url>
cd CoSense

# Create and activate the conda environment
conda env create -f environment.yml
conda activate cosense
```

### Environment variables

Create a `.env` file in the project root (or export the variables in your shell):

```bash
CoSense_API_KEY=your-api-key
CoSense_BASE_URL=https://your-openai-compatible-endpoint/v1
CoSense_MODEL=gpt-4.1-mini-2025-04-14
```

For `datasets/scripts/get_area_economic_index.py`, also set:

```bash
GOOGLE_MAPS_API_KEY=your-google-maps-api-key
```

---

## Datasets

CoSense is evaluated on five cities. Each city corresponds to a folder under `datasets/`:

| City | Folder | Data source |
|------|--------|-------------|
| Beijing | `T-Drive` | Taxi GPS trajectories |
| Jakarta | `Grab-Posisi` | Ride-hailing trajectories |
| New York | `citibike_nyc` | Citi Bike trip records |
| Chicago | `divvy_chicago` | Divvy bike trip records |
| London | `london_bikes` | Santander Cycles trip records |

### Per-dataset directory layout

Each dataset folder (e.g. `datasets/T-Drive/`) contains:

```
datasets/{dataset_name}/
├── raw_data/                    # Raw input files (download from Google Drive)
│   ├── traj_data.csv            # Trajectory or OD trip records
│   └── crime_data.csv           # Raw crime incidents (where available)
├── processed_data.csv           # Standardized trip table (download or generate)
├── landuse_index/               # Per-cell land-use distribution
│   ├── landuse_distribution.csv
│   └── landuse_distribution.json
├── crime_index/                 # Per-cell crime risk scores
│   ├── crime_risk_map.csv
│   └── crime_risk_details.json
├── economic_index/              # Per-cell economic proxy index
│   └── economic_index.csv
└── problem_sets/                # Pre-generated validation problem instances
    ├── small_validation.jsonl
    ├── medium_validation.jsonl
    ├── large_validation.jsonl
    └── huge_validation.jsonl 
```

### Downloading large files

Due to size limits, the following files are **not** included in this repository and must be downloaded from Google Drive:

**[CoSense-Datasets on Google Drive](https://drive.google.com/drive/folders/1Im_PGhRydY-eGS9HDvvhxCyKSuyNVxOZ?usp=sharing)**

| Google Drive folder | Repo folder | Files to place |
|---------------------|-------------|----------------|
| Beijing | `datasets/T-Drive/` | `processed_data.csv`, `raw_data/` |
| Jakarta | `datasets/Grab-Posisi/` | `processed_data.csv`, `raw_data/`|
| New York | `datasets/citibike_nyc/` | `processed_data.csv`, `raw_data/` |
| Chicago | `datasets/divvy_chicago/` | `processed_data.csv`, `raw_data/` |
| London | `datasets/london_bikes/` | `processed_data.csv`, `raw_data/` |

After downloading, place `processed_data.csv` in the corresponding dataset folder. Place `crime_data.csv` under `raw_data/` if you plan to regenerate crime indices.

The repository already ships precomputed `landuse_index/`, `crime_index/`, `economic_index/`, and `problem_sets/` for convenience.

### Dataset preprocessing scripts (`datasets/scripts/`)

| Script | Description |
|--------|-------------|
| `process_datasets.py` | Converts raw `raw_data/traj_data.csv` into standardized `processed_data.csv`. Handles trajectory data (T-Drive, Grab-Posisi) and OD bike-share data (citibike_nyc, divvy_chicago, london_bikes). |
| `process_crime_data.py` | Bins raw `raw_data/crime_data.csv` into grid cells and outputs `crime_index/crime_risk_map.csv` and `crime_risk_details.json`. Supports T-Drive, citibike_nyc, divvy_chicago, and london_bikes. |
| `get_area_landuse_type_from_poi.py` | Queries OpenStreetMap via the Overpass API to estimate per-cell land-use distributions; writes `landuse_index/`. |
| `get_area_economic_index.py` | Queries Google Places API to build a per-cell economic proxy index; writes `economic_index/`. Requires `GOOGLE_MAPS_API_KEY`. |
| `generate_sequence_tasks.py` | Generates long-horizon sequence tasks with a fixed participant pool for continuous sensing experiments (e.g. `medium_sequence_validation.jsonl`). |
| `generate_worker_num_dataset.py` | Generates T-Drive medium worker-count sweep problem sets (`medium_w10_validation.jsonl` … `medium_w100_validation.jsonl`) for scalability analysis. |

Example:

```bash
# Process raw trajectory data into processed_data.csv
python datasets/scripts/process_datasets.py --dataset T-Drive

# Regenerate crime risk maps
python datasets/scripts/process_crime_data.py --dataset citibike_nyc
```

---

## Run

### Python scripts (`scripts/`)

| Script | Description |
|--------|-------------|
| `main.py` | Main entry point for CoSense. Supports `single` (one problem) and `batch` (sequential multi-problem runs with shared selection history). |
| `baselines_comparison.py` | Runs classical baselines (RN, TVPG, TCPG, MSA, MSAGI, GraphDP, TradMAPUS (MAS) ) and optionally SingleLLM across datasets and problem scales. |
| `test_problem_sampler.py` | Validates problem sampling across all five datasets and problem sizes. |

#### CoSense — single problem

```bash
python scripts/main.py single --dataset T-Drive --size medium --test-id 0
```

#### CoSense — batch run

```bash
python scripts/main.py batch --dataset T-Drive --size medium --problem-num 10
```

#### Dynamic instruction scenarios

CoSense supports runtime disturbances via `--instruction` and `--instruction-value` (see `INSTRUCTIONS` in `src/config.py`):

```bash
# Blocked areas
python scripts/main.py batch --dataset T-Drive --size medium \
  --instruction area_blocked --instruction-value '[[4,3]]'

# Priority sensing area
python scripts/main.py batch --dataset T-Drive --size medium \
  --instruction priority_area --instruction-value '[[7,7]]'

# Targeted data collection (e.g. high-crime or land-use)
python scripts/main.py batch --dataset T-Drive --size medium \
  --instruction specific_data_collection \
  --instruction-value '[{"type": "high-crime", "value": 0.05}]'
```

#### Baseline comparison

```bash
# One dataset and size
python scripts/baselines_comparison.py --dataset T-Drive --size small

# All datasets and sizes
python scripts/baselines_comparison.py --all
```

### Bash experiment runners (`bash/`)

These scripts wrap `scripts/main.py batch` for paper-scale experiment sweeps:

| Script | Description |
|--------|-------------|
| `exps.sh` | Main CoSense experiment runner across datasets, sizes, and instruction scenarios. |
| `exps_area_blocked.sh` | Blocked-area disturbance experiments with per-problem, per-size instruction values. |
| `exps_priority_area.sh` | Priority sensing area experiments with per-problem, per-size instruction values. |
| `exps_mid_path_visiting.sh` | Mid-path visiting constraints (worker-specific mandatory cells). |
| `exps_worker_num.sh` | Worker-count sweep on T-Drive medium (requires `generate_worker_num_dataset.py` first). |

---

## Outputs

Experiment logs and results are written under `outputs/`. The layout depends on the method:

### `outputs/llm_agents/` — CoSense runs

```
outputs/llm_agents/{dataset}/{size}/{model}/{instruction_type}/
├── CoSense.log                      # Top-level run log
├── batch_summary.json             # Aggregated metrics across all problems in the batch
├── selection_history.json         # Fairness-aware selection counts per worker
├── batch_memory.json              # Cross-problem strategy memory (if enabled)
└── #{problem_idx}_{timestamp}/    # Per-problem directory
    ├── coordinator#{idx}.log      # Coordinator agent log
    ├── problem#{idx}_participant_{worker_id}.log  # Per-participant agent logs
    └── result.json                # Full problem result (metrics, paths, config)
```

### `outputs/baselines/` — Classical baseline runs

```
outputs/baselines/
├── baseline_summary.json          # Aggregated metrics across all datasets/sizes/methods
├── results.txt                    # Human-readable summary
└── {dataset}/{size}/              # Per-dataset, per-size detailed results
```

### `outputs/single_llm/` — SingleLLM baseline runs

```
outputs/single_llm/{dataset}/{size}/problem_{idx}/
├── result.json
├── llm_interactions.json
├── llm_summary.txt
└── SingleLLM_{id}.log
```

Key fields in `result.json` include coverage metrics (covered cells, entropy, objective, cost), selected workers, refined worker paths, and LLM token usage. `batch_summary.json` reports mean and standard deviation across problems for quick comparison.

---

## Project structure

```
CoSense/
├── src/                  # Core CoSense implementation (agents, baselines, config)
├── scripts/              # Python entry points
├── bash/                 # Batch experiment shell scripts
├── datasets/             # City datasets and preprocessing scripts
├── outputs/              # Experiment logs and results
└── paper/                # Analysis notebooks and plotting scripts
```

## Citation

If you use this code, please cite our paper:

```bibtex
@article{cosense2026,
  title={Coordinated Participatory Sensing in Cities with Large Language Model Agents},
  author={Xusen Guo, Mingxing Peng, Hai Yang, Fan Zhang, Flora Salim, Jun Ma, and Yuxuan Liang*},
  journal={},
  year={2026}
}
```
