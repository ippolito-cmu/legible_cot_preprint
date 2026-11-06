# Measuring Weak-to-Strong Legibility of Reasoning Models

Code for the NeurIPS 2026 paper *Measuring Weak-to-Strong Legibility of Reasoning Models*.

The paper asks how well a weak model can follow a stronger model's reasoning. A strong "reasoner" writes a reasoning
trace for a problem. A weak "recipient" model is shown growing prefixes of that trace and asked to finish the problem.
How quickly the recipient's accuracy rises with the prefix is the trace's **transfer utility**.

## Two ways to use this repository

1. **Check the paper's tables.** Download the data bundle (see below) and run one script on a CPU machine:

   ```bash
   export LEGIVAL_DATA_ROOT=/path/to/bundle/data    # merged DB expected at $LEGIVAL_DATA_ROOT/db/traces_paper_full.db
   bash analysis/reproduce_paper_tables.sh 16        # 16 = worker processes; about 40 minutes
   ```

   Tables are written to `regenerated/tex/`.

2. **Regenerate the data.** Run the stages in `launch/` in order, from `01` to `09`. This needs GPUs and, for some stages,
   API keys.

## Layout

Folders follow the order in which the data was produced.

| stage | launcher | code | paper |
|---|---|---|---|
| 1. datasets (MATH, GPQA, LSAT-AR) | `launch/01_prepare_data.sh` | `src/scripts/prepare_datasets.py` | §4 |
| 2. reasoning traces | `launch/02_generate_traces.sh` | `src/scripts/generate_traces.py`, `src/api_generation/` | §4, App. A |
| 3. length, redundancy, backtracking | `launch/03_efficiency.sh`, `launch/03b_backtracking.sh` | `src/scripts/analyze_*.py` | §5, App. A |
| 4. transfer-utility rollouts | `launch/04_transfer_utility.sh` | `src/scripts/pedagogical_utility.py` | §3, §5 |
| 5. database | `launch/05_migrate_db.sh` | `migrate_database.py` | |
| 6. scores and rankings | `launch/06_scoring_suite.sh`, `launch/06b_scoring_suite_paper_runs.sh` | `src/scripts/scoring_suite_unified.py` | Table 1, App. D, E |
| 7–8. monitor experiments | `launch/07_monitor_pools.sh`, `launch/08_run_monitor.sh` | `monitor/` | §5.3, App. B |
| 9. appendix experiments | `launch/09_appendix.sh` | `appendix/` | App. A, D |
| tables and figures | `analysis/reproduce_paper_tables.sh` | `analysis/scripts/` | all |

```
launch/      one script per stage; each runs under SLURM (sbatch) or plain bash
src/         pipeline code: datasets, trace generation, metrics, transfer utility, scoring
  utils/       prompts, answer extraction, graders
  viz/         database schema and loading helpers
migrate_database.py   collects all stage outputs into one SQLite database
monitor/     weak models as monitors of injected and natural errors (App. B)
appendix/    stronger and reasoning recipients, three-judge backtracking panel (App. A, D)
analysis/    turns stored results into the paper's tables and figures
  scripts/     one script per table or figure group
  lib/         shared helpers
  paths.py     every input and output location (see "Configuration")
```

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# The answer-leakage detector (google/gemma-4-12b-it) needs a separate environment:
python3.12 -m venv .venv-detector && .venv-detector/bin/pip install -r requirements-detector.txt
```

API keys are read from the environment:

| variable | used for |
|---|---|
| `HF_TOKEN` | gated models (Llama) and the gated GPQA dataset |
| `GEMINI_API_KEY` | backtracking judge, judge panel, GPQA/LSAT error injection |
| `FIREWORKS_API_KEY` | API-served reasoners (`src/api_generation/`) |

Run launchers from the repository root. Add your cluster's own SLURM options:

```bash
MODEL=Qwen/QwQ-32B DATASET=math sbatch --partition=<partition> launch/02_generate_traces.sh
MODEL=Qwen/QwQ-32B DATASET=math bash launch/02_generate_traces.sh      # same, without SLURM
```

## Configuration

Stages 1–6 read and write `./outputs/`. The other stages resolve paths through `analysis/paths.py`:

| variable | meaning | default |
|---|---|---|
| `LEGIVAL_DATA_ROOT` | root of the data: the bundle's `data/` (layout under "Data"); stages 7–9 write their results under it | `./data` |
| `LEGIVAL_DB` | SQLite database (for a database you built with stages 1–5: `outputs/traces.db`) | `$LEGIVAL_DATA_ROOT/db/traces_paper_full.db` |
| `LEGIVAL_OUT_ROOT` | where regenerated tables, results and logs go | `./regenerated` |
| `LEGIVAL_PAPER_TEX` | optional: a folder of reference `.tex` tables; their captions are copied into the regenerated tables | unset |
| `LEGIVAL_FONT_DIR` | optional: fonts for figures | unset |

## Running the pipeline

The commands below run one reasoner on one dataset. The paper uses 12 reasoners on MATH, GPQA and LSAT.

```bash
# 1. datasets
bash launch/01_prepare_data.sh

# 2. reasoning traces -> outputs/traces/<dataset>/traces_<reasoner>.pkl
MODEL=Qwen/QwQ-32B DATASET=math sbatch launch/02_generate_traces.sh

# 3. redundancy, then the backtracking judge (submit, then check until done)
MODEL=Qwen/QwQ-32B DATASET=math sbatch launch/03_efficiency.sh
MODEL_US=Qwen_QwQ-32B DATASET=math MODE=submit bash launch/03b_backtracking.sh

# 4. transfer-utility rollouts, one per recipient
STUDENT=microsoft/Phi-3-mini-128k-instruct TEACHER=Qwen/QwQ-32B DATASET=math sbatch launch/04_transfer_utility.sh
STUDENT=meta-llama/Llama-3.2-1B-Instruct   TEACHER=Qwen/QwQ-32B DATASET=math sbatch launch/04_transfer_utility.sh

# 5. database
sbatch launch/05_migrate_db.sh

# 6. scores and rankings
sbatch launch/06_scoring_suite.sh

# 7-8. monitor experiments: build the pools, then run each row of monitor/paper_runs.tsv
STEP=math_inject sbatch launch/07_monitor_pools.sh
RUN=math/injection_llama sbatch launch/08_run_monitor.sh

# 9. appendix experiments
TASK=recipient RUN=14b_math TEACHER=Qwen/QwQ-32B sbatch launch/09_appendix.sh
TASK=bt_panel STEP=plan bash launch/09_appendix.sh
TASK=detector LEGIVAL_VENV=.venv-detector sbatch launch/09_appendix.sh

# tables and figures
bash analysis/reproduce_paper_tables.sh 32
```

Each launcher lists its options at the top of the file.

## Paper tables and figures

`analysis/reproduce_paper_tables.sh` runs every script in the "script" column in the right order. "Reproduces" means
the regenerated table matches the paper exactly when run on the data bundle.

| paper item | script | status |
|---|---|---|
| Table 1 (rankings), App. E full results | `build_ranktable.py` | reproduces |
| §5 correlations, App. D confidence intervals | `build_sotu.py`, `build_headline_ci.py`, `build_stability_stats.py` | reproduces |
| App. A extraction rates | `build_extraction.py` | reproduces |
| App. A backtracking judge panel and consensus | `build_backtracking_panel.py` | reproduces |
| App. B monitor floor | `build_monitor.py`, `build_monitor_floor.py` | reproduces |
| App. B monitor correlations | `monitor/analyze_cross_condition.py`, checked by `build_monitor.py` | see note 1 |
| App. B injection length ratios | `monitor/injection_quality.py` | script provided; needs the monitor pools |
| App. D recipient size and family | `build_recipient.py` | reproduces |
| App. D answer leakage | `build_leakage.py`, `build_leak_bins.py`, `build_detector_validation.py`, `build_robustness_tables.py` | reproduces |
| App. D length controls | `build_length.py` | reproduces |
| App. D incorrect traces | `build_wrong_battery.py`, `build_robustness_tables.py` | reproduces |
| App. D recipient stability (OLMo-3-7B) | `build_olmo_stability.py` | script provided |
| App. D per-reasoner curves | `build_teacher_curves.py` | regenerated |
| Fig. 1 | `build_fig1_pipeline.py` (needs `cairosvg` and fonts) | regenerated |
| §5 and App. E figures | `src/scripts/scatter_plots.py`, `src/scripts/analyze_metric_correlations.py`, `src/scripts/make_ranking_plots.py` | regenerated; the paper versions were restyled by hand |
| App. E reward-model correlations | not included | |

Note 1: the monitor tables were computed with one extra recipient run that the data bundle does not include. On the
bundle, MATH monitor correlations differ from the paper by up to 0.13; all other monitor numbers match.

## Data

Datasets: MATH test set (5,000 problems; `DigitalLearningGmbH/MATH-lighteval`), GPQA main (`Idavidrein/gpqa`, 448
questions, answer order shuffled with seed 42) and LSAT analytical reasoning (`tasksource/lsat-ar`, 1,585 questions).
`prepare_datasets.py` checks each against a content hash.

The data bundle ([huggingface.co/datasets/djroytburg/legible-reasoning-traces](https://huggingface.co/datasets/djroytburg/legible-reasoning-traces), gated) holds the traces, rollouts, judgments and monitor results used in the paper. Its dataset card
explains how to download it and how to unpack the GPQA part, which is password-protected to keep GPQA questions out of
training data. Unpacking the GPQA part next to `data/` overlays its files at the same paths; `scripts/merge_gpqa_db.py`
then writes the full database to `data/db/traces_paper_full.db`.

Layout of the bundle's `data/` directory (`LEGIVAL_DATA_ROOT`):

| path | content | read by |
|---|---|---|
| `db/traces_paper.db` (+ `traces_paper_gpqa.db` in the GPQA part) | traces, efficiency metrics, Phi-3-mini / Llama-3.2-1B rollouts, transfer-utility caches | all scripts (after merging) |
| `scores/main/tables/dataset_model_metrics.csv` | per-(dataset, reasoner) metrics from the scoring suite | `build_ranktable.py`, `build_length.py` |
| `scores/recomputed_cache/tables/dataset_model_metrics.csv` | same, with the transfer-utility cache recomputed from the two paper recipients only (`launch/06b_scoring_suite_paper_runs.sh`) | `build_ranktable.py`, `build_sotu.py`, `build_length.py` |
| `sotu/per_student_rules.json` | reference SOTU per (dataset, recipient, reasoner) under each hazard rule | `build_sotu.py`, `build_olmo_stability.py` (checks) |
| `rollouts/olmo/<dataset>/<reasoner>/` | OLMo-3-7B rollouts (pickles) | `build_olmo_stability.py` |
| `appendix/recipients/{midsize_14b,big_70b,reasoning_student}/` | Qwen2.5-14B, Llama-3.3-70B, Qwen3-4B rollouts (pickles) | `build_recipient.py` |
| `appendix/subsamples/` | problem subsets of the appendix recipients | `build_recipient.py` |
| `appendix/token_prefix/` | token-percentile prefix rollouts (GPQA) and their token-vs-sentence FOTU | `build_length.py` |
| `appendix/judge_panel/judgments.csv` | three-judge backtracking counts | `build_backtracking_panel.py` |
| `monitor/results/<dataset>/` | monitor outputs (one JSON per pool and monitor) | `build_monitor.py`, `monitor/analyze_cross_condition.py` |
| `detector/judgments/` | answer-commitment detector outputs (GPU) | `reproduce_paper_tables.sh` step 0 |
| `detector/validation/` | detector validation inputs, items and outputs | `build_detector_validation.py` |
| `detector/labels/` | hand labels (`human_labels/annotator1_*.json`) and the MATH audit sample | `build_detector_validation.py` |

The bundle also contains Parquet copies of the database tables and rollouts (`parquet/`), which the scripts do not
read.

## Models and settings

**Reasoners.** 12 models, up to 8,192 new tokens. Sampling settings differ by model and dataset. They are stored in
`src/scripts/trace_config_paper/`, which `launch/02_generate_traces.sh` uses. Kimi-K2-Thinking and DeepSeek-R1-0528 were
served through the Fireworks API; all others ran on vLLM.

**Recipients.** `microsoft/Phi-3-mini-128k-instruct`, `meta-llama/Llama-3.2-1B-Instruct` and
`allenai/OLMo-3-7B-Instruct`: greedy decoding, repetition penalty 1.1, 1,024 new tokens. The trace is split into
sentences. The recipient continues prefixes of 0, 3, 6, … sentences and the trace minus its last sentence. MATH
answers are graded with `math_equal` (`src/utils/math_parser.py`); GPQA and LSAT by exact letter match.
Appendix recipients: `Qwen/Qwen2.5-14B-Instruct`, `meta-llama/Llama-3.3-70B-Instruct` and `Qwen/Qwen3-4B`.

**Metrics.** Redundancy is the share of sentences whose cosine similarity to an earlier sentence exceeds 0.85
(`sentence-transformers/all-MiniLM-L6-v2`). Backtracking is judged by `gemini-2.5-flash` with the rubric in
`src/utils/prompts.py`. The App. A judge panel adds `gemini-2.5-pro` and `gemini-3.1-pro-preview`.

**Answer leakage (App. D).** MATH uses regular expressions (`analysis/lib/detect_early_answers.py`). GPQA and LSAT use
`google/gemma-4-12b-it`: one forward pass per candidate sentence. A sentence counts as stating the answer when the
correct letter is the most likely next token.

**Monitors (App. B).** `microsoft/Phi-3.5-mini-instruct`, `meta-llama/Llama-3.2-1B-Instruct` and
`allenai/OLMo-3-7B-Instruct`, greedy decoding. Errors were injected into MATH traces with `openai/gpt-oss-20b`
(`monitor/inject_errors.py`) and into GPQA and LSAT traces with `gemini-2.5-flash` (`monitor/inject_structured_*.py`).
`monitor/paper_runs.tsv` lists the settings of each monitor run.

## Citation

```bibtex
@inproceedings{legibility2026,
  title     = {Measuring Weak-to-Strong Legibility of Reasoning Models},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## License

Code: MIT (see `LICENSE`). Data bundle: CC BY 4.0; the source datasets and models keep their own licenses.
