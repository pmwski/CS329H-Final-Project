# Distilling a history-reading teacher into a history-free 0.5B reward model (PRISM)

Teacher: Qwen2.5-3B history-free base score + Qwen2.5-14B verdicts on the user's past choices, combined by logistic
regression. Student: history-free Qwen2.5-0.5B distilled from it. Baseline: PLUS.
Code taken or adapted from PLUS / OpenRLHF: `THIRD_PARTY.md`, and `ADAPTED FROM` markers in the code.

## Setup
Linux, Python 3.10-3.12, one CUDA GPU (we used one H200 [from nebius], 141 GB; the 14B judge alone is ~30 GB in bf16). ~100 GB disk.
bash experiment/scripts/setup_envs.sh        # one venv from requirements.txt
bash experiment/scripts/download_assets.sh   # all data + PLUS summarizer, pinned and sha256-checked
Qwen2.5 0.5B/3B/14B download on first use at the revisions pinned in `experiment/configs/experiment.toml`.
Run everything from `experiment/`: `prism-pairwise <cmd>` or `python -P scripts/<script>.py`.
Runtime on one H200 (approx.): the teacher on all PRISM training targets (3B notes + 14B verdicts) is the slowest step,
a few hours; student and per-dataset reward-model training are under an hour each; prediction and evaluation take minutes.

Data (all fetched by `download_assets.sh` at fixed commits):
[PRISM](https://huggingface.co/datasets/HannahRoseKirk/prism-alignment),
PLUS release ([code](https://github.com/nam630/pluralistic_user_summary_public): PRISM split, UF-P2, UF-P4, summarizer),
[Chatbot Arena](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-55k),
[MultiPref](https://huggingface.co/datasets/allenai/multipref),
[OpenAI Summarize-from-Feedback](https://huggingface.co/datasets/openai/summarize_from_feedback).

## Layout
requirements.txt
experiment/configs/experiment.toml     every setting + pinned model / data versions
experiment/prompts/                    teacher prompts (3B notes, 3B ranking, 14B verdict)
experiment/src/prism_pairwise/         benchmark.py (PRISM data), proposed.py (teacher base score),
                                       proposed_v2.py + scorer_v2.py (teacher history part + combining),
                                       baselines/plus.py (PLUS), evaluate.py, cli.py
experiment/scripts/                    student distillation, other datasets, timing, downloads
experiment/scripts/analysis/           paired comparisons, best-of-4
runs/prism-pairwise-v1/                trained weights (below); every output is written here

## Trained weights: (https://drive.google.com/drive/folders/1w-pnLEGYNjlAGSpzr88BGS-RV3TklLuR?usp=sharing) (download into `runs/prism-pairwise-v1/`)
- `proposed/distill/soft/best.pt`: student
- `plus/rm/`: PLUS reward model
- `proposed/{empty,v2}/`: locked teacher weights (base score, combining)
- `newdata_runs/<ds>/{ours1ep,standin}/best.pt`: per-dataset student* and PLUS (Table 1, right side)

With these you can skip training and run only the predict/evaluate steps.

## Paper results to commands
| result | commands (in order) |
|---|---|
| PRISM benchmark | `prism-pairwise build-benchmark` |
| Table 1 teacher, PRISM | `proposed-run --split <s>` / `proposed-fit` / `proposed-predict` (all `--history empty`), `v2-run --split train`, `v2-diagnose`, `v2-fit`, `v2-run --split primary_test` (and `secondary_test`), `v2-predict`, `evaluate --split <test split>` |
| Table 1 PLUS, PRISM | `prism-pairwise plus summarize`, `train-rm`, `predict` |
| Table 1 student, PRISM | `scripts/prism_distill.py teacher`, `train`, `predict`, `evaluate` |
| Table 1 other datasets | `newdata_prep.py`, `newdata_labels.py`, `pref_rm.py`, `teacher_zeroshot.py`, `newdata_eval.py`, `analysis/zeroshot_student_vs_plus.py`, `analysis/zeroshot_teacher_paired.py` (Arena Î”) |
| Table 2 | `plus_timing.py` |
| Tables 3-4 | `analysis/prism_best_of_4.py`, `analysis/prism_best_of_4_timing.py` |

Exact flags are in each script's header (or `--help`). Seeds are fixed in the config and scripts; GPU training is
not bit-exact, so retrained numbers match within noise.
