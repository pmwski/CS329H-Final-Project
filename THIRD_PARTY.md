# Third-party code, models and data

## 1. PLUS codebase (the main external code we build on)

- **Source:** PLUS, "Preference Learning Using Summarization" (Nam et al., 2025, arXiv:2507.13579).
  Repository: https://github.com/nam630/pluralistic_user_summary_public, commit `0f99332fe66b8dea9b0b08ad20ca2562ffcf06e5`.
- **License:** Apache License 2.0. A copy is in `LICENSES/PLUS_and_OpenRLHF_Apache-2.0.txt`.
- **Upstream base:** PLUS is itself built on OpenRLHF (https://github.com/OpenRLHF/OpenRLHF, Apache License 2.0). The two
  OpenRLHF pieces we follow are listed below with their paths inside the PLUS repo.
- **Not redistributed:** no upstream source file is included in this folder. Every adapted block is marked in our code
  with `ADAPTED FROM PLUS` or `ADAPTED FROM OpenRLHF`, plus the upstream file and line numbers. Each file that uses
  upstream code or data starts with an attribution header.

### What we took, and how we changed it

Upstream paths are relative to the PLUS repository root.

| Our code | Upstream source | What we took | Our modification |
|---|---|---|---|
| `baselines/plus.py`: `RM_TEMPLATE` | `openrlhf/trainer/ppo_utils/personalized_experience_maker.py` L243 | The reward-model prompt string, verbatim | None |
| `baselines/plus.py`: `rm_chat` | same file, L241-251 | The loop that splits the prompt on `User:` / `Assistant:` into chat messages | Added `summary=None`, which gives the no-history input (`"User: " + prompt`). Upstream this line is commented out. Our history-free student and per-dataset models use this form. |
| `baselines/plus.py`: `extract_summary` | same file, L677 | The expression that cuts the summary after `##Summary` | Applied to one string instead of a batch |
| `baselines/plus.py`: `_rm_reward` | `openrlhf/models/model.py` L226-227 (OpenRLHF `RewardModel`) | The pooling rule: the reward is read at the last non-padding token | Rewritten (no code copied), for single sequences |
| `baselines/plus.py`: `train_rm` loss | `openrlhf/models/loss.py` L159-171 (`PairWiseLoss`) | The loss `-logsigmoid(r_chosen - r_rejected)` | No margin term |
| `baselines/plus.py`: `train_rm` schedule | `openrlhf/cli/train_rm.py` L102-106 | Warm-up, then cosine decay to 0.1 × the learning rate (`cosine_with_min_lr`) | Uses the `transformers` scheduler of the same name. The training loop is ours (no DeepSpeed). |
| `scripts/pref_rm.py`: `--recipe btl` | `README.md` L103-124 (reward-model training command) | Hyperparameters: learning rate 9e-6, batch 128, 1 epoch | Hyperparameters only. The training loop is ours. |
| `baselines/plus.py`: `summarize` | Released checkpoint's `generation_config.json`; `README.md` L98-101 | Summarizer sampling settings (temperature 1, top-p 1, repetition penalty 1.05, up to 1,024 new tokens) and input format (`context_messages` through the chat template) | vLLM with one fixed seed per target, so outputs don't depend on batching. Training rows use up to 256 new tokens. |

### Released assets we used (data and weights, not code)

These are not included in this folder.
- **PRISM summarizer weights:** `eps0ppo_0602_v0_actor`, the PPO-trained summarizer released with PLUS. It is used
  frozen and is never retrained. SHA-256 hashes are pinned in `experiment/configs/experiment.toml`.
- **PRISM split:** the PLUS-prepared PRISM files `train.jsonl` and `test.jsonl` (SHA-256 pinned in the config). Our
  primary test split is the PLUS test set. Our held-out-users split was built by us from raw PRISM.
- **UF-P2 / UF-P4:** the PLUS release's UltraFeedback-P files.

### What PLUS does not provide, and what we did instead

- **Reward models:** PLUS does not publish the reward model matched to its PRISM summarizer, or any reward model for
  other datasets. We trained a Qwen2.5-0.5B-Instruct reward model ourselves for each setting, using the recipe in the
  table above (`baselines/plus.py: train_rm` for PRISM, `scripts/pref_rm.py --recipe btl --input plus` for the other
  datasets).
- **Summarizer training:** the released `openrlhf/cli/train_ppo.py` never calls `trainer.fit(...)`, so we did not
  retrain the summarizer. The released PRISM summarizer is used frozen on every dataset.
- **Arena:** Arena has no user IDs, so the PLUS input is used with an empty summary.

## 2. Models (downloaded from Hugging Face; pinned revisions in `experiment/configs/experiment.toml`)

| Model | Role | License |
|---|---|---|
| Qwen/Qwen2.5-0.5B-Instruct | Student, per-dataset reward models | Apache-2.0 |
| Qwen/Qwen2.5-3B-Instruct | Teacher: history-free notes, embedding and memory ranking | Qwen Research License (`qwen-research`) |
| Qwen/Qwen2.5-14B-Instruct | Teacher: per-memory judge | Apache-2.0 |

## 3. Datasets

| Dataset | Source | License (as listed on the dataset card) |
|---|---|---|
| PRISM | HannahRoseKirk/prism-alignment (revision pinned in config) | Human-written text CC-BY-4.0; model responses CC-BY-NC-4.0 |
| MultiPref | allenai/multipref | ODC-BY |
| OpenAI Summarize-from-Feedback | openai/summarize_from_feedback | None listed on the card |
| Chatbot Arena | lmsys/arena-human-preference-55k | None listed on the card |
| UltraFeedback (UF-P2 / UF-P4 via PLUS) | openbmb/UltraFeedback | MIT |

## 4. Python libraries

The libraries in `requirements.txt` (PyTorch, transformers, vLLM, NumPy, scikit-learn and others) are installed
with pip under their own licenses. None of their code is copied here.
