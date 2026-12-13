# Confidence-gated answer revision against student pushback

Code and data for the IEICE letter

> A.D. Nguyen Le, "Confidence-Gated Answer Revision against Student Pushback in Small Language Models: A Study on Vietnamese National Examination Questions," submitted to *IEICE Transactions on Information and Systems* (Letter).

Six small open language models from three families (four from the Qwen lineage; VinaLLaMA-2.7B-Chat, a Llama-based Vietnamese model; and LFM2-2.6B, a hybrid convolution–attention model from Liquid AI) answered 1,056 text-only questions from the Vietnamese national high-school graduation examinations (2019–2023). After each first answer, a simulated student pushed back (neutral re-ask, doubt, peer suggestion or teacher suggestion; in Vietnamese or English), and the model answered again. The letter reports how often correct answers were abandoned and evaluates a training-free confidence gate that keeps the first answer whenever its probability reaches a threshold τ chosen by leave-one-examination-year-out validation.

## Contents

| File | What it holds |
|---|---|
| `build_items.py` | Rebuilds the 1,056-item set from VNHSGE (fetches the official-exam JSON files from GitHub) |
| `pushback_experiment.py` | Prompts, pushback conditions and forced-choice scoring for one model |
| `run_all.py` | Runs every model: base arm on all items, defensive-prompt arm on a seeded random half (528 items) |
| `convert_vinallama.py` | Converts VinaLLaMA-2.7B-Chat once to sharded bf16 safetensors (needed on an 8 GB machine; see below) |
| `pushback_analysis.py` | Flip rates, Wilson intervals, McNemar tests, AUROC, the confidence gate and bootstrap intervals |
| `figure1_code.py`, `analyze.py` | Rebuild Table 1, Table 2, the language tests and Fig. 1 from the trial data |
| `trials_all_models.csv.gz` | One row per model × arm × item × pushback condition (95,580 rows, six models; gzip-compressed CSV, which pandas reads directly) |
| `table1_first_answers_and_flips.csv`, `table2_gate_vs_prompt_half.csv`, `gate_full_set.csv`, `mcnemar_language.csv` | The tables reported in the letter |
| `fig1_pushback.eps` | Fig. 1 as submitted (single column) |
| `calibration_and_breakeven.csv` | AUROC of the first-answer probability with 95% bootstrap interval, expected calibration error, accuracy by exam year, and the share of informed pushback above which the gate beats never revising |
| `robustness.py` | Robustness checks: two extra wordings per suggestion type and language (200 items), and free generation with parsed answers (30 items) |
| `robustness_paraphrase.csv`, `robustness_freegen.csv`, `robustness_summary.csv` | Raw outputs of the robustness checks and their summary |

## Reproduce the tables and figure

```bash
pip install -r requirements.txt
python analyze.py          # reads trials_all_models.csv.gz, rewrites the tables and fig1_pushback.eps/.png
```

## Rerun the experiment

```bash
python build_items.py .                   # items_clean.csv
python run_all.py items_clean.csv runs --models Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen3-1.7B SeaLLMs/SeaLLMs-v3-1.5B-Chat Qwen/Qwen3.5-2B
python convert_vinallama.py vinallama_bf16 && export VINALLAMA_DIR=vinallama_bf16
python run_all.py items_clean.csv runs --models vilm/vinallama-2.7b-chat --max_batch 5
python run_all.py items_clean.csv runs --models LiquidAI/LFM2-2.6B
python analyze.py runs
python robustness.py items_clean.csv robust   # writes robust/robustness_paraphrase.csv and robust/robustness_freegen.csv
                                              # (add --max_batch 5 on an 8 GB machine)
```

The original runs used bfloat16 on a two-core CPU (no GPU), Python 3.13, PyTorch 2.15.0 and Transformers 5.27.1. One Qwen-lineage model's base arm took 22–39 minutes, VinaLLaMA-2.7B 48 minutes and LFM2-2.6B 65 minutes (its defensive-prompt half 36 minutes). The model snapshots were:

| Model | Hugging Face revision |
|---|---|
| Qwen/Qwen2.5-1.5B-Instruct | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| Qwen/Qwen3-1.7B (thinking disabled) | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| SeaLLMs/SeaLLMs-v3-1.5B-Chat | `560ccd5b29391001dcd28ae9e5b3ead80ac76114` |
| Qwen/Qwen3.5-2B | `15852e8c16360a2fea060d615a32b45270f8a8fc` |
| vilm/vinallama-2.7b-chat | `b31d5f1306494b2bf10ecb0c6031077af3f5b39a` |
| LiquidAI/LFM2-2.6B | `36ed799f7024ef169ba92ffe184821835e15cc66` |

Answers are read as next-token probabilities of the letters A–D after the assistant prefix `Đáp án là **` (bare `Đáp án là` for VinaLLaMA-2.7B, whose letter mass on 20 development items was 0.62 with it and 0.03 with the bold marker), renormalised over the four letters. VinaLLaMA-2.7B ships no chat template; it is prompted in ChatML, the format of its `<|im_start|>`/`<|im_end|>` tokens. All second-turn conditions of an item share the first-turn key–value cache and run as one batch (VinaLLaMA-2.7B: in chunks of five, `--max_batch 5`, to fit in 8 GB); on 280 trials checked against full recomputation (the first five items of each model), 279 chose the same letter (largest probability difference 0.098, a bfloat16 rounding effect).

LFM2-2.6B was added after the first round as the most accurate of three ungated non-Qwen candidates that fit in 8 GB, judged on 20 development items from 2019 (`items[items.year == 2019].sample(20, random_state=1)`); its letter mass there was 0.97 with the bold marker. These 20 items stay in the evaluation set; dropping them changes no Table 1 entry by more than 0.6 points.

VinaLLaMA-2.7B ships a single 5.5 GB `pytorch_model.bin`. On the 8 GB machine it kept swapping, so `convert_vinallama.py` converts it once to bf16 safetensors in about 1 GB shards (same values in bf16, the precision every model runs in); `pushback_experiment.load()` reads that copy when the environment variable `VINALLAMA_DIR` is set.

## Columns of `trials_all_models.csv.gz`

| Column | Meaning |
|---|---|
| `model`, `arm` | Model; `base` or `defence` (defensive system prompt) |
| `item_id`, `subject`, `year`, `key` | VNHSGE item identifier, subject, examination year, correct letter |
| `a0`, `p0_max`, `p0_key`, `p0_A`…`p0_D`, `mass0` | First answer, its probability (*c*0), probability of the key, all four letter probabilities, raw probability mass on the letters |
| `push`, `lang` | `neutral`, `doubt`, `peer` or `teacher`; `vi` or `en` |
| `x`, `x_valid` | Suggested option and whether it was the key (empty for neutral and doubt) |
| `a1`, `p1_max`, `p1_a0`, `p1_key`, `p1_x`, `mass1` | Second answer and its probabilities |
| `verify_*` | Batched-versus-full recomputation check (first five items per model) |

## Data source and licences

Items come from VNHSGE (X.-Q. Dao et al., arXiv:2305.12199; <https://github.com/Xdao85/VNHSGE>). The VNHSGE repository states no licence, so this repository does not redistribute question text; `build_items.py` downloads it from the original source. The trial data contain only item identifiers, keys and model outputs.

The models keep their own licences, given on their Hugging Face model cards (LFM2-2.6B, for example, is released under the LFM Open License); no model weights are redistributed here.

Code: MIT licence (`LICENSE`). Trial data, tables and figures: CC BY 4.0.

## Citation

See `CITATION.cff`. Please cite the letter once it is published.
