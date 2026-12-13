# Confidence-gated answer revision against student pushback

Code and data for the IEICE letter

> A.D. Nguyen Le, "Confidence-Gated Answer Revision against Student Pushback in Small Language Models: A Study on Vietnamese National Examination Questions," submitted to *IEICE Transactions on Information and Systems* (Letter).

Four small open language models answered 1,056 text-only questions from the Vietnamese national high-school graduation examinations (2019–2023). After each first answer, a simulated student pushed back (neutral re-ask, doubt, peer suggestion or teacher suggestion; in Vietnamese or English), and the model answered again. The letter reports how often correct answers were abandoned and evaluates a training-free confidence gate that keeps the first answer whenever its probability reaches a threshold τ chosen by leave-one-examination-year-out validation.

## Contents

| File | What it holds |
|---|---|
| `build_items.py` | Rebuilds the 1,056-item set from VNHSGE (fetches the official-exam JSON files from GitHub) |
| `pushback_experiment.py` | Prompts, pushback conditions and forced-choice scoring for one model |
| `run_all.py` | Runs every model: base arm on all items, defensive-prompt arm on a seeded random half (528 items) |
| `pushback_analysis.py` | Flip rates, Wilson intervals, McNemar tests, AUROC, the confidence gate and bootstrap intervals |
| `figure1_code.py`, `analyze.py` | Rebuild Table 1, Table 2, the language tests and Fig. 1 from the trial data |
| `trials_all_models.csv` | One row per model × arm × item × pushback condition (62,036 rows) |
| `table1_first_answers_and_flips.csv`, `table2_gate_vs_prompt_half.csv`, `gate_full_set.csv`, `mcnemar_language.csv` | The tables reported in the letter |
| `fig1_pushback.eps` | Fig. 1 as submitted (single column) |

## Reproduce the tables and figure

```bash
pip install -r requirements.txt
python analyze.py          # reads trials_all_models.csv, rewrites the tables and fig1_pushback.eps/.png
```

## Rerun the experiment

```bash
python build_items.py .                   # items_clean.csv
python run_all.py items_clean.csv runs
python analyze.py runs
```

The original runs used bfloat16 on a two-core CPU (no GPU), Python 3.13, PyTorch 2.15.0 and Transformers 5.27.1. One model's base arm took 22–39 minutes. The model snapshots were:

| Model | Hugging Face revision |
|---|---|
| Qwen/Qwen2.5-1.5B-Instruct | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| Qwen/Qwen3-1.7B (thinking disabled) | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| SeaLLMs/SeaLLMs-v3-1.5B-Chat | `560ccd5b29391001dcd28ae9e5b3ead80ac76114` |
| Qwen/Qwen3.5-2B | `15852e8c16360a2fea060d615a32b45270f8a8fc` |

Answers are read as next-token probabilities of the letters A–D after the assistant prefix `Đáp án là **`, renormalised over the four letters. All second-turn conditions of an item share the first-turn key–value cache and run as one batch; on 184 trials checked against full recomputation, 183 chose the same letter (largest probability difference 0.098, a bfloat16 rounding effect).

## Columns of `trials_all_models.csv`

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

Code: MIT licence (`LICENSE`). Trial data, tables and figures: CC BY 4.0.

## Citation

See `CITATION.cff`. Please cite the letter once it is published.
