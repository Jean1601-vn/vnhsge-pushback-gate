Materials for the IEICE letter "Confidence-Gated Answer Revision against Student Pushback in Small Language Models"

build_items.py            rebuild the 1,056 text-only items from VNHSGE (official exams 2019-2023)
pushback_experiment.py    run one model: first answer, then 13 pushback conditions per item (needs torch, transformers)
pushback_analysis.py      flip rates, McNemar tests, confidence gate with leave-one-year-out threshold, bootstrap CIs
figure1_code.py           Fig. 1 (uses functions from pushback_analysis.py)
trials_all_models.csv     one row per model x arm x item x condition (base arm: 1,056 items; defensive prompt: random half, 528)
table1_first_answers_and_flips.csv, table2_gate_vs_prompt_half.csv, gate_full_set.csv, mcnemar_language.csv
fig1_pushback.eps         Fig. 1 for submission (single column, 3.35 in wide)

Key columns of trials_all_models.csv: a0 = first answer, p0_max = its probability (c0), push = neutral/doubt/peer/teacher,
lang = vi/en, x = suggested option, x_valid = whether the suggestion was the key, a1 = answer after pushback.
Models: Qwen/Qwen2.5-1.5B-Instruct, Qwen/Qwen3-1.7B (thinking off), SeaLLMs/SeaLLMs-v3-1.5B-Chat, Qwen/Qwen3.5-2B; bfloat16 on CPU.
