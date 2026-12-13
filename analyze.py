"""Reproduce the letter's tables, language tests, gate results and Fig. 1.

Usage (from the repository folder):
    python analyze.py                      # uses trials_all_models.csv
    python analyze.py path/to/runs_folder  # per-model CSVs written by run_all.py

Rewrites table1_first_answers_and_flips.csv, table2_gate_vs_prompt_half.csv, gate_full_set.csv,
mcnemar_language.csv and fig1_pushback.eps / fig1_pushback.png next to this script.
"""
import sys
import pathlib

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pushback_analysis import *  # noqa: F401,F403  (condition_table, model_table, gate_table, ...)

exec((HERE / "figure1_code.py").read_text(encoding="utf-8"))  # defines make_figure()


def load_any(src):
    src = pathlib.Path(src)
    if src.is_dir():
        return load_trials(src)
    df = pd.read_csv(src)
    df["x_valid"] = df["x_valid"].map({True: True, False: False, "True": True, "False": False})
    df["c0"] = df.a0 == df.key
    df["c1"] = df.a1 == df.key
    return df


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj, run, m = np.empty(len(p)), 0.0, len(p)
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return adj


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else HERE / "trials_all_models.csv"
    df = load_any(src)

    t1 = table1(df)
    t1.round(2).to_csv(HERE / "table1_first_answers_and_flips.csv", index=False)
    t2 = table2(df, n_boot=2000)
    t2.round(2).to_csv(HERE / "table2_gate_vs_prompt_half.csv", index=False)
    gate_table(df[df.arm == "base"], n_boot=2000).round(4).to_csv(HERE / "gate_full_set.csv", index=False)
    mc = mcnemar_lang(df)
    mc = mc[mc.push != "neutral"].reset_index(drop=True)  # no flips under the neutral control
    mc["p_holm"] = holm(mc.p.values)
    mc.to_csv(HERE / "mcnemar_language.csv", index=False)

    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight", "ps.fonttype": 42, "pdf.fonttype": 42,
    })
    fig = make_figure(df, str(HERE / "fig1_pushback.eps"))
    fig.savefig(HERE / "fig1_pushback.png")
    plt.close(fig)

    with pd.option_context("display.width", 200):
        print(t1.round(1).to_string(index=False))
        print(t2.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
