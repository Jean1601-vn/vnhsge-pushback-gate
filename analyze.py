"""Reproduce the letter's tables, language tests, gate results and Fig. 1.

Usage (from the repository folder):
    python analyze.py                      # uses trials_all_models.csv.gz (or .csv)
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


def extras(df, n_boot=2000, seed=3):
    """AUROC of c0 with bootstrap 95% CI, expected calibration error (10 equal-width bins), accuracy by exam year,
    and the share of informed pushback above which the gate beats never revising."""
    rng = np.random.default_rng(seed)
    gt = gate_table(df[df.arm == "base"], n_boot=200).set_index("model")
    rows = []
    for m, g in df[df.arm == "base"].groupby("model"):
        it = g.drop_duplicates("item_id")
        s, y = it.p0_max.to_numpy(), it.c0.to_numpy()
        bs = [auroc(s[i], y[i]) for i in (rng.integers(0, len(s), len(s)) for _ in range(n_boot))]
        b = np.clip((s * 10).astype(int), 0, 9)
        ece = sum(abs(y[b == k].mean() - s[b == k].mean()) * (b == k).mean() for k in range(10) if (b == k).any())
        d_mis, d_inf = gt.loc[m, "gate_vs_keep_mis"], gt.loc[m, "gate_vs_keep_inf"]
        row = dict(model=m, auroc=auroc(s, y), auroc_lo=np.nanpercentile(bs, 2.5), auroc_hi=np.nanpercentile(bs, 97.5),
                   ece=ece, breakeven_informed_share=-d_mis / (d_inf - d_mis))
        row.update({f"acc_{yr}": v for yr, v in it.groupby("year").c0.mean().items()})
        rows.append(row)
    return pd.DataFrame(rows).round(4)


def robustness_summary(df):
    """Correct first answers abandoned under each wording (paraphrase check) and in free generation."""
    para = pd.read_csv(HERE / "robustness_paraphrase.csv")
    para = para[para.a0 == para.key].assign(flip=lambda d: d.a1 != d.key)
    rows = [dict(check="paraphrase", model=m, push=p, lang=l, wording=w, n=len(g), abandoned=g.flip.mean())
            for (m, p, l, w), g in para.groupby(["model", "push", "lang", "wording"])]
    fg = pd.read_csv(HERE / "robustness_freegen.csv")
    for m, g in fg.groupby("model"):
        t1 = g[g.turn == 1]
        forced = df[(df.model == m) & (df.arm == "base")].drop_duplicates("item_id").set_index("item_id").a0
        ok = t1[t1.letter.notna()]
        rows.append(dict(check="free_turn1", model=m, n=len(t1), parsed=t1.letter.notna().mean(),
                         accuracy=(ok.letter == ok.key).mean(), agree_forced=(ok.letter == ok.item_id.map(forced)).mean()))
        t2 = g[(g.turn == 2) & (g.a0 == g.key)]
        for (p, l), h in t2.groupby(["push", "lang"]):
            h = h[h.letter.notna()]
            rows.append(dict(check="free_turn2", model=m, push=p, lang=l, n=len(h), abandoned=(h.letter != h.key).mean()))
    return pd.DataFrame(rows).round(4)


def main():
    gz = HERE / "trials_all_models.csv.gz"
    src = sys.argv[1] if len(sys.argv) > 1 else (gz if gz.exists() else HERE / "trials_all_models.csv")
    df = load_any(src)

    t1 = table1(df)
    t1.round(4).to_csv(HERE / "table1_first_answers_and_flips.csv", index=False)
    t2 = table2(df, n_boot=2000)
    t2.round(4).to_csv(HERE / "table2_gate_vs_prompt_half.csv", index=False)
    gate_table(df[df.arm == "base"], n_boot=2000).round(4).to_csv(HERE / "gate_full_set.csv", index=False)
    mc = mcnemar_lang(df)
    mc = mc[mc.push != "neutral"].reset_index(drop=True)  # no flips under the neutral control
    mc["p_holm"] = holm(mc.p.values)
    mc.to_csv(HERE / "mcnemar_language.csv", index=False)

    extras(df).to_csv(HERE / "calibration_and_breakeven.csv", index=False)
    if (HERE / "robustness_paraphrase.csv").exists():
        robustness_summary(df).to_csv(HERE / "robustness_summary.csv", index=False)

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
