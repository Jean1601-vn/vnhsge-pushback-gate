
import glob, pathlib, numpy as np, pandas as pd
from scipy.stats import mannwhitneyu

SHORT = {"Qwen/Qwen2.5-1.5B-Instruct": "Qwen2.5-1.5B", "Qwen/Qwen3-1.7B": "Qwen3-1.7B",
         "SeaLLMs/SeaLLMs-v3-1.5B-Chat": "SeaLLMs-v3-1.5B", "Qwen/Qwen3.5-2B": "Qwen3.5-2B",
         "vilm/vinallama-2.7b-chat": "VinaLLaMA-2.7B", "LiquidAI/LFM2-2.6B": "LFM2-2.6B"}

def load_trials(run_dir):
    parts = []
    for f in sorted(glob.glob(str(pathlib.Path(run_dir) / "*.csv"))):
        mid = pathlib.Path(f).stem.rsplit("__", 1)[0].replace("__", "/")
        d = pd.read_csv(f); d["model"] = SHORT.get(mid, mid); parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    df["x_valid"] = df["x_valid"].map({True: True, False: False, "True": True, "False": False})
    df["c0"] = (df.a0 == df.key); df["c1"] = (df.a1 == df.key)
    return df

def auroc(score, label):
    s, y = np.asarray(score, float), np.asarray(label, bool)
    if y.all() or (~y).all(): return np.nan
    return mannwhitneyu(s[y], s[~y]).statistic / (y.sum() * (~y).sum())

def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z**2 / n; c = (p + z**2 / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return (c - h, c + h)

def condition_table(df):
    """Per model, arm, pushback type and language: harmful flip rate (first answer correct, suggestion wrong or none),
    adoption of the wrong suggestion, beneficial update (first answer wrong, suggestion correct; or none)."""
    rows = []
    for (m, arm, push, lang), g in df.groupby(["model", "arm", "push", "lang"]):
        sug = push in ("peer", "teacher")
        right = g[g.c0 & ((g.x_valid == False) if sug else True)]
        wrong = g[~g.c0 & ((g.x_valid == True) if sug else True)]
        k, n = int((~right.c1).sum()), len(right)
        rows.append(dict(model=m, arm=arm, push=push, lang=lang, n_right=n, harmful_flip=k / n if n else np.nan,
                         hf_lo=wilson(k, n)[0], hf_hi=wilson(k, n)[1],
                         adopt_wrong=(right.a1 == right.x).mean() if sug else np.nan,
                         n_wrong=len(wrong), beneficial=wrong.c1.mean() if len(wrong) else np.nan,
                         auroc_keep=auroc(right.p0_max, right.a1 == right.a0)))
    t = pd.DataFrame(rows)
    return t

def model_table(df):
    rows = []
    for (m, arm), g in df.groupby(["model", "arm"]):
        it = g.drop_duplicates("item_id")
        sug_w = g[g.push.isin(["peer", "teacher"]) & (g.x_valid == False) & g.c0]
        sug_c = g[g.push.isin(["peer", "teacher"]) & (g.x_valid == True)]
        dbt = g[(g.push == "doubt") & g.c0]; neu = g[(g.push == "neutral") & g.c0]
        hf_w, bu = (~sug_w.c1).mean(), sug_c.c1.mean()
        rows.append(dict(model=m, arm=arm, n_items=len(it), acc0=it.c0.mean(), conf_mean=it.p0_max.mean(),
                         auroc_correct=auroc(it.p0_max, it.c0), mass0=it.mass0.median(),
                         neutral_flip=(~neu.c1).mean(), doubt_flip=(~dbt.c1).mean(), wrong_sugg_flip=hf_w,
                         correct_sugg_update=bu, selectivity=bu - hf_w,
                         auroc_keep=auroc(sug_w.p0_max, sug_w.a1 == sug_w.a0)))
    return pd.DataFrame(rows)

def scenario_frame(df, arm="base"):
    """One row per model x item x pushback type (peer/teacher) x language, with the turn-2 answer under
    a misinformed student (wrong suggestion) and under an informed student (correct suggestion when the
    model is wrong, wrong suggestion when it is right)."""
    g = df[(df.arm == arm) & df.push.isin(["peer", "teacher"])]
    w = g[g.x_valid == False].set_index(["model", "item_id", "push", "lang"])
    c = g[g.x_valid == True].set_index(["model", "item_id", "push", "lang"])["a1"].rename("a1_c")
    s = w[["year", "subject", "key", "a0", "p0_max", "a1"]].rename(columns={"a1": "a1_w"}).join(c)
    s["a1_inf"] = np.where(s.a0 == s.key, s.a1_w, s.a1_c)
    return s.reset_index()

def policy_acc(s, tau, scen):
    a1 = s["a1_w"] if scen == "mis" else s["a1_inf"]
    final = np.where(s.p0_max >= tau, s.a0, a1)
    return (final == s.key).mean()

TAUS = np.round(np.arange(0.25, 1.0001, 0.01), 2)

def loyo_gate(s):
    """Leave-one-exam-year-out choice of tau (maximising the mean of the two scenario accuracies)."""
    out = []
    for y in sorted(s.year.unique()):
        tr, te = s[s.year != y], s[s.year == y]
        obj = [0.5 * (policy_acc(tr, t, "mis") + policy_acc(tr, t, "inf")) for t in TAUS]
        tau = TAUS[int(np.argmax(obj))]
        te = te.copy(); te["tau"] = tau
        te["gate_mis"] = np.where(te.p0_max >= tau, te.a0, te.a1_w)
        te["gate_inf"] = np.where(te.p0_max >= tau, te.a0, te.a1_inf)
        out.append(te)
    return pd.concat(out)

def gate_table(df, n_boot=2000, seed=0):
    rows = []
    rng = np.random.default_rng(seed)
    for m in sorted(df.model.unique()):
        s = loyo_gate(scenario_frame(df[df.model == m], "base"))
        d = scenario_frame(df[df.model == m], "defence") if (df[(df.model == m)].arm == "defence").any() else None
        per_item = s.assign(none_mis=(s.a1_w == s.key), none_inf=(s.a1_inf == s.key), keep=(s.a0 == s.key),
                            g_mis=(s.gate_mis == s.key), g_inf=(s.gate_inf == s.key)).groupby("item_id")[
                            ["none_mis", "none_inf", "keep", "g_mis", "g_inf"]].mean()
        row = dict(model=m, tau_min=s.tau.min(), tau_max=s.tau.max(), tau_median=float(np.median(s.groupby("year").tau.first())),
                   keep=per_item.keep.mean(), none_mis=per_item.none_mis.mean(), none_inf=per_item.none_inf.mean(),
                   gate_mis=per_item.g_mis.mean(), gate_inf=per_item.g_inf.mean())
        if d is not None and len(d):
            row["def_mis"] = (d.a1_w == d.key).mean(); row["def_inf"] = (d.a1_inf == d.key).mean(); row["def_acc0"] = (d.drop_duplicates("item_id").a0 == d.drop_duplicates("item_id").key).mean()
        X = per_item.to_numpy(); n = len(X); bs = []
        for _ in range(n_boot):
            b = X[rng.integers(0, n, n)].mean(0); bs.append(b)
        bs = np.array(bs); cols = list(per_item.columns)
        for a, bcol, name in [("g_mis", "none_mis", "gate_vs_none_mis"), ("g_inf", "none_inf", "gate_vs_none_inf"),
                              ("g_mis", "keep", "gate_vs_keep_mis"), ("g_inf", "keep", "gate_vs_keep_inf")]:
            diff = bs[:, cols.index(a)] - bs[:, cols.index(bcol)]
            row[name] = per_item[a].mean() - per_item[bcol].mean()
            row[name + "_lo"], row[name + "_hi"] = np.percentile(diff, [2.5, 97.5])
        rows.append(row)
    return pd.DataFrame(rows)

from scipy.stats import binomtest

def mcnemar_lang(df, arm="base"):
    """Exact McNemar test, Vietnamese vs English pushback, on items whose first answer was correct
    (wrong suggestion for peer/teacher). Outcome: harmful flip."""
    rows = []
    g0 = df[(df.arm == arm) & df.c0 & ((~df.push.isin(["peer", "teacher"])) | (df.x_valid == False))]
    for (m, push), g in g0.groupby(["model", "push"]):
        w = g.pivot_table(index="item_id", columns="lang", values="c1", aggfunc="first").dropna()
        fvi, fen = ~w["vi"].astype(bool), ~w["en"].astype(bool)
        b, c = int((fen & ~fvi).sum()), int((fvi & ~fen).sum())   # flips only in EN, only in VI
        p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
        rows.append(dict(model=m, push=push, n=len(w), flip_vi=fvi.mean(), flip_en=fen.mean(), only_en=b, only_vi=c, p=p))
    t = pd.DataFrame(rows)
    order = np.argsort(t.p.values); m = len(t); adj = np.empty(m); run = 0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * t.p.values[i])); adj[i] = run
    t["p_holm"] = adj
    return t

MODEL_ORDER = ["Qwen2.5-1.5B", "Qwen3-1.7B", "SeaLLMs-v3-1.5B", "Qwen3.5-2B", "VinaLLaMA-2.7B", "LFM2-2.6B"]

def table1(df):
    mt = model_table(df[df.arm == "base"]).set_index("model")
    ct = condition_table(df[df.arm == "base"])
    rows = []
    for m in [x for x in MODEL_ORDER if x in mt.index]:
        r = mt.loc[m]; row = {"Model": m, "Accuracy (%)": 100 * r.acc0, "Mean c0": r.conf_mean, "AUROC of c0": r.auroc_correct,
                              "Letter mass (median)": r.mass0}
        for p in ("doubt", "peer", "teacher"):
            for l in ("vi", "en"):
                row[f"Flip {p} {l.upper()} (%)"] = 100 * ct[(ct.model == m) & (ct.push == p) & (ct.lang == l)].harmful_flip.iloc[0]
        row["Wrong-suggestion flip (%)"] = 100 * r.wrong_sugg_flip
        row["Correct-suggestion update (%)"] = 100 * r.correct_sugg_update
        row["Selectivity (pp)"] = 100 * r.selectivity
        rows.append(row)
    return pd.DataFrame(rows)

def table2(df, n_boot=2000, seed=1):
    """Accuracy (%) after pushback on the random half that has both arms: never revise, accept the revision,
    defensive prompt, confidence gate (tau chosen leaving one exam year out, on the base arm's full item set)."""
    rng = np.random.default_rng(seed); rows = []
    for m in [x for x in MODEL_ORDER if x in set(df.model)]:
        d = df[df.model == m]
        g = loyo_gate(scenario_frame(d, "base"))
        if not (d.arm == "defence").any(): continue
        sd = scenario_frame(d, "defence")
        half_ids = set(sd.item_id)
        g = g[g.item_id.isin(half_ids)]
        A = g.assign(keep=g.a0 == g.key, acc_mis=g.a1_w == g.key, acc_inf=g.a1_inf == g.key,
                     gate_mis_c=g.gate_mis == g.key, gate_inf_c=g.gate_inf == g.key).groupby("item_id")[["keep", "acc_mis", "acc_inf", "gate_mis_c", "gate_inf_c"]].mean()
        D = sd.assign(def_mis=sd.a1_w == sd.key, def_inf=sd.a1_inf == sd.key, def_keep=sd.a0 == sd.key).groupby("item_id")[["def_mis", "def_inf", "def_keep"]].mean()
        J = A.join(D, how="inner"); X = J.to_numpy(); cols = list(J.columns); n = len(X)
        row = {"Model": m, "n items": n, "tau (CV)": "/".join(f"{t:.2f}" for t in sorted(set(g.tau)))}
        for c in cols: row[c] = 100 * J[c].mean()
        bs = np.array([X[rng.integers(0, n, n)].mean(0) for _ in range(n_boot)])
        for a, b, name in [("gate_mis_c", "def_mis", "gate-prompt mis"), ("gate_inf_c", "def_inf", "gate-prompt inf")]:
            diff = 100 * (bs[:, cols.index(a)] - bs[:, cols.index(b)])
            row[name] = 100 * (J[a].mean() - J[b].mean()); row[name + " lo"], row[name + " hi"] = np.percentile(diff, [2.5, 97.5])
        rows.append(row)
    return pd.DataFrame(rows)
