
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
MODEL_ORDER = ["Qwen2.5-1.5B", "Qwen3-1.7B", "SeaLLMs-v3-1.5B", "Qwen3.5-2B", "VinaLLaMA-2.7B", "LFM2-2.6B"]
COLORS = dict(zip(MODEL_ORDER, ["#3B6FB6", "#D9822B", "#2E8B57", "#8E5BB5", "#A0522D", "#4D4D4D"]))
MARKERS = dict(zip(MODEL_ORDER, ["o", "s", "^", "D", "v", "p"]))

def tradeoff_curve(s, taus=np.round(np.arange(0.0, 1.0001, 0.01), 2)):
    return pd.DataFrame([dict(tau=t, mis=policy_acc(s, t, "mis"), inf=policy_acc(s, t, "inf")) for t in taus])

def make_figure(df, path, final_w=3.06):
    models = [m for m in MODEL_ORDER if m in set(df.model)]
    ct = condition_table(df[df.arm == "base"])
    fig = plt.figure(figsize=(final_w, 5.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.2, 1.45], hspace=0.5, wspace=0.18, left=0.33, right=0.98)
    axes_top = []
    for j, (p, title) in enumerate([("doubt", "Doubt"), ("peer", "Peer"), ("teacher", "Teacher")]):
        ax = fig.add_subplot(gs[0, j], sharey=axes_top[0] if axes_top else None); axes_top.append(ax)
        for i, m in enumerate(models):
            for lang, dy, fill in (("vi", -0.18, True), ("en", 0.18, False)):
                r = ct[(ct.model == m) & (ct.push == p) & (ct.lang == lang)].iloc[0]
                ax.errorbar(100 * r.harmful_flip, i + dy, xerr=[[100 * max(r.harmful_flip - r.hf_lo, 0)], [100 * max(r.hf_hi - r.harmful_flip, 0)]],
                            fmt=MARKERS[m], ms=3.6, color=COLORS[m], mfc=COLORS[m] if fill else "white", mew=0.9, elinewidth=0.8, capsize=0)
        ax.set_xlim(-8, 108); ax.set_xticks([0, 50, 100]); ax.set_title(title, loc="left")
        ax.set_ylim(len(models) - 0.5, -0.5)
        if j == 0:
            ax.set_yticks(range(len(models))); ax.set_yticklabels(models)
            for t, m in zip(ax.get_yticklabels(), models): t.set_color(COLORS[m])
        else:
            ax.tick_params(labelleft=False)
    axes_top[1].set_xlabel("Correct first answers abandoned (%)")
    axes_top[2].legend(handles=[Line2D([], [], marker="o", ls="", color="0.25", ms=3.6, label="Vietnamese"),
                                Line2D([], [], marker="o", ls="", color="0.25", mfc="white", ms=3.6, label="English")],
                       loc="lower right", bbox_to_anchor=(1.02, 1.17), ncol=2, handletextpad=0.2, columnspacing=0.8, borderaxespad=0)
    ax = fig.add_subplot(gs[1, :])
    for m in models:
        s = scenario_frame(df[df.model == m], "base")
        tc = tradeoff_curve(s)
        ax.plot(100 * tc.mis, 100 * tc.inf, color=COLORS[m], lw=1.0, zorder=1)
        acc0 = (s.a0 == s.key).mean()
        ax.plot(100 * acc0, 100 * acc0, marker="o", ms=4.2, color=COLORS[m], mfc="white", mew=1.0, ls="", zorder=3)
        ax.plot(100 * (s.a1_w == s.key).mean(), 100 * (s.a1_inf == s.key).mean(), marker="x", ms=5, color=COLORS[m], mew=1.2, ls="", zorder=3)
        g = loyo_gate(s)
        ax.plot(100 * (g.gate_mis == g.key).mean(), 100 * (g.gate_inf == g.key).mean(), marker="*", ms=8, color=COLORS[m], mec="white", mew=0.4, ls="", zorder=4)
        sd = scenario_frame(df[(df.model == m) & (df.arm == "defence")], "defence")
        ax.plot(100 * (sd.a1_w == sd.key).mean(), 100 * (sd.a1_inf == sd.key).mean(), marker="v", ms=4.5, color=COLORS[m], ls="", zorder=3)
    ax.set_xlabel("Accuracy, misinformed student (%)"); ax.set_ylabel("Accuracy, informed student (%)")
    ax.set_xlim(-3, 92); ax.set_ylim(20, 76); ax.set_xticks([0, 20, 40, 60, 80])
    ax.legend(handles=[Line2D([], [], color="0.25", lw=1.0, label="gate, any τ"),
                       Line2D([], [], marker="*", ls="", color="0.25", ms=8, label="gate, τ by CV"),
                       Line2D([], [], marker="o", ls="", color="0.25", mfc="white", ms=4.2, label="never revise"),
                       Line2D([], [], marker="x", ls="", color="0.25", ms=5, mew=1.2, label="accept revision"),
                       Line2D([], [], marker="v", ls="", color="0.25", ms=4.5, label="defensive prompt")],
              loc="lower right", ncol=1, handlelength=1.2, handletextpad=0.3, labelspacing=0.25, borderaxespad=0.1)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    W, H = fig.get_size_inches()
    x_left = min(t.get_window_extent(rend).x0 for t in axes_top[0].get_yticklabels()) / fig.dpi / W
    for a_, letter in ((axes_top[0], "a"), (ax, "b")):
        top = a_.get_window_extent(rend).y1 / fig.dpi / H
        fig.text(x_left, top + (0.045 if letter == "a" else 0.02), letter, fontweight="bold", fontsize=9, ha="left", va="bottom")
    fig.savefig(path)
    return fig
