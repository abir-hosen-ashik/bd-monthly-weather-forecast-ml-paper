"""Supplementary figures for the round-2 revision (review2/figures)."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from r2_common import FIG, OUT, common

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
UNIT = {"Rainfall": "mm²", "Temperature": "°C²", "Humidity": "%²"}


def fig_xgb():
    c = pd.read_csv(OUT / "xgb_ntrees_curves.csv")
    s = pd.read_csv(OUT / "xgb_ntrees_summary.csv").set_index("Target")
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.8))
    for ax, t in zip(axes, common.TARGETS):
        g = c[c.Target == t]
        for lr, col in [(0.03, "#2b8cbe"), (0.1, "#e6550d")]:
            h = g[g.learning_rate == lr]
            sel = " (selected)" if lr == s.loc[t, "selected_lr"] else ""
            ax.plot(h.n_trees, h.val_MSE, color=col, lw=1.2, label=f"lr {lr}{sel}")
        ax.axvline(500, color="k", ls="--", lw=0.8)
        ax.axvline(s.loc[t, "best_n_trees"], color="#2ca25f", ls=":", lw=1.2)
        lo = g.val_MSE.min()
        ax.set_ylim(lo * 0.995, lo * 1.12)
        ax.set_title(t)
        ax.set_xlabel("number of trees")
        ax.set_ylabel(f"validation MSE ({UNIT[t]})")
        ax.legend(fontsize=5.5, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "figS1_xgb_ntrees.png")
    plt.close(fig)


def fig_mlp():
    d = pd.read_csv(OUT / "mlp_robustness.csv")
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.0), sharey=True)
    for ax, t in zip(axes, common.TARGETS):
        g = d[(d.Target == t) & (d.test_period != "2018-2022")]
        for inp, col, off in [("unscaled", "#bdbdbd", -0.18), ("standardised", "#2171b5", 0.18)]:
            h = g[g.inputs == inp]
            yrs = sorted(h.test_period.astype(int).unique())
            data = [h[h.test_period.astype(int) == y].R2.to_numpy() for y in yrs]
            bp = ax.boxplot(data, positions=np.arange(len(yrs)) + off, widths=0.3, patch_artist=True, showfliers=True,
                            flierprops=dict(markersize=2), medianprops=dict(color="k", lw=0.8))
            for b in bp["boxes"]:
                b.set_facecolor(col)
            ax.plot([], [], color=col, lw=6, label=f"{inp} inputs")
        ax.set_xticks(range(len(yrs)))
        ax.set_xticklabels(yrs, rotation=90, fontsize=6)
        ax.set_title(t)
        ax.set_ylim(-1.15, 1.02)
        ax.axhline(0, color="k", lw=0.5)
    axes[0].set_ylabel("test R² (10 seeds)")
    axes[0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.supxlabel("test year (trained on all earlier years)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "figS2_mlp_robustness.png")
    plt.close(fig)


def fig_shap():
    imp = pd.read_csv(OUT / "shap_stability_importance.csv.gz")
    imp = imp[imp.Config == "selected"]
    grp = pd.read_csv(OUT / "shap_stability_groups.csv.gz")
    grp = grp[grp.Config == "selected"]
    fig, axes = plt.subplots(2, 3, figsize=(8.2, 6.2))
    for j, t in enumerate(common.TARGETS):
        g = imp[imp.Target == t]
        top = g.groupby("feature").mean_abs_shap.mean().nlargest(8).index[::-1]
        ax = axes[0, j]
        for k, (m, col) in enumerate([("RF", "#9ecae1"), ("XGB", "#08519c")]):
            h = g[(g.Model == m) & g.feature.isin(top)]
            pos = np.arange(len(top)) + (k - 0.5) * 0.38
            data = [h[h.feature == f].mean_abs_shap.to_numpy() for f in top]
            bp = ax.boxplot(data, positions=pos, widths=0.33, vert=False, patch_artist=True, showfliers=False,
                            medianprops=dict(color="k", lw=0.8))
            for b in bp["boxes"]:
                b.set_facecolor(col)
            ax.plot([], [], color=col, lw=6, label=m)
        ax.set_yticks(range(len(top)))
        ax.set_yticklabels([f.replace("_lag", " lag").replace("_", " ").replace("nb ", "neighbour ") for f in top], fontsize=6)
        ax.set_title(f"{t}: predictors", fontsize=8)
        ax.set_xlabel("mean |SHAP| (25 fits)", fontsize=7)
        gg = grp[grp.Target == t]
        names = gg.groupby("group").mean_abs_group_shap.mean().sort_values().index
        ax = axes[1, j]
        for k, (m, col) in enumerate([("RF", "#9ecae1"), ("XGB", "#08519c")]):
            h = gg[gg.Model == m]
            pos = np.arange(len(names)) + (k - 0.5) * 0.38
            data = [h[h.group == n].mean_abs_group_shap.to_numpy() for n in names]
            bp = ax.boxplot(data, positions=pos, widths=0.33, vert=False, patch_artist=True, showfliers=False,
                            medianprops=dict(color="k", lw=0.8))
            for b in bp["boxes"]:
                b.set_facecolor(col)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels([n.replace(" (", "\n(") for n in names], fontsize=6)
        ax.set_title(f"{t}: predictor groups", fontsize=8)
        ax.set_xlabel("mean |group SHAP| (25 fits)", fontsize=7)
    axes[0, 0].legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "figS3_shap_stability.png")
    plt.close(fig)


if __name__ == "__main__":
    which = sys.argv[1:] or ["xgb", "mlp", "shap"]
    for w in which:
        {"xgb": fig_xgb, "mlp": fig_mlp, "shap": fig_shap}[w]()
        print("saved", w)
