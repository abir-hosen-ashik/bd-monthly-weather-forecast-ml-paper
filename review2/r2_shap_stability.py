"""Reviewer 2, comments 5 and 6: physical validity and statistical reliability of the SHAP results.

For RF and XGB and every target:
  1. Stability: models are re-fitted for every test origin Y = 2018..2022 (train < Y) and 5 random
     seeds; SHAP values (TreeExplainer) are computed for the 288 station-months of year Y.
     Rank agreement of the feature importances (Spearman rho, top-5 overlap) is computed between
     seeds, between test years, between RF and XGB and between the selected and the second-best
     hyperparameter configuration.
  2. Correlated predictors: Spearman correlations and variance inflation factors of the predictors,
     grouped SHAP (sum of SHAP values within physically defined groups of correlated predictors)
     and grouped permutation importance (all predictors of a group permuted jointly).
  3. Effect direction: sign of the correlation between a predictor and its SHAP value, per fit.
  4. Interactions: XGB SHAP interaction values per test year and seed; stability of the ranking of
     the strongest pairs.
"""
import itertools

import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr

from r2_common import OUT, common, pf, tuned_params, tuning_log
from features import DYN, add_fold_features, tabular_features
from models import make_estimator

SEEDS = [0, 1, 2, 3, 4]
INT_SEEDS = [0, 1, 2]


def groups(target, feats):
    g = {}
    for f in feats:
        if f.startswith(target) or f == f"nb_{target}_lag1":
            g[f] = "Target history"
        elif f in ("clim", "Month_sin", "Month_cos"):
            g[f] = "Seasonal climatology"
        elif f in ("Latitude", "Longitude"):
            g[f] = "Location"
        elif f.startswith(("Pressure", "Wind")):
            g[f] = "Circulation (pressure, wind)"
        elif f.startswith("Temperature"):
            g[f] = "Thermal"
        else:
            g[f] = "Moisture (humidity, dew point, rainfall)"
    return g


def second_best(target, model):
    log = [r for r in tuning_log() if r.get("Target") == target and r.get("Model") == model and "params" in r]
    log = sorted(log, key=lambda r: r["inner_MSE"])
    return log[1]["params"] if len(log) > 1 else None


def vif(X):
    X = (X - X.mean(0)) / (X.std(0) + 1e-12)
    out = []
    for j in range(X.shape[1]):
        others = np.delete(X, j, axis=1)
        beta, *_ = np.linalg.lstsq(others, X[:, j], rcond=None)
        r2 = 1 - np.sum((X[:, j] - others @ beta) ** 2) / np.sum(X[:, j] ** 2)
        out.append(1 / max(1 - r2, 1e-6))
    return out


def topk(a, b, k=5):
    return len(set(a.nlargest(k).index) & set(b.nlargest(k).index)) / k


def main():
    params = tuned_params()
    raw, df = pf.load_panel()
    imp_rows, grp_rows, perm_rows, sign_rows, int_rows, corr_rows = [], [], [], [], [], []
    rng = np.random.default_rng(0)
    for target in common.TARGETS:
        feats = tabular_features(target, DYN)
        gmap = groups(target, feats)
        gnames = sorted(set(gmap.values()))
        # ---- correlation structure of the predictors (training period)
        d0 = add_fold_features(df, target, df.Year < 2018)
        X0 = d0[d0.Year < 2018][feats].to_numpy(float)
        rho = spearmanr(X0).correlation
        v = vif(X0)
        for i, j in itertools.combinations(range(len(feats)), 2):
            corr_rows.append({"Target": target, "f1": feats[i], "f2": feats[j], "spearman": rho[i, j]})
        for f, vv in zip(feats, v):
            corr_rows.append({"Target": target, "f1": f, "f2": "VIF", "spearman": vv})
        for model in ["RF", "XGB"]:
            configs = [("selected", params[(target, model)])]
            sb = second_best(target, model)
            if sb is not None:
                configs.append(("second-best", sb))
            for cname, p in configs:
                for Y in common.TEST_YEARS:
                    if cname == "second-best" and Y != 2018:
                        continue
                    trm = df.Year < Y
                    d = add_fold_features(df, target, trm)
                    tr, te = d[trm], d[d.Year == Y]
                    Xtr, Xte, yte = tr[feats].to_numpy(float), te[feats].to_numpy(float), te[target].to_numpy(float)
                    for sd in (SEEDS if cname == "selected" else SEEDS[:3]):
                        est = make_estimator(model, p, sd).fit(Xtr, tr[target].to_numpy(float))
                        sc, m = est.named_steps["scale"], est.named_steps["model"]
                        Z = sc.transform(Xte)
                        ex = shap.TreeExplainer(m)
                        sv = ex.shap_values(Z)
                        key = {"Target": target, "Model": model, "Config": cname, "Year": Y, "Seed": sd}
                        for k, f in enumerate(feats):
                            imp_rows.append({**key, "feature": f, "mean_abs_shap": float(np.abs(sv[:, k]).mean())})
                            if np.std(Xte[:, k]) > 0:
                                sign_rows.append({**key, "feature": f, "corr_value_shap": float(np.corrcoef(Xte[:, k], sv[:, k])[0, 1])})
                        for gname in gnames:
                            idx = [k for k, f in enumerate(feats) if gmap[f] == gname]
                            grp_rows.append({**key, "group": gname, "mean_abs_group_shap": float(np.abs(sv[:, idx].sum(1)).mean())})
                        if cname == "selected" and sd == 0:
                            base = np.mean((est.predict(Xte) - yte) ** 2)
                            for gname in gnames:
                                idx = [k for k, f in enumerate(feats) if gmap[f] == gname]
                                inc = []
                                for _ in range(10):
                                    Xp = Xte.copy()
                                    perm = rng.permutation(len(Xp))
                                    Xp[:, idx] = Xp[perm][:, idx]
                                    inc.append(np.mean((est.predict(Xp) - yte) ** 2) - base)
                                perm_rows.append({**key, "group": gname, "delta_MSE": float(np.mean(inc)),
                                                  "delta_MSE_rel_%": float(100 * np.mean(inc) / base)})
                        if model == "XGB" and cname == "selected" and sd in INT_SEEDS:
                            iv = np.abs(ex.shap_interaction_values(Z)).mean(0)
                            for i, j in itertools.combinations(range(len(feats)), 2):
                                int_rows.append({**key, "pair": f"{feats[i]} x {feats[j]}", "strength": float(2 * iv[i, j])})
                    print(target, model, cname, Y, flush=True)
    for name, rows in [("shap_stability_importance", imp_rows), ("shap_stability_groups", grp_rows),
                       ("shap_grouped_permutation", perm_rows), ("shap_effect_signs", sign_rows),
                       ("shap_interaction_stability", int_rows), ("predictor_correlation", corr_rows)]:
        pd.DataFrame(rows).to_csv(OUT / f"{name}.csv.gz", index=False)
    summarise()


def summarise():
    imp = pd.read_csv(OUT / "shap_stability_importance.csv.gz")
    rows = []
    for (t, m), g in imp[imp.Config == "selected"].groupby(["Target", "Model"]):
        P = g.pivot_table(index="feature", columns=["Year", "Seed"], values="mean_abs_shap")
        seed_r, seed_k = [], []
        for Y in P.columns.levels[0]:
            cols = [c for c in P.columns if c[0] == Y]
            for a, b in itertools.combinations(cols, 2):
                seed_r.append(spearmanr(P[a], P[b]).correlation)
                seed_k.append(topk(P[a], P[b]))
        Yavg = g.groupby(["Year", "feature"]).mean_abs_shap.mean().unstack(0)
        year_r = [spearmanr(Yavg[a], Yavg[b]).correlation for a, b in itertools.combinations(Yavg.columns, 2)]
        year_k = [topk(Yavg[a], Yavg[b]) for a, b in itertools.combinations(Yavg.columns, 2)]
        rows.append({"Target": t, "Model": m, "comparison": "between seeds (same test year)",
                     "spearman_mean": np.mean(seed_r), "spearman_min": np.min(seed_r), "top5_overlap_mean": np.mean(seed_k)})
        rows.append({"Target": t, "Model": m, "comparison": "between test years 2018-2022",
                     "spearman_mean": np.mean(year_r), "spearman_min": np.min(year_r), "top5_overlap_mean": np.mean(year_k)})
        sel = imp[(imp.Target == t) & (imp.Model == m) & (imp.Year == 2018)]
        a = sel[sel.Config == "selected"].groupby("feature").mean_abs_shap.mean()
        b = sel[sel.Config == "second-best"].groupby("feature").mean_abs_shap.mean()
        if len(b):
            rows.append({"Target": t, "Model": m, "comparison": "selected vs second-best configuration",
                         "spearman_mean": spearmanr(a, b.reindex(a.index)).correlation, "spearman_min": np.nan,
                         "top5_overlap_mean": topk(a, b.reindex(a.index))})
    for t, g in imp[imp.Config == "selected"].groupby("Target"):
        rf = g[g.Model == "RF"].groupby(["Year", "feature"]).mean_abs_shap.mean().unstack(0)
        xg = g[g.Model == "XGB"].groupby(["Year", "feature"]).mean_abs_shap.mean().unstack(0)
        r = [spearmanr(rf[Y], xg[Y].reindex(rf.index)).correlation for Y in rf.columns]
        k = [topk(rf[Y], xg[Y].reindex(rf.index)) for Y in rf.columns]
        rows.append({"Target": t, "Model": "RF vs XGB", "comparison": "RF vs XGB (same test year)",
                     "spearman_mean": np.mean(r), "spearman_min": np.min(r), "top5_overlap_mean": np.mean(k)})
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "shap_stability_summary.csv", index=False)
    grp = pd.read_csv(OUT / "shap_stability_groups.csv.gz")
    gs = grp[grp.Config == "selected"].groupby(["Target", "Model", "group"]).mean_abs_group_shap.agg(["mean", "std"]).round(3)
    gs.to_csv(OUT / "shap_group_importance.csv")
    perm = pd.read_csv(OUT / "shap_grouped_permutation.csv.gz")
    ps = perm.groupby(["Target", "Model", "group"])["delta_MSE_rel_%"].agg(["mean", "std"]).round(1)
    ps.to_csv(OUT / "grouped_permutation_summary.csv")
    sg = pd.read_csv(OUT / "shap_effect_signs.csv.gz")
    sg = sg[sg.Config == "selected"]
    sgs = sg.groupby(["Target", "Model", "feature"]).corr_value_shap.agg(
        mean="mean", share_positive=lambda x: float((x > 0).mean()), n="count").round(3)
    sgs.to_csv(OUT / "shap_sign_consistency.csv")
    it = pd.read_csv(OUT / "shap_interaction_stability.csv.gz")
    irows = []
    for t, g in it.groupby("Target"):
        P = g.pivot_table(index="pair", columns=["Year", "Seed"], values="strength")
        r = [spearmanr(P[a], P[b]).correlation for a, b in itertools.combinations(P.columns, 2)]
        k = [topk(P[a], P[b]) for a, b in itertools.combinations(P.columns, 2)]
        top = P.mean(1).nlargest(5)
        share_in_top5 = {pair: float(np.mean([pair in set(P[c].nlargest(5).index) for c in P.columns])) for pair in top.index}
        irows.append({"Target": t, "spearman_mean": np.mean(r), "spearman_min": np.min(r), "top5_overlap_mean": np.mean(k),
                      "top5_pairs": "; ".join(f"{p} ({share_in_top5[p]:.0%})" for p in top.index)})
    pd.DataFrame(irows).to_csv(OUT / "shap_interaction_summary.csv", index=False)
    cr = pd.read_csv(OUT / "predictor_correlation.csv.gz")
    hi = cr[(cr.f2 != "VIF") & (cr.spearman.abs() >= 0.8)].sort_values("spearman", key=abs, ascending=False)
    hi.to_csv(OUT / "predictor_high_correlations.csv", index=False)
    print(s.round(3).to_string())
    print(pd.DataFrame(irows).to_string())


if __name__ == "__main__":
    main()
