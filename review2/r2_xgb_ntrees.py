"""Reviewer 2, comment 7: was the XGBoost search space for the number of trees large enough?

For each target, XGBoost is refitted with up to 3000 trees on each of the five rolling-origin
validation blocks (development period <= 2017 only) for the selected configuration and for the
other learning rate, and the pooled validation MSE is recorded after every 50 trees.
The number of trees that minimises validation MSE is then used to re-run the 2018-2022
rolling-origin test (10 seeds), so the effect on the reported test skill can be quantified.
"""
import numpy as np
import pandas as pd

from r2_common import OUT, common, pf, tuned_params
from features import DYN, add_fold_features, tabular_features
from models import make_estimator

MAX_TREES = 3000
STEP = 50


def curves(df, target, params):
    dev = df[df.Year <= 2017]
    feats = tabular_features(target, DYN)
    rows = []
    for lr in sorted({params["learning_rate"], 0.03, 0.1}):
        p = dict(params, n_estimators=MAX_TREES, learning_rate=lr)
        sq = {k: [] for k in range(STEP, MAX_TREES + 1, STEP)}
        for a, b in common.INNER_VAL_BLOCKS:
            trm = dev.Year < a
            d = add_fold_features(dev, target, trm)
            tr, va = d[trm], d[(d.Year >= a) & (d.Year <= b)]
            est = make_estimator("XGB", p, 0).fit(tr[feats].to_numpy(float), tr[target].to_numpy(float))
            Xv = est.named_steps["scale"].transform(va[feats].to_numpy(float))
            booster = est.named_steps["model"]
            yv = va[target].to_numpy(float)
            for k in sq:
                pr = booster.predict(Xv, iteration_range=(0, k))
                if target == "Rainfall":
                    pr = np.clip(pr, 0, None)
                sq[k].append((pr - yv) ** 2)
        for k, v in sq.items():
            rows.append({"Target": target, "learning_rate": lr, "n_trees": k, "val_MSE": float(np.mean(np.concatenate(v)))})
        print(target, lr, "done", flush=True)
    return pd.DataFrame(rows)


def retest(df, target, params, n_trees):
    feats = tabular_features(target, DYN)
    rows = []
    for Y in common.TEST_YEARS:
        trm = df.Year < Y
        d = add_fold_features(df, target, trm)
        tr, te = d[trm], d[d.Year == Y]
        for sd in common.SEEDS:
            est = make_estimator("XGB", dict(params, n_estimators=n_trees), sd)
            est.fit(tr[feats].to_numpy(float), tr[target].to_numpy(float))
            pr = est.predict(te[feats].to_numpy(float))
            if target == "Rainfall":
                pr = np.clip(pr, 0, None)
            rows.append(te[["Station", "Year", "Month", target, "clim"]].rename(columns={target: "y"}).assign(pred=pr, Seed=sd))
    return pd.concat(rows)


def main():
    params = tuned_params()
    raw, df = pf.load_panel()
    allc, summ = [], []
    for target in common.TARGETS:
        p = params[(target, "XGB")]
        c = curves(df, target, p)
        allc.append(c)
        sel = c[c.learning_rate == p["learning_rate"]].set_index("n_trees").val_MSE
        best_n = int(sel.idxmin())
        best_any = c.loc[c.val_MSE.idxmin()]
        res = retest(df, target, p, best_n)
        res.to_csv(OUT / f"xgb_retest_{target}.csv.gz", index=False)
        m = res.groupby("Seed").apply(lambda g: pd.Series(common.metrics(g.y, g.pred, g.clim)))
        summ.append({"Target": target, "selected_lr": p["learning_rate"], "val_MSE_at_500": sel.loc[500],
                     "best_n_trees": best_n, "val_MSE_at_best": sel.min(),
                     "val_improvement_%": 100 * (sel.loc[500] - sel.min()) / sel.loc[500],
                     "overall_best_lr": best_any.learning_rate, "overall_best_n": int(best_any.n_trees),
                     "overall_best_val_MSE": best_any.val_MSE,
                     "test_RMSE_best_n": m.RMSE.mean(), "test_RMSE_best_n_sd": m.RMSE.std(),
                     "test_MSESS_best_n": m.MSESS_clim.mean(), "test_MSESS_best_n_sd": m.MSESS_clim.std()})
    pd.concat(allc).to_csv(OUT / "xgb_ntrees_curves.csv", index=False)
    s = pd.DataFrame(summ)
    s.to_csv(OUT / "xgb_ntrees_summary.csv", index=False)
    print(s.round(4).to_string())


if __name__ == "__main__":
    main()
