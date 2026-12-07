"""Reviewer 2, comments 2 and 9: practical advantage of ML over the SARIMA benchmark.

Using the rolling-origin test predictions of the panel experiment (2018-2022, 24 stations), the
SARIMA forecast is combined with ML forecasts by equal-weight averaging (no weights are fitted, so no
information from the test period is used). Combinations are verified with the same metrics and
Diebold-Mariano tests (HLN correction, Holm adjustment) as the individual models.
"""
import importlib

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from r2_common import OUT, common

an = importlib.import_module("30_analysis")
ML = ["Ridge", "RF", "SVR", "KNN", "XGB", "MLP", "LSTM", "GRU"]


def main():
    df = an.load()
    sm = an.seed_mean(df)
    rows, dm_rows, series = [], [], []
    for target in common.TARGETS:
        g = sm[sm.Target == target]
        P = g.pivot_table(index=["Station", "Year", "Month", "t"], columns="Model", values="pred", observed=True)
        y = g.groupby(["Station", "Year", "Month", "t"]).y.first().reindex(P.index)
        clim = g.groupby(["Station", "Year", "Month", "t"]).clim.first().reindex(P.index)
        cands = {m: P[m] for m in ["Climatology", "SARIMA"] + ML}
        cands["ML ensemble (mean of 8 ML models)"] = P[ML].mean(1)
        for m in ML:
            cands[f"SARIMA + {m}"] = (P["SARIMA"] + P[m]) / 2
        cands["SARIMA + ML ensemble"] = (P["SARIMA"] + P[ML].mean(1)) / 2
        if target == "Rainfall":
            cands = {k: v.clip(lower=0) for k, v in cands.items()}
        for name, pr in cands.items():
            rows.append({"Target": target, "Forecast": name, **common.metrics(y, pr, clim)})
        t_index = P.index.get_level_values("t")
        loss = {name: ((pr - y) ** 2).groupby(t_index).mean() for name, pr in cands.items()}
        for name in [k for k in cands if k.startswith("SARIMA +") or k.startswith("ML ensemble")]:
            for ref in ["SARIMA", "best single ML"]:
                if ref == "best single ML":
                    refname = min(ML, key=lambda m: float(np.mean(loss[m])))
                else:
                    refname = ref
                d = (loss[refname] - loss[name]).dropna()
                stat, p = an.dm_test(d.to_numpy())
                dm_rows.append({"Target": target, "Combination": name, "Reference": refname, "mean_loss_reduction": d.mean(),
                                "DM_HLN": stat, "p_value": p})
        series.append(pd.DataFrame({k: v for k, v in cands.items()}).assign(y=y, Target=target).reset_index())
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "combination_metrics.csv", index=False)
    dm = pd.DataFrame(dm_rows)
    dm["p_holm"] = np.nan
    for (t, r), idx in dm.groupby(["Target", dm.Reference == "SARIMA"]).groups.items():
        dm.loc[idx, "p_holm"] = multipletests(dm.loc[idx, "p_value"], method="holm")[1]
    dm.to_csv(OUT / "combination_dm.csv", index=False)
    pd.set_option("display.width", 200)
    print(out[["Target", "Forecast", "RMSE", "MAE", "Bias", "MSESS_clim"]].round(3).to_string())
    print(dm.round(4).to_string())


if __name__ == "__main__":
    main()
