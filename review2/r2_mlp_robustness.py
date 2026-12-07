"""Reviewer 2, comment 3: robustness of the MLP improvement obtained by input standardisation.

The (100, 50) MLP of the first submission is evaluated on the national series with unscaled
and with standardised inputs (scalers fitted on the training years only), for
  * every single test year Y = 2010, ..., 2022 (rolling origin: train on years < Y), and
  * the 5-year test period 2018-2022 used in the manuscript,
each with 10 random seeds. Reported: test R^2 and RMSE per seed.
"""
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from r2_common import OUT, common, nat

YEARS = list(range(2010, 2023))


def est(target, scaled, seed):
    m = nat.base_est("MLP", nat.MANUAL[target]["MLP"], seed)
    if scaled:
        return TransformedTargetRegressor(Pipeline([("s", StandardScaler()), ("m", m)]), transformer=StandardScaler())
    return TransformedTargetRegressor(m, transformer=MinMaxScaler())


def main():
    df = pd.read_csv(common.SRC_NATIONAL_1980).sort_values(["Year", "Month"]).reset_index(drop=True)
    rows = []
    for target in common.TARGETS:
        X = nat.corrected_features(df, target)
        y = df[target].to_numpy(float)
        periods = [(str(Y), df.Year < Y, df.Year == Y) for Y in YEARS] + [("2018-2022", df.Year < 2018, df.Year >= 2018)]
        for name, tr, te in periods:
            tr, te = tr.to_numpy(), te.to_numpy()
            for scaled in (False, True):
                for sd in common.SEEDS:
                    p = est(target, scaled, sd).fit(X[tr], y[tr]).predict(X[te])
                    rows.append({"Target": target, "test_period": name, "inputs": "standardised" if scaled else "unscaled",
                                 "Seed": sd, "R2": common.r2(y[te], p), "RMSE": float(np.sqrt(np.mean((p - y[te]) ** 2)))})
            print(target, name, flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "mlp_robustness.csv", index=False)
    s = d.groupby(["Target", "inputs", "test_period"]).R2.agg(["mean", "std", "min", "max"]).round(3)
    s.to_csv(OUT / "mlp_robustness_summary.csv")
    yrs = d[d.test_period != "2018-2022"]
    print(yrs.groupby(["Target", "inputs"]).R2.agg(["mean", "std", "min", "max"]).round(3))
    print(d[d.test_period == "2018-2022"].groupby(["Target", "inputs"]).R2.agg(["mean", "std", "min", "max"]).round(3))


if __name__ == "__main__":
    main()
