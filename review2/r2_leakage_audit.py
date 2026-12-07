"""Reviewer 2, comment 4: audit that input standardisation uses training data only in every fold.

For every inner validation fold (5 blocks within <= 2017) and every outer test origin (2018-2022)
of the panel experiment, and for every scale-dependent model (Ridge, SVR, KNN), the fitted
pipeline is inspected: the StandardScaler mean and scale must equal the mean and standard
deviation of the TRAINING rows of that fold (and differ from those of training+test rows).
As a negative control, the same models are refitted with a scaler deliberately fitted on
training + test rows ("leaky"), to quantify how much a leak would change the test error.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from r2_common import OUT, common, pf, tuned_params
from features import DYN, add_fold_features, tabular_features
from models import make_estimator

MODELS = ["Ridge", "SVR", "KNN"]


def main():
    params = tuned_params()
    raw, df = pf.load_panel()
    checks, control = [], []
    for target in common.TARGETS:
        feats = tabular_features(target, DYN)
        folds = [("inner", a, (df.Year < a) & (df.Year <= 2017), (df.Year >= a) & (df.Year <= b))
                 for a, b in common.INNER_VAL_BLOCKS]
        folds += [("outer", Y, df.Year < Y, df.Year == Y) for Y in common.TEST_YEARS]
        for kind, key, trm, tem in folds:
            d = add_fold_features(df, target, trm)
            tr, te = d[trm], d[tem]
            Xtr, Xte = tr[feats].to_numpy(float), te[feats].to_numpy(float)
            for m in MODELS:
                est = make_estimator(m, params[(target, m)], 0).fit(Xtr, tr[target].to_numpy(float))
                sc = est.regressor_.named_steps["scale"]
                ok_mean = np.allclose(sc.mean_, Xtr.mean(0))
                ok_scale = np.allclose(sc.scale_, Xtr.std(0))
                allX = np.vstack([Xtr, Xte])
                differs = not np.allclose(sc.mean_, allX.mean(0))
                ty = est.transformer_
                ok_y = np.isclose(ty.mean_[0], tr[target].mean())
                checks.append({"Target": target, "fold": f"{kind} {key}", "Model": m, "n_train": len(tr), "n_test": len(te),
                               "scaler_mean_equals_train": ok_mean, "scaler_sd_equals_train": ok_scale,
                               "target_scaler_equals_train": bool(ok_y), "differs_from_train+test": differs})
                if kind == "outer":
                    p_ok = est.predict(Xte)
                    leaky = make_estimator(m, params[(target, m)], 0)
                    pipe = leaky.regressor
                    pipe.steps[0] = ("scale", StandardScaler().fit(allX))
                    Ztr = pipe.steps[0][1].transform(Xtr)
                    pipe.steps[1][1].fit(Ztr, StandardScaler().fit(tr[[target]]).transform(tr[[target]]).ravel())
                    ys = StandardScaler().fit(tr[[target]])
                    p_leak = ys.inverse_transform(pipe.steps[1][1].predict(pipe.steps[0][1].transform(Xte)).reshape(-1, 1)).ravel()
                    y = te[target].to_numpy(float)
                    control.append({"Target": target, "Year": key, "Model": m,
                                    "RMSE_train_only_scaler": float(np.sqrt(np.mean((p_ok - y) ** 2))),
                                    "RMSE_leaky_scaler": float(np.sqrt(np.mean((p_leak - y) ** 2)))})
            # PyTorch networks standardise inside TorchRegressor; inspect the statistics they store
            from dl import TorchRegressor
            vm = (tr.Year > tr.Year.max() - 3).to_numpy()
            net = TorchRegressor(kind="mlp", hidden=(8,), max_epochs=2, patience=1, seed=0)
            net.fit(Xtr, tr[target].to_numpy(float), val_mask=vm, refit=True)
            checks.append({"Target": target, "fold": f"{kind} {key}", "Model": "MLP/LSTM/GRU (TorchRegressor)",
                           "n_train": len(tr), "n_test": len(te),
                           "scaler_mean_equals_train": bool(np.allclose(net.xm, Xtr.mean(0))),
                           "scaler_sd_equals_train": bool(np.allclose(net.xs, Xtr.std(0) + 1e-8)),
                           "target_scaler_equals_train": bool(np.isclose(net.ym, tr[target].mean())),
                           "differs_from_train+test": not np.allclose(net.xm, np.vstack([Xtr, Xte]).mean(0))})
        print(target, "done", flush=True)
    c = pd.DataFrame(checks)
    c.to_csv(OUT / "leakage_audit_checks.csv", index=False)
    k = pd.DataFrame(control)
    k.to_csv(OUT / "leakage_audit_control.csv", index=False)
    print("fits inspected:", len(c), "| all scalers fitted on training rows only:",
          bool(c[["scaler_mean_equals_train", "scaler_sd_equals_train", "target_scaler_equals_train"]].all().all()),
          "| scaler differs from train+test statistics in", int(c["differs_from_train+test"].sum()), "fits")
    print(k.groupby(["Target", "Model"])[["RMSE_train_only_scaler", "RMSE_leaky_scaler"]].mean().round(3))


if __name__ == "__main__":
    main()
