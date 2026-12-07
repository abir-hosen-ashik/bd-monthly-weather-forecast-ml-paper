"""Supplementary Material for the round-2 revision: Tables S1-S6 and Figures S1-S3 (A4).

Output: review2/Supplementary_Material.docx
"""
import docx
import pandas as pd
from docx.enum.section import WD_ORIENT
from docx.shared import Mm, Pt

from r2_common import FIG, OUT, R2, common
from docbuilder import Builder

DST = R2 / "Supplementary_Material.docx"
TITLE = "Leakage Controlled Machine Learning Forecasting of Rainfall, Temperature and Humidity Across Bangladesh"
UNIT = {"Rainfall": "mm", "Temperature": "°C", "Humidity": "%"}


def f(x, d=3):
    return "–" if pd.isna(x) else f"{x:.{d}f}"


def nice(name):
    return name.replace("_lag", " lag").replace("nb_", "neighbour ").replace("_", " ")


def table_s1(B):
    s = pd.read_csv(OUT / "xgb_ntrees_summary.csv")
    main = pd.read_csv(common.RESULTS / "tables" / "main_metrics.csv")
    main = main[main.Model == "XGB"].set_index("Target")
    rows = []
    for r in s.itertuples():
        t = r.Target
        rows.append([t, f"{r.selected_lr:g}", f(r.val_MSE_at_500, 3 if t != "Rainfall" else 0), str(int(r.best_n_trees)),
                     f(r.val_MSE_at_best, 3 if t != "Rainfall" else 0), f(getattr(r, "_6"), 2),
                     f"{main.loc[t, 'RMSE']:.3f} / {main.loc[t, 'MSESS_clim']:.3f}",
                     f"{r.test_RMSE_best_n:.3f} ± {r.test_RMSE_best_n_sd:.3f} / {r.test_MSESS_best_n:.3f}"])
    B.table_caption("Table S1 XGBoost: validation error as a function of the number of trees (selected learning rate, 50-3,000 "
                    "trees, five rolling-origin validation blocks) and 2018-2022 test error with 500 trees (main text, Table 11) "
                    "and with the validation-optimal number of trees (10 seeds)")
    B.table(["Target", "Learning rate", "Validation MSE, 500 trees", "Optimal trees", "Validation MSE, optimal",
             "Improvement (%)", "Test RMSE / MSESS, 500 trees", "Test RMSE / MSESS, optimal trees"], rows, font=14,
            note="Validation error increases monotonically beyond the optimum up to 3,000 trees for both learning rates "
                 "(Figure S1); the upper limit of the search space (500 trees) was therefore not binding.")


def table_s2(B):
    c = pd.read_csv(OUT / "leakage_audit_checks.csv")
    k = pd.read_csv(OUT / "leakage_audit_control.csv")
    g = c.groupby("Model").agg(n=("Target", "size"), mean=("scaler_mean_equals_train", "mean"),
                               sd=("scaler_sd_equals_train", "mean"), y=("target_scaler_equals_train", "mean"),
                               diff=("differs_from_train+test", "mean"))
    rows = [[m, str(int(r.n)), f"{100 * r['mean']:.0f} %", f"{100 * r.sd:.0f} %", f"{100 * r.y:.0f} %", f"{100 * r['diff']:.0f} %"]
            for m, r in g.iterrows()]
    B.table_caption("Table S2 Audit of the standardisation step: share of fitted models (5 inner validation folds and 5 outer "
                    "test origins per target) whose stored scaling statistics equal those of the training rows of the fold")
    B.table(["Model", "Fits", "Input mean = training", "Input SD = training", "Target scaler = training",
             "Differs from training + test"], rows, font=14)
    kk = k.groupby(["Target", "Model"])[["RMSE_train_only_scaler", "RMSE_leaky_scaler"]].mean().reset_index()
    rows = [[r.Target, r.Model, f"{r.RMSE_train_only_scaler:.3f}", f"{r.RMSE_leaky_scaler:.3f}",
             f"{100 * (r.RMSE_leaky_scaler - r.RMSE_train_only_scaler) / r.RMSE_train_only_scaler:+.2f}"] for r in kk.itertuples()]
    B.table_caption("Table S2 (continued) Negative control: mean 2018-2022 test RMSE when the input scaler is fitted on the "
                    "training rows only (as in the study) and when it is deliberately fitted on training and test rows")
    B.table(["Target", "Model", "RMSE, training-only scaler", "RMSE, leaky scaler", "Change (%)"], rows, font=14)


def table_s3(B):
    d = pd.read_csv(OUT / "mlp_robustness.csv")
    d["period"] = d.test_period.astype(str)
    rows = []
    for t in common.TARGETS:
        for per in ["2018-2022"] + sorted(p for p in d.period.unique() if p != "2018-2022"):
            g = d[(d.Target == t) & (d.period == per)]
            if not len(g):
                continue
            u = g[g.inputs == "unscaled"].R2
            s = g[g.inputs == "standardised"].R2
            rows.append([t, per, f"{u.mean():.3f} ± {u.std():.3f}", f"{u.min():.2f} to {u.max():.2f}",
                         f"{s.mean():.3f} ± {s.std():.3f}", f"{s.min():.2f} to {s.max():.2f}"])
    B.table_caption("Table S3 National MLP: test R² (mean ± SD and range over 10 seeds) with unscaled and standardised inputs "
                    "for the 2018-2022 test period and for every single test year 2010-2022 (trained on all earlier years)")
    B.table(["Target", "Test period", "Unscaled: mean ± SD", "Unscaled: range", "Standardised: mean ± SD",
             "Standardised: range"], rows, font=13)


def table_s4(B):
    hc = pd.read_csv(OUT / "predictor_high_correlations.csv")
    cr = pd.read_csv(OUT / "predictor_correlation.csv.gz")
    vif = cr[cr.f2 == "VIF"].set_index(["Target", "f1"]).spearman
    rows = []
    for t in common.TARGETS:
        for r in hc[hc.Target == t].head(8).itertuples():
            rows.append([t, f"{nice(r.f1)} / {nice(r.f2)}", f"{r.spearman:.2f}"])
    B.table_caption("Table S4 Most strongly correlated predictor pairs (|Spearman ρ| ≥ 0.8, training period 1981-2017, "
                    "up to eight pairs per target)")
    B.table(["Target", "Predictor pair", "Spearman ρ"], rows, font=14)
    rows = []
    for t in common.TARGETS:
        v = vif.loc[t].sort_values(ascending=False).head(6)
        rows.append([t, "; ".join(f"{nice(i)} ({'∞' if x > 1e4 else f'{x:.0f}'})" for i, x in v.items()),
                     f"{(vif.loc[t] > 10).sum()} of {len(vif.loc[t])}"])
    B.table_caption("Table S4 (continued) Largest variance inflation factors (VIF) of the predictors")
    B.table(["Target", "Predictors with the largest VIF", "Predictors with VIF > 10"], rows, font=14,
            note="∞: exact linear dependence (the three-month rolling mean is the average of lags 1-3), so the VIF is "
                 "unbounded. Tree ensembles are not affected numerically, but the attribution within such a set is not "
                 "identifiable; see the grouped analysis in Table S5.")


def table_s5(B):
    s = pd.read_csv(OUT / "shap_stability_summary.csv")
    rows = [[r.Target, r.Model, r.comparison, f(r.spearman_mean, 2), f(r.spearman_min, 2), f"{100 * r.top5_overlap_mean:.0f} %"]
            for r in s.itertuples()]
    B.table_caption("Table S5 Stability of SHAP feature importance (RF and XGBoost, test origins 2018-2022, 5 seeds): "
                    "Spearman rank correlation and overlap of the five most important predictors")
    B.table(["Target", "Model", "Comparison", "Spearman ρ (mean)", "Spearman ρ (min)", "Top-5 overlap"], rows, font=13)
    gs = pd.read_csv(OUT / "shap_group_importance.csv")
    gp = pd.read_csv(OUT / "grouped_permutation_summary.csv")
    m = gs.merge(gp, on=["Target", "Model", "group"], suffixes=("_shap", "_perm"))
    rows = [[r.Target, r.Model, r.group, f"{r.mean_shap:.3f} ± {r.std_shap:.3f}", f"{r.mean_perm:.1f} ± {r.std_perm:.1f}"]
            for r in m.sort_values(["Target", "Model", "mean_shap"], ascending=[True, True, False]).itertuples()]
    B.table_caption("Table S5 (continued) Importance of physically defined predictor groups: mean absolute grouped SHAP value "
                    "(25 fits) and grouped permutation importance (increase of test MSE, %, when all predictors of the group "
                    "are permuted jointly; 5 test years)")
    B.table(["Target", "Model", "Predictor group", "Grouped |SHAP| (target units)", "Grouped permutation ΔMSE (%)"], rows,
            font=13)
    it = pd.read_csv(OUT / "shap_interaction_summary.csv")
    rows = [[r.Target, f(r.spearman_mean, 2), f"{100 * r.top5_overlap_mean:.0f} %", nice(r.top5_pairs).replace(" x ", " × ")]
            for r in it.itertuples()]
    B.table_caption("Table S5 (continued) Stability of XGBoost SHAP interaction values (5 test years × 3 seeds): rank agreement "
                    "between fits and the five strongest pairs with the share of fits in which each is among the top five")
    B.table(["Target", "Spearman ρ (mean)", "Top-5 overlap", "Strongest pairs (share of fits in top 5)"], rows, font=13)


def table_s6(B):
    m = pd.read_csv(OUT / "combination_metrics.csv")
    dm = pd.read_csv(OUT / "combination_dm.csv")
    dm = dm[dm.Reference == "SARIMA"].set_index(["Target", "Combination"])
    keep = ["Climatology", "SARIMA", "ML ensemble (mean of 8 ML models)"]
    rows = []
    for t in common.TARGETS:
        g = m[m.Target == t].copy()
        ml = g[g.Forecast.isin(["Ridge", "RF", "SVR", "KNN", "XGB", "MLP", "LSTM", "GRU"])]
        best = ml.sort_values("RMSE").Forecast.iloc[0]
        sel = g[g.Forecast.isin(keep + [best]) | g.Forecast.str.startswith("SARIMA +")]
        for r in sel.itertuples():
            p = dm.loc[(t, r.Forecast), "p_holm"] if (t, r.Forecast) in dm.index else None
            label = r.Forecast + (" (best single ML)" if r.Forecast == best else "")
            rows.append([t, label, f"{r.RMSE:.3f}", f"{r.MAE:.3f}", f"{r.Bias:+.3f}", f"{r.MSESS_clim:.3f}",
                         "–" if p is None else f"{p:.3f}"])
    B.table_caption("Table S6 Rolling-origin test 2018-2022 (24 stations): SARIMA, ML models and equal-weight combinations "
                    "of SARIMA with ML forecasts; Holm-adjusted Diebold-Mariano p-value against SARIMA")
    B.table(["Target", "Forecast", "RMSE", "MAE", "Bias", "MSESS", "p (vs SARIMA)"], rows, font=13,
            note="Units: rainfall mm, temperature °C, humidity %. Combinations are simple averages; no weights are estimated, "
                 "so no information from the test period is used.")


def main():
    doc = docx.Document()
    cp = doc.core_properties
    cp.author = cp.last_modified_by = "Md. Ashikur Rahman Khan"
    cp.title = "Supplementary Material"
    cp.comments = ""
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Mm(210), Mm(297)
    sec.orientation = WD_ORIENT.PORTRAIT
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Mm(22))
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(10)
    B = Builder(doc)
    B.heading("Supplementary Material")
    B.para(TITLE, indent=False)
    B.para("This supplement reports the additional analyses carried out during the second revision. All analyses use the "
           "same data, features, leakage-controlled rolling-origin design and hyperparameters as the main text.", indent=False)
    table_s1(B)
    B.figure(FIG / "figS1_xgb_ntrees.png", width_in=6.3,
             caption="Figure S1 XGBoost validation MSE (mean of the five rolling-origin validation blocks) as a function of "
                     "the number of trees for both learning rates. Dashed line: upper limit of the original search space "
                     "(500); dotted line: validation-optimal number of trees for the selected learning rate")
    table_s2(B)
    table_s3(B)
    B.figure(FIG / "figS2_mlp_robustness.png", width_in=6.3,
             caption="Figure S2 National MLP: test R² over 10 seeds for every test year 2010-2022 (trained on all earlier "
                     "years) with unscaled and standardised inputs")
    table_s4(B)
    table_s5(B)
    B.figure(FIG / "figS3_shap_stability.png", width_in=6.3,
             caption="Figure S3 Variability of SHAP importance across 25 fits (5 test years × 5 seeds) for RF and XGBoost: "
                     "eight most important individual predictors (top) and predictor groups (bottom)")
    table_s6(B)
    B.flush_append(doc.element.body)
    doc.save(DST)
    print("saved", DST)


if __name__ == "__main__":
    main()
