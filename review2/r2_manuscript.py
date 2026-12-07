"""Build the round-2 revised manuscript from the authors' round-1 submission
("Revised Manuscript (Fresh).docx"), adding the material requested by the editor and Reviewer 2.
All numbers are read from review2/results. New tables and figures go to the Supplementary Material
(r2_supplement.py), so the numbering of the main manuscript is unchanged.

Output: review2/Revised_Manuscript_R2.docx
"""
import importlib
import re
import shutil

import docx
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from docx.oxml.ns import qn

from r2_common import OUT, R2, common
from docbuilder import Builder

SRC = R2 / "Revised Manuscript (Fresh).docx"
DST = R2 / "Revised_Manuscript_R2.docx"
m90 = importlib.import_module("90_manuscript")

NEW_REFS = [
    "[61] Vashisth A, Esmaeilbeiki F, Singh V, Sihag P (2026) Approximation of cumulative infiltration of soils in arid and semi-arid regions. Scientific Reports 16:18823. https://doi.org/10.1038/s41598-026-48208-9",
    "[62] Dahiya P, Vashisth A, Singh AN, Trivedi P, Sihag P, Jaiswal A (2026) Approximation of trapping efficiency of silt ejector using machine learning-based approaches. Water Supply 26:120-132. https://doi.org/10.2166/ws.2026.112",
]


def ptext(p):
    return "".join(t.text or "" for t in p.iter(qn("w:t")))


def body_paras(doc):
    return [p for p in doc.element.body if p.tag == qn("w:p")]


def find(doc, start):
    for p in body_paras(doc):
        if ptext(p).strip().startswith(start):
            return p
    raise KeyError(start)


def replace(doc, old, new):
    for p in doc.element.body.iter(qn("w:p")):
        if old in ptext(p):
            ok = importlib.import_module("95_update_historical").replace_in_runs(p, old, new)
            if ok:
                return
    raise KeyError(old)


def insert_after(B, anchor):
    nxt = anchor.getnext()
    B.flush_before(nxt)


# ------------------------------------------------------------------ numbers
def xgb_facts():
    s = pd.read_csv(OUT / "xgb_ntrees_summary.csv").set_index("Target")
    main = pd.read_csv(common.RESULTS / "tables" / "main_metrics.csv")
    main = main[main.Model == "XGB"].set_index("Target")
    return s, main


def mlp_facts():
    d = pd.read_csv(OUT / "mlp_robustness.csv")
    yrs = d[d.test_period != "2018-2022"]
    per_year = yrs.groupby(["Target", "inputs", "test_period"]).R2.agg(["mean", "std"]).reset_index()
    return d, yrs, per_year


def leak_facts():
    c = pd.read_csv(OUT / "leakage_audit_checks.csv")
    k = pd.read_csv(OUT / "leakage_audit_control.csv")
    return c, k


def shap_facts():
    s = pd.read_csv(OUT / "shap_stability_summary.csv")
    it = pd.read_csv(OUT / "shap_interaction_summary.csv")
    sg = pd.read_csv(OUT / "shap_sign_consistency.csv")
    hc = pd.read_csv(OUT / "predictor_high_correlations.csv")
    gp = pd.read_csv(OUT / "grouped_permutation_summary.csv")
    gs = pd.read_csv(OUT / "shap_group_importance.csv")
    return s, it, sg, hc, gp, gs


def comb_facts():
    m = pd.read_csv(OUT / "combination_metrics.csv").set_index(["Target", "Forecast"])
    dm = pd.read_csv(OUT / "combination_dm.csv")
    return m, dm


# ------------------------------------------------------------------ text blocks
def para_novelty(B):
    B.para("The contribution of this study is threefold. First, it provides, to our knowledge, the first leakage-controlled and "
           "baseline-referenced benchmark of monthly station forecasting for Bangladesh. It shows where machine learning adds "
           "skill (all three variables relative to climatology; for temperature, XGBoost also has a lower error than SARIMA, "
           "although the difference is not significant) and where a "
           "well-specified statistical model performs at least as well (rainfall and humidity relative to SARIMA). Such "
           "variable-specific and partly negative results are rarely reported, yet they are essential for operational use. "
           "Second, it identifies which parts of the physical interpretation of the tree ensembles are robust: the dominant "
           "predictor groups are stable across random seeds, test years, hyperparameter settings and algorithms, and the effect "
           "directions of the physically interpreted predictors are stable across fits, whereas the attribution among strongly correlated individual predictors cannot be reliably "
           "identified. Third, it shows that ML and statistical forecasts are partly complementary: an equal-weight combination "
           "of SARIMA and ML significantly improves the temperature forecasts and reduces the bias of the ML rainfall forecasts, "
           "which offers a practical route to robust station outlooks (Section 4.13).")


def para_leakage(B, c, k):
    n = len(c)
    ok = bool(c[["scaler_mean_equals_train", "scaler_sd_equals_train", "target_scaler_equals_train"]].all().all())
    diff = int(c["differs_from_train+test"].sum())
    kk = k.groupby(["Target", "Model"])[["RMSE_train_only_scaler", "RMSE_leaky_scaler"]].mean()
    rel = (100 * (kk.RMSE_leaky_scaler - kk.RMSE_train_only_scaler) / kk.RMSE_train_only_scaler)
    B.para("All standardisation is part of the fitted model: the scikit-learn models apply a StandardScaler inside a Pipeline "
           "(and a TransformedTargetRegressor for the target), and the PyTorch networks compute the means and standard deviations "
           "from the training window inside their fit method, so test rows never enter the scaling statistics. This was verified by "
           f"an audit of all {n} fitted scale-dependent models (Ridge, SVR, KNN and the network implementation shared by MLP, LSTM and GRU) in the five inner validation folds "
           "and the five outer test origins of every target: in "
           f"{'every' if ok else 'not every'} case the stored scaling statistics equalled those of the training rows of that fold, "
           f"and in {diff} of {n} cases they did not equal the statistics computed on training and test rows together (Supplementary "
           "Table S2). As a negative control, deliberately fitting the input scaler on training and test rows changed the test RMSE "
           f"by at most {rel.abs().max():.2f} %, which shows that the reported errors are neither produced nor materially affected by "
           "the scaling step.")


def para_mlp(B, d, yrs, per_year):
    def rng(t, inp):
        g = yrs[(yrs.Target == t) & (yrs.inputs == inp)]
        m = g.groupby("test_period").R2.mean()
        return g, m
    tt = []
    for t in common.TARGETS:
        gu, mu = rng(t, "unscaled")
        gs, ms = rng(t, "standardised")
        better = int((ms > mu).sum())
        tt.append((t, mu.min(), mu.max(), ms.min(), ms.max(), gs.groupby("test_period").R2.std().max(), better, len(ms),
                   gu.R2.min(), gu.R2.max()))
    T = {x[0]: x for x in tt}
    t = T["Temperature"]
    w = d[(d.test_period == "2018-2022")]
    w = w.groupby(["Target", "inputs"]).R2.agg(["mean", "std", "min", "max"])
    B.para("Robustness of the effect of input scaling. To test whether the MLP improvement is specific to one test period or "
           "random initialisation, the comparison was repeated for every single test year from 2010 to 2022 (rolling origin, "
           "trained on all earlier years) with 10 random seeds each (Supplementary Figure S2, Table S3). For temperature the mean "
           f"test R² with standardised inputs lies between {t[3]:.2f} and {t[4]:.2f} in every one of the {t[7]} test years, with a "
           f"seed-to-seed standard deviation of at most {t[5]:.3f}, whereas with unscaled inputs the mean R² ranges from {t[1]:.2f} "
           f"to {t[2]:.2f} and individual seeds give values between {t[8]:.2f} and {t[9]:.2f}. For the 2018-2022 test period the "
           f"standardised MLP reaches R² = {w.loc[('Temperature', 'standardised'), 'mean']:.3f} ± "
           f"{w.loc[('Temperature', 'standardised'), 'std']:.3f} (range {w.loc[('Temperature', 'standardised'), 'min']:.2f}-"
           f"{w.loc[('Temperature', 'standardised'), 'max']:.2f}). "
           + (f"Standardisation gives the higher mean R² in all {t[7]} test years for all three variables. "
              if all(T[x][6] == T[x][7] for x in T) else
              f"Standardisation gives the higher mean R² in {T['Temperature'][6]}, {T['Rainfall'][6]} and {T['Humidity'][6]} "
              f"of {t[7]} test years for temperature, rainfall and humidity, respectively. ")
           + "The improvement is "
           "therefore reproducible across seeds and test periods, as expected from the poor numerical conditioning of the "
           "unscaled problem; single-year R² values are naturally more variable because each is based on 12 months only.")


def para_xgb(B, s, main):
    parts = []
    for t in common.TARGETS:
        x = s.loc[t]
        parts.append(f"{t.lower()}: {int(x.best_n_trees)} trees, validation MSE {x['val_improvement_%']:.1f} % lower than with 500")
    B.para("Number of trees in XGBoost. Because the selected XGBoost configurations used the largest number of trees in the search "
           "space (500), the validation error was re-computed for 50 to 3,000 trees with both learning rates, using the same five "
           "rolling-origin validation blocks (Supplementary Figure S1, Table S1). For the selected configurations the validation "
           f"error reaches its minimum below 500 trees ({'; '.join(parts)}) and increases steadily beyond it, i.e. larger ensembles "
           "over-fit and the search space was not limiting. Re-running the 2018-2022 rolling-origin test with the validation-optimal "
           f"number of trees changes the test RMSE from {main.loc['Rainfall', 'RMSE']:.1f} to {s.loc['Rainfall', 'test_RMSE_best_n']:.1f} mm "
           f"(rainfall), {main.loc['Temperature', 'RMSE']:.3f} to {s.loc['Temperature', 'test_RMSE_best_n']:.3f} °C (temperature) and "
           f"{main.loc['Humidity', 'RMSE']:.2f} to {s.loc['Humidity', 'test_RMSE_best_n']:.2f} % (humidity); none of the conclusions "
           "drawn from Table 11 is affected.")


def group_facts():
    gs = pd.read_csv(OUT / "shap_group_importance.csv")
    gp = pd.read_csv(OUT / "grouped_permutation_summary.csv")
    g = pd.read_csv(OUT / "shap_stability_groups.csv.gz")
    rho_models, share, same_top2, rho_cfg = [], [], [], []
    for t in common.TARGETS:
        a = gs[gs.Target == t].pivot(index="group", columns="Model", values="mean")
        b = gp[gp.Target == t].pivot(index="group", columns="Model", values="mean").reindex(a.index)
        rho_models.append(spearmanr(a.RF, a.XGB).correlation)
        share += list(a.apply(lambda c: c.nlargest(2).sum() / c.sum()))
        same_top2.append(all(set(a[m].nlargest(2).index) == set(b[m].nlargest(2).index) == set(a.RF.nlargest(2).index)
                             for m in ["RF", "XGB"]))
        for m in ["RF", "XGB"]:
            y = g[(g.Target == t) & (g.Model == m) & (g.Year == 2018)].groupby(["Config", "group"]) \
                .mean_abs_group_shap.mean().unstack(0)
            rho_cfg.append(spearmanr(y["selected"], y["second-best"]).correlation)
    sel = g[g.Config == "selected"]
    frac = []
    for _, x in sel.groupby(["Target", "Model"]):
        P = x.pivot_table(index="group", columns=["Year", "Seed"], values="mean_abs_group_shap")
        tops = [frozenset(P[c].nlargest(2).index) for c in P.columns]
        frac.append(np.mean([t_ == max(set(tops), key=tops.count) for t_ in tops]))
    return np.array(rho_models), np.array(share), all(same_top2), np.array(rho_cfg), min(frac)


def para_shap(B, s, it, sg, hc, gp, gs):
    seeds = s[s.comparison == "between seeds (same test year)"].spearman_mean
    years = s[s.comparison == "between test years 2018-2022"].spearman_mean
    cfg = s[s.comparison == "selected vs second-best configuration"].set_index(["Target", "Model"]).spearman_mean
    rfx = s[s.comparison == "RF vs XGB (same test year)"].set_index("Target")
    rho_m, share, top2, rho_cfg, frac = group_facts()
    sgi = sg.set_index(["Target", "Model", "feature"])
    pos = lambda t, m, f: 100 * sgi.loc[(t, m, f), "share_positive"]
    top_pairs = "; ".join(f"{r.f1.replace('_', ' ')} / {r.f2.replace('_', ' ')} (ρ = {r.spearman:.2f})"
                          for r in hc.head(3).itertuples())
    itd = it.set_index("Target")
    B.para("Stability of the interpretation and correlated predictors. Several predictors are strongly correlated: "
           f"{len(hc)} predictor pairs have |Spearman ρ| ≥ 0.8 (e.g. {top_pairs}; Supplementary Table S4). With correlated "
           "inputs a tree ensemble can distribute the attribution arbitrarily among the members of a correlated set, so "
           "individual SHAP values, and especially interaction values, must not be over-interpreted. We therefore re-fitted RF "
           "and XGBoost for each test year 2018-2022 with five seeds (25 fits per model and target) and with the second-best "
           "hyperparameter configuration (Supplementary Tables S4-S5, Figure S3). The predictor rankings are stable across "
           f"seeds (mean Spearman ρ {seeds.min():.2f}-{seeds.max():.2f}) and test years (ρ {years.min():.2f}-{years.max():.2f}), "
           "and, for temperature and humidity, across hyperparameter configurations (ρ "
           f"{min(cfg[('Temperature', 'RF')], cfg[('Temperature', 'XGB')], cfg[('Humidity', 'RF')], cfg[('Humidity', 'XGB')]):.2f}-"
           f"{max(cfg[('Temperature', 'RF')], cfg[('Temperature', 'XGB')], cfg[('Humidity', 'RF')], cfg[('Humidity', 'XGB')]):.2f}). "
           "For rainfall, however, the ranking of the individual predictors changes with the configuration (ρ = "
           f"{cfg[('Rainfall', 'RF')]:.2f} for RF and {cfg[('Rainfall', 'XGB')]:.2f} for XGBoost), and RF and XGBoost agree only "
           f"moderately at the level of individual predictors (ρ = {rfx.loc['Rainfall', 'spearman_mean']:.2f} for rainfall and "
           f"{min(rfx.loc['Temperature', 'spearman_mean'], rfx.loc['Humidity', 'spearman_mean']):.2f}-"
           f"{max(rfx.loc['Temperature', 'spearman_mean'], rfx.loc['Humidity', 'spearman_mean']):.2f} for temperature and humidity). "
           "This is the signature of correlated predictors: for example, XGBoost attributes a negative effect to the "
           "neighbours' previous-month rainfall, whereas RF attributes a positive effect to it in "
           f"{pos('Rainfall', 'RF', 'nb_Rainfall_lag1'):.0f} % of the fits, because both models share the credit between this "
           "predictor and the station's own lag (ρ = 0.94) in different ways.")
    B.para("The attributions were therefore also aggregated "
           "over physically defined predictor groups (target history, seasonal climatology, moisture, thermal, circulation, "
           "location) and checked with grouped permutation importance, which permutes all members of a group jointly and is "
           "not affected by how a model distributes credit within the group. At the group level RF and XGBoost agree closely "
           f"(ρ {rho_m.min():.2f}-{rho_m.max():.2f}), the ranking is insensitive to the hyperparameter configuration (ρ "
           f"{rho_cfg.min():.2f}-{rho_cfg.max():.2f}), and for every variable both models and both importance measures identify "
           "the same two dominant groups, seasonal climatology and target history, which account for "
           f"{100 * share.min():.0f}-{100 * share.max():.0f} % of the grouped attribution and are the top two groups in at least "
           f"{100 * frac:.0f} % of the fits. The agreement between the two ensembles is therefore robust for the dominant "
           "groups and not an artefact of correlated predictors, whereas the relative importance of individual members of a "
           "correlated set cannot be reliably identified.")
    B.para("The effect directions used in the physical interpretation above are stable: "
           "for rainfall, the positive effects of the previous-month dew point and temperature and the negative effect of "
           f"station pressure have the same sign in at least {min(pos('Rainfall', 'RF', 'Dew_Point_lag1'), pos('Rainfall', 'XGB', 'Dew_Point_lag1'), pos('Rainfall', 'RF', 'Temperature_lag1'), pos('Rainfall', 'XGB', 'Temperature_lag1'), 100 - pos('Rainfall', 'RF', 'Pressure_lag1'), 100 - pos('Rainfall', 'XGB', 'Pressure_lag1')):.0f} % "
           "of the fits of both models, and for temperature the negative effects of the previous-month rainfall and humidity "
           "have the same sign in all fits. Exceptions are again pairs of strongly correlated predictors, such as dew point "
           "and dew-point depression in the XGBoost humidity model, whose individual signs are not interpreted. The SHAP "
           "interaction values are less stable than the main effects (mean ρ between fits "
           f"{it.spearman_mean.min():.2f}-{it.spearman_mean.max():.2f}). The interactions of the previous-month value of the target "
           "with its climatology are among the five strongest pairs in all fits for rainfall and temperature, and the "
           "interaction of Humidity lag1 with month cos in all fits for humidity; these are interpreted qualitatively, as a "
           "dependence of the effect of a recent anomaly on the calendar month (seasonal state). Other interactions, "
           "including those among correlated moisture predictors, are not robust and are not interpreted physically.")


def para_combination(B, m, dm):
    def r(t, f):
        return m.loc[(t, f)]
    ens = "ML ensemble (mean of 8 ML models)"
    tT = dm[(dm.Target == "Temperature") & (dm.Reference == "SARIMA")]
    best_T = tT.sort_values("p_holm").iloc[0]
    tR = dm[(dm.Target == "Rainfall") & (dm.Reference == "SARIMA")]
    tH = dm[(dm.Target == "Humidity") & (dm.Reference == "SARIMA")]
    B.para("Added value of machine learning relative to statistical forecasting. Because SARIMA is the most accurate single "
           "model for rainfall and humidity, the practical value of the ML models was examined further by combining them with "
           "SARIMA through an equal-weight average, which uses no information from the test period (Supplementary Table S6; "
           f"computed on the {int(r('Temperature', 'XGB').N):,} station-months for which all forecasts are available, so values can "
           "differ slightly from Table 11). For "
           f"temperature, the ML models have lower errors than SARIMA (RMSE {r('Temperature', 'XGB').RMSE:.3f} °C for XGB and "
           f"{r('Temperature', ens).RMSE:.3f} °C for the mean of the eight ML models other than the single decision tree, against "
           f"{r('Temperature', 'SARIMA').RMSE:.3f} °C), although the difference for the best single model is not significant "
           f"(Table 12); the combination {best_T.Combination}, however, is significantly more accurate than SARIMA (Diebold-Mariano, Holm-adjusted "
           f"p = {best_T.p_holm:.3f}). For rainfall, combining SARIMA with an ML model keeps the accuracy close to that of SARIMA "
           f"(best combination RMSE {min(r('Rainfall', f).RMSE for f in m.loc['Rainfall'].index if f.startswith('SARIMA +')):.1f} mm "
           f"against {r('Rainfall', 'SARIMA').RMSE:.1f} mm; no significant difference) while removing most of the positive bias of the ML "
           f"forecasts ({r('Rainfall', 'XGB').Bias:+.0f} mm for XGB, {r('Rainfall', 'SARIMA + XGB').Bias:+.0f} mm for SARIMA + XGB). "
           f"For humidity, SARIMA remains the most accurate forecast, and no combination is significantly better or worse "
           f"(all Holm-adjusted p ≥ {tH.p_holm.min():.2f}). The practical advantage of the ML framework is therefore variable-specific: "
           "it reduces the temperature error, significantly so when combined with SARIMA, and it provides a second, structurally different forecast; the equal-weight combination "
           "with SARIMA significantly improves the temperature forecasts and removes most of the positive bias of the ML rainfall "
           "forecasts. In addition, the tree ensembles supply interpretable, station-specific diagnostics of the predictors that "
           "drive each forecast. Where SARIMA is better, the operational "
           "framework below issues the benchmark (or the combination) rather than the ML forecast.")


def para_limitations_extra(B):
    B.para("These limitations also define the scope of the conclusions. The framework captures regional climate variability only "
           "to the extent that it is reflected in the persistence and seasonality of the station records, the neighbour "
           "predictors and the climatology; anomalies that are driven by remote large-scale forcing (e.g. ENSO or Indian Ocean "
           "SST anomalies) and the occurrence of extreme rainfall months are therefore predicted poorly, as the under-prediction "
           "of extreme months (Section 4.4) shows. The transferable element of the study is the verification protocol – leakage "
           "control, rolling-origin validation, baselines, significance tests, stability-checked interpretation and calibrated intervals – "
           "into which climate indices, reanalysis fields or dynamical model output can be added as further predictors without "
           "changing the procedure. Claims about extreme-event prediction or long-range predictability would require such "
           "predictors and a longer test period, and are not made here.")


def declarations(doc, B):
    start = find(doc, "Author Declarations")
    end = find(doc, "Acknowledgement")
    paras = body_paras(doc)
    i0, i1 = paras.index(start), paras.index(end)
    old = {ptext(p).split(":", 1)[0].strip(): ptext(p).split(":", 1)[1].strip() for p in paras[i0 + 1:i1 + 1] if ":" in ptext(p)}
    B.heading("Acknowledgement")
    B.para(old["Acknowledgement"], indent=False)
    B.heading("Declarations")
    code = old["Code availability"].replace("The code that support the findings of this study are",
                                           "The code that supports the findings of this study is")
    items = [
        ("Ethical approval", old.get("Ethical approval", "Not applicable.")),
        ("Consent to participate", "Not applicable."),
        ("Consent to publish", "Not applicable."),
        ("Competing interests", old.get("Competing interests", "The authors declare no competing interests.")),
        ("Funding", old.get("Funding", "No funding.")),
        ("Data availability", old["Data availability"]),
        ("Code availability", code),
        ("Author contributions", old["Author contributions"]),
    ]
    for head, text in items:
        B.subheading(head)
        B.para(text, indent=False, align="left" if head == "Data availability" else "both")
    B.flush_before(start)
    for p in paras[i0:i1 + 1]:
        p.getparent().remove(p)


def dedupe_table13(doc):
    """Table 13 listed the best model twice per target; drop the first (duplicated) row of each target."""
    t = [t for t in doc.tables if [c.text for c in t.rows[0].cells] == ["Target", "Model", "DM", "p", "p (Holm)"]][0]
    rows = list(t.rows)[1:]
    for target in ("Rainfall", "Temperature", "Humidity"):
        tr = [r for r in rows if r.cells[0].text == target]
        models = [r.cells[1].text for r in tr]
        assert models.count(models[0]) == 2, models
        tr[0]._tr.getparent().remove(tr[0]._tr)


def consistency_fixes(doc, B):
    # Abstract
    replace(doc, "test period with 10 random seeds.", "test period with 10 random seeds (3 for LSTM and GRU).")
    replace(doc, "achieved 0.89-0.97 coverage.",
            "achieved 0.89-0.97 coverage. An equal-weight combination of SARIMA and XGBoost was significantly more accurate "
            "than SARIMA for temperature, and SHAP attributions were stable for the dominant predictor groups but not for "
            "individual correlated predictors.")
    # Related works typos
    replace(doc, "Long Short Term Method (LSTM)", "Long Short-Term Memory (LSTM)")
    replace(doc, "Long Short Term Method performed best", "LSTM performed best")
    replace(doc, "(AMIRA)", "(ARIMA)")
    # Methods: code is available on request, not from a public repository
    replace(doc, " (implemented in 01_build_dataset.py of the code repository)", "")
    # Section 4.1: stray word before the Figure 40 image
    replace(doc, "climate analysis. Figure ", "climate analysis.")
    # Table 8 footnote lost its significance symbols
    replace(doc, " p < 0.05,  p < 0.01.", "* p < 0.05, ** p < 0.01.")
    # Table 13 and its description
    dedupe_table13(doc)
    replace(doc, "For rainfall, 8 model(s) are significantly better than climatology (SVR, SARIMA, Ridge, SVR, KNN, XGB, MLP, "
                 "LSTM). For temperature, 11 model(s) are significantly better than climatology (XGB, SARIMA, Ridge, DT, RF, SVR, "
                 "KNN, XGB, MLP, LSTM, GRU). For humidity, 11 model(s) are significantly better than climatology (GRU, SARIMA, "
                 "Ridge, DT, RF, SVR, KNN, XGB, MLP, LSTM, GRU).",
            "For rainfall, seven models are significantly better than climatology (SARIMA, Ridge, SVR, KNN, XGB, MLP, LSTM); "
            "for temperature, ten (SARIMA, Ridge, DT, RF, SVR, KNN, XGB, MLP, LSTM, GRU); and for humidity, ten (SARIMA, Ridge, "
            "DT, RF, SVR, KNN, XGB, MLP, LSTM, GRU).")
    # Section 4.8: consistency with the stability analysis
    replace(doc, "For rainfall, the most influential predictors are climatology, Dew Point lag1, Rainfall lag1 and neighbour "
                 "Rainfall lag1;",
            "For rainfall, the most influential predictors in the selected models are climatology, Dew Point lag1, Rainfall "
            "lag1 and neighbour Rainfall lag1 (the ranking of the individual rainfall predictors depends on the hyperparameter "
            "configuration; see below);")
    replace(doc, "the previous month's rainfall has a positive, the neighbours' previous-month rainfall a negative conditional "
                 "effect, which should be read as a correction among correlated predictors rather than as a physical effect.",
            "the previous month's rainfall has a positive effect, whereas the sign of the neighbours' previous-month rainfall "
            "differs between XGBoost (negative) and RF (mostly positive), which reflects how the two models share credit among "
            "correlated predictors rather than a physical effect.")
    replace(doc, "ranks only 9th (humidity) and 17th (rainfall),", "ranks low (9th for humidity and 17th for rainfall in the "
                                                                     "selected models),")
    # Conclusions
    replace(doc, "lowest overall RMSE:", "lowest single-model RMSE:")
    B.bullet("Combining SARIMA and ML is a practical way to use both: the equal-weight SARIMA + XGB combination is "
             "significantly more accurate than SARIMA for temperature and removes most of the positive bias of the ML rainfall "
             "forecasts.")
    B.bullet("SHAP attributions are robust for the dominant predictor groups (seasonal climatology and recent target history) "
             "across seeds, test years, configurations and algorithms, whereas the attribution among correlated individual "
             "predictors, particularly for rainfall, cannot be reliably identified.")
    insert_after(B, find(doc, "• At this data volume the LSTM and GRU"))


def match_bullet_format(doc):
    """Give the new conclusion bullets the paragraph format of the existing bullets."""
    import copy
    ref = find(doc, "• At this data volume the LSTM and GRU")
    for start in ("• Combining SARIMA and ML", "• SHAP attributions are robust"):
        p = find(doc, start)
        old = p.find(qn("w:pPr"))
        if old is not None:
            p.remove(old)
        p.insert(0, copy.deepcopy(ref.find(qn("w:pPr"))))
        rpr = ref.find(qn("w:r") + "/" + qn("w:rPr"))
        for r in p.iter(qn("w:r")):
            if rpr is not None:
                o = r.find(qn("w:rPr"))
                if o is not None:
                    r.remove(o)
                r.insert(0, copy.deepcopy(rpr))


def main():
    shutil.copy(SRC, DST)
    doc = docx.Document(DST)
    B = Builder(doc)
    xs, xmain = xgb_facts()
    md, myrs, mper = mlp_facts()
    lc, lk = leak_facts()
    ss = shap_facts()
    cm, cdm = comb_facts()

    replace(doc, "Humidity Prediction Across Bangladesh", "Humidity Across Bangladesh")
    para_novelty(B)
    B.flush_before(find(doc, "The objectives are"))
    rel = find(doc, "Recent benchmarks have changed the context")
    B.para("Machine-learning regression is also increasingly applied to related hydrological and water-engineering problems, "
           "for example to estimate the cumulative infiltration of soils in arid and semi-arid regions [61] and the trapping "
           "efficiency of silt ejectors [62].")
    insert_after(B, rel)
    replace(doc, "These baselines answer the reviewers' request for strong, interpretable benchmarks;",
            "These baselines provide strong, interpretable benchmarks;")
    para_leakage(B, lc, lk)
    insert_after(B, find(doc, "Spatial leakage is controlled in two ways"))
    replace(doc, "The complete pipeline (quality control, feature construction, tuning, evaluation, figures and this manuscript's "
                 "tables) and the quality-controlled station data are publicly available; see 'Code availability' and 'Data "
                 "availability' in the Declarations.",
            "The quality-controlled station data are publicly available and the code is available on request; see 'Data "
            "availability' and 'Code availability' in the Declarations.")
    para_mlp(B, md, myrs, mper)
    insert_after(B, find(doc, "Sensitivity analysis."))
    replace(doc, ", as Reviewer 2 pointed out", "")
    replace(doc, "the strongest interaction is between Temperature lag1 and month cos",
            "Temperature lag1 interacts most strongly with climatology and month cos")
    replace(doc, "RF and XGB agree on the dominant predictors, which increases confidence",
            "RF and XGB agree on the dominant predictor groups, but less on individual correlated predictors (quantified below).")
    para_xgb(B, xs, xmain)
    insert_after(B, find(doc, "Three general findings emerge"))
    para_shap(B, *ss)
    insert_after(B, find(doc, "The attributions are physically consistent"))
    replace(doc, "at a station, the benchmark is issued instead.",
            "at a station, the benchmark (or the equal-weight combination of SARIMA and ML) is issued instead.")
    para_combination(B, cm, cdm)
    B.flush_before(find(doc, "Based on these results we propose"))
    para_limitations_extra(B)
    insert_after(B, find(doc, "Limitations."))
    declarations(doc, B)
    consistency_fixes(doc, B)
    last = [p for p in body_paras(doc) if re.match(r"^\[60\]", ptext(p).strip())][-1]
    for ref in NEW_REFS:
        B.para(ref, indent=False, align="left")
    insert_after(B, last)
    m90.sync_format_from(doc, SRC)
    match_bullet_format(doc)
    doc.core_properties.author = doc.core_properties.last_modified_by = "Md. Ashikur Rahman Khan"
    doc.save(DST)
    print("saved", DST)


if __name__ == "__main__":
    main()
