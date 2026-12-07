"""Round-2 response to the Editor and Reviewer 2: detailed letter and three-column summary table (A4, docx + pdf).

Outputs: review2/Response_to_Reviewers_R2.docx/.pdf, review2/Response_to_Reviewers_R2_Table.docx/.pdf
"""
import subprocess

import docx
import numpy as np
import pandas as pd
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

import importlib

from r2_common import OUT, R2, common

M = importlib.import_module("r2_manuscript")

TITLE = "Leakage Controlled Machine Learning Forecasting of Rainfall, Temperature and Humidity Across Bangladesh"
SUB = "Discover Environment - Submission ID 2b85c690-1d50-49d6-a1dd-c5947a9bdc79"
AUTHOR = "Md. Ashikur Rahman Khan"
U = {"Rainfall": "mm", "Temperature": "°C", "Humidity": "%"}

R2C = [
    "While the manuscript has improved methodologically, its novelty beyond correcting previous issues remains insufficiently "
    "demonstrated.",
    "Although the authors present a detailed operational deployment framework, its practical applicability remains uncertain "
    "given the modest improvements over statistical baselines.",
    "The authors report that the test R² of the MLP increased from 0.03-0.76 to 0.95-0.97 after input standardisation. The "
    "robustness of this improvement across different random seeds and testing periods should be demonstrated.",
    "The authors should explicitly demonstrate that standardisation parameters were computed using only the training data "
    "within each fold.",
    "The physical validity and statistical reliability of the reported SHAP interaction effects should be further discussed, "
    "particularly given the strong correlations among several predictors (e.g. rainfall lags, dew point, humidity and "
    "climatology).",
    "The authors should provide quantitative evidence on SHAP stability across random seeds, hyperparameter configurations and "
    "testing periods, and assess whether the agreement between RF and XGB is robust or an artefact of correlated predictors.",
    "The selected XGBoost configuration uses 500 estimators, which corresponds to the maximum of the search space. The "
    "authors should demonstrate whether performance converges beyond this value.",
    "The authors may cite the following relevant studies: https://doi.org/10.1038/s41598-026-48208-9 and "
    "https://doi.org/10.2166/ws.2026.112.",
    "The principal contribution of the study and its practical advantage over SARIMA should be clarified.",
    "The applicability of the framework without climate indices, reanalysis data or dynamical model outputs should be "
    "justified.",
]


# ------------------------------------------------------------------ facts
def facts():
    F = {}
    s = pd.read_csv(OUT / "xgb_ntrees_summary.csv").set_index("Target")
    main = pd.read_csv(common.RESULTS / "tables" / "main_metrics.csv")
    F["xgb"], F["xgb_main"] = s, main[main.Model == "XGB"].set_index("Target")
    d = pd.read_csv(OUT / "mlp_robustness.csv")
    d["period"] = d.test_period.astype(str)
    F["mlp"] = d
    F["leak_c"] = pd.read_csv(OUT / "leakage_audit_checks.csv")
    F["leak_k"] = pd.read_csv(OUT / "leakage_audit_control.csv")
    F["shap"] = pd.read_csv(OUT / "shap_stability_summary.csv")
    F["int"] = pd.read_csv(OUT / "shap_interaction_summary.csv")
    F["hc"] = pd.read_csv(OUT / "predictor_high_correlations.csv")
    F["comb"] = pd.read_csv(OUT / "combination_metrics.csv").set_index(["Target", "Forecast"])
    F["dm"] = pd.read_csv(OUT / "combination_dm.csv")
    return F


def rng(x, d=2):
    return f"{x.min():.{d}f}-{x.max():.{d}f}"


def responses(F):
    s, xm = F["xgb"], F["xgb_main"]
    d = F["mlp"]
    yrs = d[d.period != "2018-2022"]
    ym = yrs.groupby(["Target", "inputs", "period"]).R2.mean().unstack(1)
    ysd = yrs.groupby(["Target", "inputs", "period"]).R2.std().unstack(1)
    T = ym.loc["Temperature"]
    nbetter = {t: int((ym.loc[t].standardised > ym.loc[t].unscaled).sum()) for t in common.TARGETS}
    nyrs = len(T)
    w = d[(d.period == "2018-2022") & (d.Target == "Temperature")].groupby("inputs").R2
    wst, wun = w.get_group("standardised"), w.get_group("unscaled")
    c, k = F["leak_c"], F["leak_k"]
    allok = bool(c[["scaler_mean_equals_train", "scaler_sd_equals_train", "target_scaler_equals_train"]].all().all())
    kk = k.groupby(["Target", "Model"])[["RMSE_train_only_scaler", "RMSE_leaky_scaler"]].mean()
    leakmax = (100 * (kk.RMSE_leaky_scaler - kk.RMSE_train_only_scaler).abs() / kk.RMSE_train_only_scaler).max()
    sh = F["shap"]
    seeds = sh[sh.comparison == "between seeds (same test year)"].spearman_mean
    years = sh[sh.comparison == "between test years 2018-2022"].spearman_mean
    cfg = sh[sh.comparison == "selected vs second-best configuration"].spearman_mean
    rfx = sh[sh.comparison == "RF vs XGB (same test year)"]
    it = F["int"]
    nhi = len(F["hc"])
    m, dm = F["comb"], F["dm"]
    dmS = dm[dm.Reference == "SARIMA"]
    bestT = dmS[dmS.Target == "Temperature"].sort_values("p_holm").iloc[0]
    rainc = min((f for f in m.loc["Rainfall"].index if f.startswith("SARIMA +")), key=lambda f: m.loc[("Rainfall", f)].RMSE)
    R = {}
    R[1] = (
        "We agree that the contribution beyond correcting the first submission needed to be stated explicitly. We have added a "
        "paragraph to the Introduction that names three contributions that go beyond the corrections. (i) The study provides, "
        "to our knowledge, the first leakage-controlled, baseline-referenced and significance-tested benchmark of monthly station "
        "forecasting of rainfall, temperature and humidity for Bangladesh. It shows where ML adds skill (all three variables "
        "relative to climatology; for temperature, XGBoost also has a lower error than SARIMA, although the difference is not "
        "significant) and where a well-specified statistical model is as good or better (rainfall and "
        "humidity relative to SARIMA). Such variable-specific and partly negative results are rarely reported for the region, "
        "yet they are essential for operational use. (ii) The new analyses show which parts of the physical interpretation are robust: the "
        "dominant predictor groups are stable across seeds, test years, hyperparameter settings and algorithms, and the effect "
        "directions of the physically interpreted predictors are stable across fits, whereas the attribution among strongly correlated individual predictors cannot be reliably identified. (iii) The ML and statistical forecasts are partly complementary: their equal-weight combination is "
        "significantly better than SARIMA for temperature and removes most of the bias of the ML rainfall forecasts.",
        "Section 1 (new paragraph before the objectives); Sections 4.8 and 4.13 (new paragraphs); Abstract and Section 5 "
        "(one sentence and two conclusion bullets summarising these results).")
    R[2] = (
        "This is a fair point. We have made the operational framework conditional on demonstrated skill and quantified the "
        "practical value of the ML models relative to SARIMA (Supplementary Table S6). The framework already issues the "
        "benchmark forecast at stations where the ML model has not outperformed it over the trailing 24 months (Section 4.13, 'Forecast production' step), and it now also allows the SARIMA-ML combination. The new "
        "analysis shows that for temperature the ML models have lower errors than SARIMA (RMSE "
        f"{m.loc[('Temperature', 'XGB')].RMSE:.3f} °C for XGBoost against {m.loc[('Temperature', 'SARIMA')].RMSE:.3f} °C), although "
        "this difference is not significant for XGBoost alone (Table 12), whereas "
        f"the combination {bestT.Combination} is significantly better than SARIMA (Holm-adjusted p = {bestT.p_holm:.3f}). "
        f"For rainfall, the combination {rainc} reaches nearly the SARIMA error ({m.loc[('Rainfall', rainc)].RMSE:.1f} vs "
        f"{m.loc[('Rainfall', 'SARIMA')].RMSE:.1f} mm) and removes most of the positive bias of the ML forecasts. For humidity, "
        "SARIMA remains the most accurate forecast. In practice, the framework therefore issues the ML (or combined) forecast "
        "for temperature, and the SARIMA or combined forecast for rainfall and humidity. The tree ensembles also provide "
        "station-specific SHAP diagnostics of the predictors that drive each forecast. We "
        "state explicitly that the gains over statistical baselines are modest and variable-specific.",
        "Section 4.13 (new paragraph 'Added value of machine learning relative to statistical forecasting'); "
        "Supplementary Table S6.")
    R[3] = (
        "We repeated the comparison of unscaled and standardised inputs for every single test year from 2010 to 2022 "
        f"(rolling origin, trained on all earlier years), with 10 random seeds each ({nyrs} test periods × 10 seeds × 2 input "
        "variants per target), in addition to the 2018-2022 period. For temperature, the mean test R² with standardised inputs "
        f"lies between {T.standardised.min():.2f} and {T.standardised.max():.2f} in all {nyrs} test years, with a "
        f"seed-to-seed standard deviation of at most {ysd.loc['Temperature'].standardised.max():.3f}. With unscaled inputs the "
        f"mean R² ranges from {T.unscaled.min():.2f} to {T.unscaled.max():.2f}, and individual seeds give values between "
        f"{yrs[(yrs.Target == 'Temperature') & (yrs.inputs == 'unscaled')].R2.min():.2f} and "
        f"{yrs[(yrs.Target == 'Temperature') & (yrs.inputs == 'unscaled')].R2.max():.2f}. "
        + (f"Standardisation gives the higher mean R² in all {nyrs} test years for all three variables."
           if all(v == nyrs for v in nbetter.values()) else
           f"Standardisation gives the higher mean R² in {nbetter['Temperature']}, {nbetter['Rainfall']} and "
           f"{nbetter['Humidity']} of {nyrs} years for temperature, rainfall and humidity, respectively.")
        + f" For 2018-2022 the standardised MLP reaches R² = {wst.mean():.3f} ± {wst.std():.3f} "
        f"(range {wst.min():.2f}-{wst.max():.2f}) against {wun.mean():.2f} ± {wun.std():.2f} (range {wun.min():.2f}-"
        f"{wun.max():.2f}) without scaling. The improvement is therefore reproducible across seeds and test periods.",
        "Section 4.2 (new paragraph after the sensitivity analysis); Supplementary Table S3 and Figure S2.")
    R[4] = (
        "Standardisation is part of every fitted model: a StandardScaler inside a scikit-learn Pipeline (and a "
        "TransformedTargetRegressor for the target), or, for the PyTorch networks, scaling statistics computed in the fit "
        "method from the training window. To demonstrate this, we audited the fitted scale-dependent models (Ridge, SVR, KNN and "
        f"the network implementation shared by MLP, LSTM and GRU) in all five inner validation folds and five outer test origins of every target ({len(c)} fits). In "
        f"{'all' if allok else 'not all'} fits, the stored input and target scaling statistics equal the mean and standard "
        "deviation of the training rows of that fold. They differ from the statistics of the training and test rows combined in "
        f"{int(c['differs_from_train+test'].sum())} of {len(c)} fits. As a negative control, we deliberately fitted the scaler "
        f"on training and test rows: this changed the test RMSE by at most {leakmax:.2f} %. The reported errors are therefore "
        "neither produced nor materially affected by the scaling step. The audit script is part of the code base.",
        "Section 3.6 (new paragraph); Supplementary Table S2.")
    rho_m, share, top2, rho_cfg, frac = M.group_facts()
    cfgi = sh[sh.comparison == "selected vs second-best configuration"].set_index(["Target", "Model"]).spearman_mean
    rfxi = rfx.set_index("Target").spearman_mean
    R[5] = (
        "We agree that correlated predictors limit the interpretation of individual SHAP values and especially of interaction "
        f"values. We first quantified the correlation structure ({nhi} predictor pairs with |Spearman ρ| ≥ 0.8; variance "
        "inflation factors in Supplementary Table S4). With correlated inputs, a tree ensemble can distribute credit "
        "arbitrarily within a correlated set. We therefore (i) aggregated the SHAP values over physically defined predictor "
        "groups (target history, seasonal climatology, moisture, thermal, circulation, location), (ii) confirmed the group "
        "ranking with grouped permutation importance, which permutes all members of a group jointly, and (iii) checked "
        "whether the sign of each effect is the same in all 25 fits. The physical effects discussed in the manuscript are "
        "stable in sign (e.g. for rainfall the positive effect of the previous-month dew point and temperature and the "
        "negative effect of pressure; for temperature the negative effect of a wet, humid previous month). The exceptions "
        "are pairs of strongly correlated predictors, such as the station's own and the neighbours' rainfall lag, or dew "
        "point and dew-point depression, whose individual signs differ between models; we now say explicitly that these are "
        "not interpreted physically. The SHAP interaction values are less stable than the main effects (mean rank correlation "
        f"between fits {rng(it.spearman_mean)}). Only the interactions of the previous-month value with climatology or the "
        "calendar month are among the strongest pairs in all fits; we interpret these qualitatively, as a seasonal dependence "
        "of the effect of a recent anomaly, and state that the other interactions are not robust.",
        "Section 4.8 (new paragraph 'Stability of the interpretation and correlated predictors'; several sentences of the first two "
        "paragraphs adjusted for consistency); Supplementary Tables S4-S5.")
    R[6] = (
        "We re-fitted RF and XGBoost for every test year 2018-2022 with five seeds (25 fits per model and target) and with the "
        "second-best hyperparameter configuration. The importance rankings are stable across seeds (mean Spearman ρ "
        f"{rng(seeds)}) and test years (ρ {rng(years)}), and, for temperature and humidity, across configurations "
        f"(ρ {min(cfgi[('Temperature', 'RF')], cfgi[('Temperature', 'XGB')], cfgi[('Humidity', 'RF')], cfgi[('Humidity', 'XGB')]):.2f}-"
        f"{max(cfgi[('Temperature', 'RF')], cfgi[('Temperature', 'XGB')], cfgi[('Humidity', 'RF')], cfgi[('Humidity', 'XGB')]):.2f}). "
        "The analysis also confirmed the Reviewer's concern in part: for rainfall the ranking of individual predictors "
        f"changes with the configuration (ρ {cfgi[('Rainfall', 'RF')]:.2f} for RF, {cfgi[('Rainfall', 'XGB')]:.2f} for "
        "XGBoost), and RF and XGBoost agree only moderately at the level of individual predictors (ρ "
        f"{rfxi['Rainfall']:.2f} for rainfall, {min(rfxi['Temperature'], rfxi['Humidity']):.2f}-"
        f"{max(rfxi['Temperature'], rfxi['Humidity']):.2f} for temperature and humidity). This is caused by correlated "
        "predictors, among which the two models distribute credit differently. At the level of predictor groups the "
        f"agreement is robust: RF and XGBoost agree with ρ {rho_m.min():.2f}-{rho_m.max():.2f}, the group ranking is "
        f"insensitive to the configuration (ρ {rho_cfg.min():.2f}-{rho_cfg.max():.2f}), and for every variable both models "
        "and both importance measures (grouped SHAP and grouped permutation) identify the same dominant groups, seasonal "
        f"climatology and target history ({100 * share.min():.0f}-{100 * share.max():.0f} % of the grouped attribution; top "
        f"two in at least {100 * frac:.0f} % of the fits). We therefore conclude that the agreement is robust for the "
        "dominant predictor groups and not an artefact of correlation, whereas the relative importance of individual members "
        "of a correlated set is not identifiable. The manuscript now states this explicitly.",
        "Section 4.8 (new paragraph); Supplementary Table S5 and Figure S3.")
    parts = "; ".join(f"{t.lower()} {int(s.loc[t, 'best_n_trees'])} trees" for t in common.TARGETS)
    R[7] = (
        "We extended the number of trees from 50 to 3,000 for both learning rates, using the same five rolling-origin "
        "validation blocks. For the selected configurations the validation error reaches its minimum below 500 trees "
        f"({parts}) and increases steadily beyond it, so larger ensembles over-fit and the search range was not limiting "
        "(Supplementary Figure S1). Re-testing 2018-2022 with the validation-optimal number of trees changes the test RMSE "
        f"from {xm.loc['Rainfall', 'RMSE']:.1f} to {s.loc['Rainfall', 'test_RMSE_best_n']:.1f} mm (rainfall), from "
        f"{xm.loc['Temperature', 'RMSE']:.3f} to {s.loc['Temperature', 'test_RMSE_best_n']:.3f} °C (temperature) and from "
        f"{xm.loc['Humidity', 'RMSE']:.2f} to {s.loc['Humidity', 'test_RMSE_best_n']:.2f} % (humidity). None of the conclusions "
        "is affected.",
        "Section 4.3 (new paragraph 'Number of trees in XGBoost'); Supplementary Table S1 and Figure S1.")
    R[8] = (
        "Both studies are now cited [61, 62] in the Related Works section, in a sentence on applications of machine-learning "
        "regression to hydrological and water-engineering problems.",
        "Section 2; References [61] and [62].")
    R[9] = (
        "The principal contribution is stated in the Introduction (see response to Comment 1). The practical advantage over "
        "SARIMA is now quantified (see response to Comment 2): ML has a lower, though not significantly lower, error for temperature, the ML-SARIMA combination is "
        "significantly better than SARIMA for temperature and reduces the bias of the rainfall forecasts, and the ML framework "
        "provides pooled training across stations and physically interpretable diagnostics. "
        "For rainfall and humidity, SARIMA is at least as accurate, and we say so explicitly; the operational framework then "
        "uses SARIMA or the combination.",
        "Abstract; Sections 1, 4.13 and 5; Supplementary Table S6.")
    R[10] = (
        "We agree that the framework does not include climate indices, reanalysis or dynamical model output, and have made its "
        "scope explicit. The framework is applicable where only routine station observations are available in real time, "
        "which is the situation of most BMD stations and of the agricultural advisory services. Its skill comes from the "
        "persistence and seasonality of the station records and from neighbour predictors, and it is evaluated against "
        "climatology and SARIMA under the same constraint. Anomalies driven by remote large-scale forcing and extreme rainfall "
        "months are therefore predicted poorly, as the extreme-event analysis shows, and we make no claims about long-range "
        "predictability. The transferable element of the study is the verification protocol (leakage control, rolling-origin "
        "validation, baselines, significance tests, stability-checked interpretation and calibrated intervals). Climate indices, "
        "reanalysis fields or dynamical forecasts can be added to it as further predictors without changing the procedure.",
        "Section 5, 'Limitations' (new paragraph).")
    return R


SUMMARY = {
    1: ("Novelty beyond corrections unclear", "Three contributions now stated: first leakage-controlled, baseline-referenced "
        "benchmark for Bangladesh; robust vs non-identifiable parts of the interpretation; partial ML-statistical complementarity.", "Sec. 1"),
    2: ("Operational applicability given modest gains", "Value of ML vs SARIMA quantified (Table S6); framework issues ML or "
        "combined forecast for temperature and SARIMA or combination for rainfall/humidity.", "Sec. 4.13, Table S6"),
    3: ("Robustness of MLP improvement", "Repeated for every test year 2010-2022 with 10 seeds; improvement reproducible.",
        "Sec. 4.2, Table S3, Fig. S2"),
    4: ("Standardisation on training data only", "Audit of all fitted scalers in every fold plus a leaky-scaler negative "
        "control.", "Sec. 3.6, Table S2"),
    5: ("SHAP interactions with correlated predictors", "Correlation/VIF reported; grouped SHAP and grouped permutation "
        "importance; interactions interpreted only qualitatively.", "Sec. 4.8, Tables S4-S5"),
    6: ("Quantitative SHAP stability; RF-XGB agreement", "Stable across seeds and test years; individual rainfall "
        "predictors sensitive to configuration and algorithm (correlated predictors); dominant groups robust.", "Sec. 4.8, Table S5, Fig. S3"),
    7: ("XGBoost 500 trees at search limit", "Trees extended to 3,000; validation optimum below 500; conclusions unchanged.",
        "Sec. 4.3, Table S1, Fig. S1"),
    8: ("Cite two studies", "Both cited [61, 62].", "Sec. 2, Refs [61]-[62]"),
    9: ("Principal contribution and advantage over SARIMA", "Stated explicitly and quantified, including where SARIMA is "
        "better.", "Abstract; Sec. 1, 4.13, 5"),
    10: ("No climate indices/reanalysis/dynamical inputs", "Scope and applicability justified; limitations expanded.",
         "Sec. 5 (Limitations)"),
}


def short(R, i):
    """first sentences of the detailed response for the table"""
    return SUMMARY[i][1]


def setup(doc, size, margin):
    cp = doc.core_properties
    cp.author = cp.last_modified_by = AUTHOR
    cp.title = "Response to the Editor and Reviewers"
    cp.comments = ""
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Cm(margin))
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(size)


def pdf(path):
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(path.parent), str(path)],
                   check=False, capture_output=True)


def letter(R):
    doc = docx.Document()
    setup(doc, 11, 2.5)

    def P(text="", bold=False, italic=False, size=None, color=None, align=None):
        p = doc.add_paragraph()
        r = p.add_run(text)
        r.bold, r.italic = bold, italic
        if size:
            r.font.size = Pt(size)
        if color:
            r.font.color.rgb = RGBColor(*color)
        if align is not None:
            p.alignment = align
        return p

    def item(no, comment, response, changes):
        P(f"Comment {no}", bold=True)
        P(comment, italic=True, color=(0x40, 0x40, 0x40))
        p = doc.add_paragraph()
        p.add_run("Response: ").bold = True
        p.add_run(response)
        if changes:
            p = doc.add_paragraph()
            p.add_run("Changes in the manuscript: ").bold = True
            p.add_run(changes)

    P("Response to the Editor and Reviewers (second revision)", bold=True, size=15, align=WD_ALIGN_PARAGRAPH.CENTER)
    P(SUB, align=WD_ALIGN_PARAGRAPH.CENTER)
    P(f"Title: {TITLE}", italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    P("Dear Editor, dear Reviewers,")
    P("We thank the Editor and Reviewer 2 for the further evaluation of our manuscript. We have addressed all points. The "
      "requested robustness analyses were carried out with the same data, features, leakage-controlled rolling-origin design "
      "and hyperparameters as in the manuscript. Their results are summarised in new paragraphs of the manuscript and "
      "reported in full in a new Supplementary Material (Tables S1-S6, Figures S1-S3), so the numbering of the tables and "
      "figures of the main text is unchanged. Changes are highlighted in the marked version of the manuscript. Reviewer "
      "comments are given in grey italics.")
    P("Editor", bold=True, size=12)
    item("E1", "Please ensure that the Data availability statement in the manuscript is the same as the one provided in the "
         "submission system.",
         "The Data availability statement in the manuscript is unchanged from the previous version, and the identical text "
         "has been entered in the submission system.", "Declarations - Data availability.")
    item("E2", "Consent to publish: please state 'Not applicable'.", "Done.", "Declarations - Consent to publish.")
    item("E3", "Consent to participate: please state 'Not applicable'.", "Done.", "Declarations - Consent to participate.")
    item("E4", "Please include a separate section titled 'Declarations' with the individual subheadings 'Ethical approval', "
         "'Consent to participate' and 'Consent to publish'.",
         "The former 'Author Declarations' block has been replaced by a section titled 'Declarations' with the subheadings "
         "Ethical approval, Consent to participate, Consent to publish, Competing interests, Funding, Data availability, Code "
         "availability and Author contributions. The Acknowledgement now precedes this section. Section 3.9 has been aligned "
         "with the Code availability statement.", "Declarations; Acknowledgement; Section 3.9.")
    P("Reviewer 1", bold=True, size=12)
    P("Reviewer 1 had no further comments. We thank Reviewer 1 again for the comments on the previous version.")
    P("Reviewer 2", bold=True, size=12)
    for i, c in enumerate(R2C, 1):
        item(f"R2.{i}", c, *R[i])
    P("We also removed two sentences in the manuscript that referred to the review process (Sections 3.5 and 4.3), "
      "shortened the title by removing the redundant word 'Prediction', and made minor corrections: a duplicated row was "
      "removed from Table 13 (and the corresponding counts in Section 4.3 corrected), the significance symbols were restored "
      "in the note to Table 8, the number of random seeds of the recurrent networks is now stated in the Abstract, a "
      "reference to a code repository was removed (the code is available on request), and two typographical errors in "
      "Section 2 were corrected.")
    P("We hope that the revised manuscript is now suitable for publication, and we thank the Editor and the Reviewers for "
      "their constructive comments.")
    P("Sincerely,")
    P(f"{AUTHOR} (corresponding author), on behalf of all authors")
    out = R2 / "Response_to_Reviewers_R2.docx"
    doc.save(out)
    pdf(out)
    print("saved", out)


def shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr()
    s = OxmlElement("w:shd")
    s.set(qn("w:val"), "clear")
    s.set(qn("w:color"), "auto")
    s.set(qn("w:fill"), hexcolor)
    tcPr.append(s)


def table(R):
    rows = [("Editor", None, None, None),
            ("E1", "Same Data availability statement in manuscript and submission system",
             "Statement unchanged; identical text entered in the submission system.", "Declarations"),
            ("E2", "Consent to publish 'Not applicable'", "Done.", "Declarations"),
            ("E3", "Consent to participate 'Not applicable'", "Done.", "Declarations"),
            ("E4", "Separate 'Declarations' section with subheadings",
             "Section 'Declarations' with subheadings Ethical approval, Consent to participate, Consent to publish and the "
             "remaining statements.", "Declarations"),
            ("Reviewer 1", None, None, None),
            ("R1", "No further comments", "-", "-"),
            ("Reviewer 2", None, None, None)]
    rows += [(f"R2.{i}", SUMMARY[i][0], SUMMARY[i][1], SUMMARY[i][2]) for i in range(1, 11)]
    doc = docx.Document()
    setup(doc, 9.5, 1.6)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Summary of Responses to the Editor and Reviewers (second revision)")
    r.bold = True
    r.font.size = Pt(14)
    p = doc.add_paragraph(f"Manuscript: {TITLE} ({SUB.split(' - ')[1]}). Detailed point-by-point responses are given in the "
                          "accompanying response letter; new tables and figures (S1-S6, S1-S3) are in the Supplementary "
                          "Material.")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tbl = doc.add_table(rows=1, cols=3)
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    widths = [Cm(1.9), Cm(5.4), Cm(10.5)]
    for c, (h, w) in enumerate(zip(["Review No", "Review", "Response"], widths)):
        cell = tbl.rows[0].cells[c]
        cell.width = w
        cell.text = ""
        run = cell.paragraphs[0].add_run(h)
        run.bold = True
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        shade(cell, "1F4E79")
    tbl.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    for no, c, resp, loc in rows:
        row = tbl.add_row()
        if c is None:
            m = row.cells[0].merge(row.cells[2])
            m.text = ""
            m.paragraphs[0].add_run(no).bold = True
            shade(m, "D9E2F3")
            continue
        for i, (val, w) in enumerate(zip([no, c, resp], widths)):
            row.cells[i].width = w
            row.cells[i].text = val
            if i == 0:
                row.cells[i].paragraphs[0].runs[0].bold = True
            if i == 1:
                row.cells[i].paragraphs[0].runs[0].italic = True
        if loc != "-":
            lr = row.cells[2].paragraphs[0].add_run(f" [Revised manuscript: {loc}]")
            lr.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)
    tbl.autofit = False
    for gc, w in zip(tbl._tbl.tblGrid.findall(qn("w:gridCol")), widths):
        gc.set(qn("w:w"), str(int(w.twips)))
    out = R2 / "Response_to_Reviewers_R2_Table.docx"
    doc.save(out)
    pdf(out)
    print("saved", out)


def main():
    R = responses(facts())
    letter(R)
    table(R)


if __name__ == "__main__":
    main()
