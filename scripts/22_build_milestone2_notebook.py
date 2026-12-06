from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]

NOTEBOOK = (
    ROOT / "notebooks"
    / "02_milestone2_statistical_modelling.ipynb"
)

NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)

nb = nbf.v4.new_notebook()
cells = []


def md(content):
    cells.append(
        nbf.v4.new_markdown_cell(content.strip())
    )


def code(content):
    cells.append(
        nbf.v4.new_code_cell(content.strip())
    )


# ==========================================================
# INTRODUCTION
# ==========================================================

md("""
# DineSense Analytics

## Milestone 2: Statistical Modelling and Evaluation

**University:** Uganda Christian University

**Programme:** Master of Science in Data Science and Analytics

**Course:** DSC8203 — Data Science Lifecycle

**Project:** Predicting Negative Restaurant Customer Ratings
Using Historical Review Patterns, Review Mining and
Data-Driven Decision Support

---

## Research objective

Develop an interpretable statistical model that estimates
the probability that a restaurant's next observed customer
review will receive a rating of one or two stars.

The model supports proactive investigation of customer
experience risks rather than autonomous management decisions.

This notebook presents the statistical modelling phase of
the CRISP-DM lifecycle using previously generated experimental
evidence and frozen model artefacts.
""")

code("""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd

from IPython.display import display, Image, Markdown

ROOT = Path.cwd()

if not (ROOT / "reports").exists():
    ROOT = ROOT.parent

RESULTS = ROOT / "reports" / "results"
FIGURES = ROOT / "reports" / "figures"
MODELS = ROOT / "models"

pd.set_option("display.max_columns", None)
pd.set_option("display.float_format", lambda x: f"{x:.6f}")


def table(filename):
    df = pd.read_csv(RESULTS / filename)
    display(df)
    return df


def summary(filename):
    with open(RESULTS / filename, encoding="utf-8") as f:
        return json.load(f)


def figure(folder, filename):
    display(Image(filename=str(FIGURES / folder / filename)))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


protected_models = [
    MODELS / "dinesense_Stat_model.pkl",
    MODELS / "dinesense_ML_model.pkl",
    MODELS / "dinesense_recommended_model.pkl"
]

original_hashes = {
    path.name: sha256(path)
    for path in protected_models
}

print("Statistical notebook environment ready.")
print("Frozen model integrity checkpoint established.")
""")

md("""
The notebook reads existing statistical evidence generated
by the project scripts. It does not retrain models, optimise
parameters or reopen the final test dataset.

The original model hashes are recorded to verify that
documentation activities do not modify the trained models.

The underlying experimental scripts are retained separately
to support reproducibility.
""")


# ==========================================================
# RESEARCH HYPOTHESES
# ==========================================================

md("""
## 1. Research hypotheses

### Hypothesis 1

- H0: Historical mean customer rating has no association
  with the probability of a subsequent negative review.
- H1: Lower historical mean customer rating is associated
  with a higher probability of a subsequent negative review.

### Hypothesis 2

- H0: Historical negative review rate has no association
  with subsequent negative review probability.
- H1: Higher historical negative review rate is associated
  with higher subsequent negative review probability.

### Dependent variable

The binary outcome is defined as:

- Y = 1 for ratings of one or two stars.
- Y = 0 for ratings of three, four or five stars.

### Independent variables

Candidate predictors include historical mean rating,
historical negative review rate, recent rating behaviour,
previous rating, historical rating variability,
rating trend and historical review volume.

Only information available before the review being
predicted is permitted.
""")


# ==========================================================
# MODEL SELECTION
# ==========================================================

md("""
## 2. Outcome distribution and model selection

Binary logistic regression was selected because the
dependent variable follows a Bernoulli outcome structure.

The logistic transformation constrains predicted
probabilities to the interval between zero and one.

The statistical model is expressed as:

$$
P(Y_i=1|X_i)=\\frac{1}{1+e^{-\\eta_i}}
$$

where:

$$
\\eta_i=\\beta_0+\\sum_{j=1}^{p}\\beta_jX_{ij}
$$

Ordinary least squares is less suitable because it may
produce probabilities outside the valid range and has
nonconstant error variance for binary outcomes.

Poisson and negative binomial regression are designed
primarily for count outcomes, while Gamma regression
is appropriate for positive continuous outcomes.

The original five-star rating could support ordinal
regression, but the operational objective specifically
requires identifying one- and two-star reviews.
""")

code("""
train = pd.read_csv(
    ROOT / "data" / "processed" / "dinesense_train.csv"
)

validation = pd.read_csv(
    ROOT / "data" / "processed" / "dinesense_validation.csv"
)

distribution = pd.DataFrame({
    "Partition": ["Training", "Validation"],
    "Observations": [len(train), len(validation)],
    "Negative reviews": [
        train["negative_review"].sum(),
        validation["negative_review"].sum()
    ],
    "Negative proportion": [
        train["negative_review"].mean(),
        validation["negative_review"].mean()
    ]
})

display(distribution)
""")

md("""
The negative class represents approximately 19% of training
observations and 21% of validation observations.

This class imbalance means that accuracy alone may provide
a misleading impression of model quality.

The restaurant stakeholder requires a model capable of
detecting meaningful customer experience risks, rather
than merely predicting the majority class.
""")


# ==========================================================
# BASELINE
# ==========================================================

md("""
## 3. Baseline model

**Examination reference: Part B, Question 1**

A majority-class probability baseline was established
using the training prevalence of negative reviews.

This provides a transparent benchmark against which
more sophisticated statistical models can be evaluated.

The baseline uses no explanatory predictors and therefore
cannot distinguish higher-risk from lower-risk restaurants.

**Reproducibility script:** `scripts/08_baseline_model.py`
""")

code("""
baseline = table("baseline_metrics.csv")

figure(
    "statistical",
    "01_baseline_confusion_matrix.png"
)
""")

md("""
### Interpretation

The baseline achieved approximately 79.26% validation
accuracy but zero recall for negative reviews.

Its ROC-AUC was 0.50, indicating no discrimination.

The result demonstrates why majority-class accuracy
is insufficient for this decision-support problem.

A restaurant manager using this baseline would receive
no negative-review alerts at the default threshold,
despite the existence of substantial customer dissatisfaction.
""")


# ==========================================================
# LOGISTIC MODEL DEVELOPMENT
# ==========================================================

md("""
## 4. Logistic regression model development

Four initial logistic regression specifications were
investigated.

| Model | Specification |
|---|---|
| M1 | Historical rating, review volume, previous rating and variability |
| M2 | Historical negative rate, recent negative rate, volume and variability |
| M3 | Historical rating, rating trend, volume, previous rating and variability |
| M4 | Negative review history with a variability interaction |

The alternative specifications allow comparison of
historical reputation, recent deterioration and
interaction effects.

Cluster-robust standard errors were used to account
for repeated observations within restaurants.

**Reproducibility script:** `scripts/09_logistic_regression.py`
""")

code("""
comparison = table("logistic_model_comparison.csv")

figure("statistical", "02_logistic_roc_curves.png")
figure("statistical", "03_logistic_pr_curves.png")
""")

md("""
### Interpretation

M3 achieved the lowest validation log loss of 0.440861,
the highest validation ROC-AUC of 0.747188 and the
lowest AIC of 30919.982 among the initial models.

Adding recent rating trend improved the model relative
to the simpler historical-rating specification.

AIC evaluates relative model fit while penalising
additional parameters. Comparisons are meaningful here
because these initial models use the same training outcome
and observations.

For restaurant management, this indicates that both
long-term reputation and recent changes in customer
ratings contain useful predictive information.
""")


# ==========================================================
# INTERACTION
# ==========================================================

md("""
## 5. Theoretically motivated interaction effect

Historical negative review frequency and historical rating
variability may jointly influence future review risk.

A restaurant with consistently poor ratings may behave
differently from one with highly variable customer experiences.

The M4 specification therefore includes the product of
centred historical negative review rate and centred
historical rating standard deviation.

$$
\\eta_i = \\beta_0 + \\beta_1N_i + \\beta_2V_i
+ \\beta_3N_iV_i + \\cdots
$$

The interaction allows the association between historical
negative review rate and future negative-review odds
to vary with historical rating variability.
""")

code("""
coefficients = pd.read_csv(
    RESULTS / "logistic_coefficients.csv"
)

interaction = coefficients[
    coefficients["model"] == "M4_interaction"
]

display(interaction)
""")

md("""
### Interpretation

The interaction coefficient was -1.437463, with a
cluster-robust p-value of 0.006768.

This suggests that the positive association between
historical negative review rate and subsequent negative
review odds becomes weaker as centred rating variability
increases, conditional on the other predictors.

The interaction improved AIC relative to M2 but did not
improve validation ROC-AUC relative to M2 or M3.

M4 was therefore not selected as the final specification.

Statistical significance should not be confused with
predictive usefulness.

The interaction is an observational association and
does not demonstrate that increasing rating variability
would improve customer satisfaction.
""")


# ==========================================================
# HYPOTHESIS EVALUATION
# ==========================================================

md("""
## 6. Hypothesis evaluation

The historical mean rating coefficient in M3 and
the historical negative review rate coefficient in M2
provide adjusted evidence relevant to the original
research hypotheses.
""")

code("""
hypothesis_evidence = coefficients[
    (
        (coefficients["model"] == "M3_rating_trend")
        &
        (coefficients["feature"] == "historical_mean_rating")
    )
    |
    (
        (coefficients["model"] == "M2_negative_history")
        &
        (
            coefficients["feature"]
            == "historical_negative_rate_centered"
        )
    )
]

display(hypothesis_evidence)
""")

md("""
### Interpretation

Historical mean rating had a negative coefficient of
-1.139919 in M3.

Historical negative review rate had a positive coefficient
of 3.646234 in M2.

Both associations were statistically significant using
restaurant-clustered standard errors.

The results support rejection of the corresponding
null hypotheses within the fitted model specifications.

However, observational confounding remains possible.
Restaurant location, cuisine, pricing, management changes
and customer selection may influence these relationships.

The models establish predictive associations rather
than causal effects.
""")


# ==========================================================
# DIAGNOSTICS
# ==========================================================

md("""
## 7. Statistical diagnostics

**Examination reference: Part B, Question 2**

Diagnostic evaluation examined:

- Model convergence and goodness of fit.
- Pearson and deviance residuals.
- Multicollinearity.
- Influential observations.
- Within-restaurant residual dependence.
- Probability calibration.
- Linearity of continuous predictors on the logit scale.

These diagnostics are appropriate for a binary logistic
model. Normally distributed outcome residuals and
constant Gaussian error variance are not requirements
of Bernoulli logistic regression.

**Reproducibility script:** `scripts/10_statistical_diagnostics.py`
""")

code("""
diagnostics = summary("statistical_diagnostics.json")

display(pd.DataFrame(
    diagnostics["goodness_of_fit"].items(),
    columns=["Diagnostic", "Value"]
))

display(pd.DataFrame(
    diagnostics["residual_summary"].items(),
    columns=["Residual diagnostic", "Value"]
))

figure("diagnostics", "01_regression_residuals.png")
figure("diagnostics", "02_binned_residuals.png")
""")

md("""
### Goodness-of-fit interpretation

Pearson dispersion was approximately 1.00049.

This provides no substantial dispersion warning under
the fitted Bernoulli model, although it does not establish
complete model adequacy or independence.

McFadden pseudo-R-squared was approximately 0.1155.

Unlike ordinary least squares R-squared, this statistic
should not be interpreted as the proportion of outcome
variance explained.

Residual diagnostics help identify systematic prediction
errors that may indicate omitted variables or an
inadequate functional form.
""")

code("""
vif = table("logistic_vif.csv")

display(pd.DataFrame(
    diagnostics["influence_summary"].items(),
    columns=["Influence diagnostic", "Value"]
))

figure("diagnostics", "03_cooks_distance.png")
""")

md("""
### Multicollinearity and influence

The maximum predictor VIF in M3 was 2.207552,
indicating limited multicollinearity concern.

Cook's distance flagged 2,576 observations using a
screening threshold of approximately 4/n.

Flagged observations are not automatically erroneous.
The threshold identifies cases requiring investigation,
rather than mandatory deletion.

These observations were examined through sensitivity
analysis before deciding whether to retain them.
""")

code("""
display(pd.DataFrame(
    diagnostics["dependence_summary"].items(),
    columns=["Dependence diagnostic", "Value"]
))

linearity = table("logit_linearity_tests.csv")
""")

md("""
### Independence and logit linearity

The pooled within-restaurant lag-one residual correlation
was approximately 0.00649.

Although this suggests weak pooled serial correlation,
repeated restaurant observations may still be dependent.

Cluster-robust inference and grouped validation were
therefore retained.

Quadratic departures from logit linearity were tested
for the continuous predictors, with Holm adjustment
for multiple comparisons.

Previous rating produced an adjusted p-value of 0.01233,
providing evidence that its relationship with log odds
was not adequately represented by a simple linear term.

This finding motivated the enhanced M5 specification.
""")


# ==========================================================
# LEAKAGE PREVENTION
# ==========================================================

md("""
## 8. Data leakage prevention and validation strategy

**Examination reference: Part B, Question 3**

A chronological 70/15/15 partition was used to reflect
the operational objective of predicting subsequent reviews.

Random splitting would permit later observations to
influence model development for earlier prediction periods.

Historical predictors were constructed using strictly
earlier reviews within each restaurant.

Current review text, current star rating and current
review votes were excluded from the predictive features.

Restaurant identifiers were used for grouping and
historical feature construction, not as model predictors.

The evaluation represents sequential next-review
prediction. Earlier reviews become available before
predicting later reviews.

It does not represent forecasting every future review
simultaneously from a single fixed historical date.
""")

code("""
audit = summary("sensitivity_summary.json")

display(pd.DataFrame(
    audit["leakage_audit"].items(),
    columns=["Leakage safeguard", "Result"]
))

feature_audit = summary("feature_timing_audit_summary.json")

display(feature_audit)
""")

md("""
### Interpretation

The development partitions contained unique review
identifiers, no overlapping review identifiers and
chronologically ordered observations.

The independent feature reconstruction audit provides
additional evidence that historical predictors were
constructed without using the current review outcome.

The final holdout was not used to select model
specifications, thresholds or calibration parameters.

Any future preprocessing or feature selection must
also be fitted exclusively on the relevant training
partition to avoid information leakage.
""")

code("""
group_cv = table("statistical_group_cv.csv")

display(
    group_cv[[
        "roc_auc",
        "log_loss",
        "f1_score"
    ]].agg(["mean", "std"])
)

assert group_cv["restaurant_overlap"].eq(0).all()
""")

md("""
### Grouped validation

Five-fold restaurant-grouped cross-validation produced
a mean ROC-AUC of 0.718517.

No restaurant appeared in both training and validation
within any grouped fold.

Grouped validation assesses transfer across restaurants,
while chronological validation assesses performance
across time.

The grouped result is lower than the main chronological
validation result, indicating that generalisation to
different restaurants deserves particular attention.

Grouped validation does not independently enforce
chronological ordering and is therefore a complementary
rather than replacement validation strategy.
""")


# ==========================================================
# SENSITIVITY
# ==========================================================

md("""
## 9. Sensitivity analysis

**Examination reference: Part B, Question 4**

Sensitivity analysis investigates whether the principal
conclusions remain stable when modelling assumptions
or data inclusion rules are changed.

The following scenarios were evaluated:

1. Reference M3 specification.
2. Conventional rather than cluster-robust standard errors.
3. Exclusion of Cook's distance flagged observations.
4. Minimum historical review requirement increased to ten.
5. Training restricted to observations from 2015 onward.
6. Addition of a quadratic previous-rating term.

Each scenario investigates a particular change relative
to the reference specification.

**Reproducibility script:** `scripts/11_sensitivity_analysis.py`
""")

code("""
sensitivity = table("statistical_sensitivity.csv")

stability = table("coefficient_stability.csv")

figure("sensitivity", "01_sensitivity_auc.png")
figure("sensitivity", "02_sensitivity_log_loss.png")
""")

md("""
### Interpretation

The minimum-history and recent-training scenarios
produced only small changes in validation ROC-AUC
and log loss.

Excluding influential observations increased log loss
from 0.440861 to 0.479260.

The historical mean rating and rating trend coefficients
remained negative, while historical rating variability
remained positive across the investigated specifications.

However, the review-volume and previous-rating
coefficients changed direction when influential
observations were removed.

These weaker associations should therefore be
interpreted cautiously.

The valid influential observations were retained because
their removal reduced predictive performance.

Conventional and cluster-robust standard errors
produce identical fitted coefficients and predictions
here; their distinction concerns statistical inference.

AIC values should not be directly compared across
sensitivity scenarios fitted on different observations.

Sensitivity analysis differs from feature ablation:
sensitivity examines changes in assumptions, while
ablation removes predictors and retrains the model.
""")


# ==========================================================
# FINAL MODEL
# ==========================================================

md("""
## 10. Enhanced statistical model

The M5 model extends M3 with a centred quadratic term
for previous rating.

The additional term addresses the nonlinearity identified
during statistical diagnostics.

The final specification is:

$$
\\eta = \\beta_0 + \\beta_1H + \\beta_2T
+ \\beta_3L + \\beta_4R + \\beta_5S
+ \\beta_6(R-c)^2
$$

where:

- H: historical mean rating.
- T: recent rating trend.
- L: logarithm of one plus prior review count.
- R: previous rating.
- S: historical rating standard deviation.
- c: training mean of previous rating.

**Reproducibility script:** `scripts/12_finalize_statistical_model.py`
""")

code("""
final_coefficients = pd.read_csv(
    RESULTS / "final_statistical_coefficients.csv"
)

final_coefficients["odds_ratio"] = np.exp(
    final_coefficients["coefficient"]
)

final_coefficients["odds_ratio_lower_95"] = np.exp(
    final_coefficients["ci_lower"]
)

final_coefficients["odds_ratio_upper_95"] = np.exp(
    final_coefficients["ci_upper"]
)

display(final_coefficients)

enhanced_vif = table("enhanced_model_vif.csv")

figure(
    "final_statistical",
    "03_nonlinear_rating_effect.png"
)
""")

md("""
### Stakeholder interpretation of coefficients

**Historical mean rating**

The coefficient is -1.147037. A one-star increase in
historical mean rating is associated with approximately
68.2% lower odds of a negative review, holding the other
model predictors constant.

**Rating trend**

The coefficient is -0.207729. A one-unit improvement
in recent rating trend is associated with approximately
18.8% lower negative-review odds.

**Log prior review count**

The coefficient is -0.055339. Greater historical review
volume is associated with slightly lower negative-review
odds. This relationship is comparatively weak and was
sensitive to influential-observation removal.

**Previous rating**

The linear coefficient is -0.013543, with a p-value
of approximately 0.498.

It must be interpreted jointly with the quadratic term,
rather than as an independent constant effect.

**Historical rating standard deviation**

The coefficient is 0.668014. A one-unit increase in
historical rating standard deviation is associated
with approximately 95.0% higher negative-review odds.

**Quadratic previous-rating term**

The coefficient is 0.032289, with a p-value of
approximately 0.002467.

The positive coefficient indicates curvature in the
previous-rating contribution to the log odds.

**Intercept**

The intercept represents the model's reference log odds
when its design predictors equal zero. This combination
is not a realistic restaurant profile, so the intercept
should not be interpreted as an ordinary restaurant's
baseline risk.

These are conditional odds associations, not direct
percentage-point probability changes or causal effects.

The maximum enhanced-model VIF was 2.707989.
""")


# ==========================================================
# CALIBRATION
# ==========================================================

md("""
## 11. Probability calibration and threshold selection

A useful decision-support model should provide meaningful
probabilities in addition to ranking observations by risk.

The validation partition was divided chronologically into:

- 3,835 calibration observations.
- 3,836 assessment observations.

Uncalibrated probabilities, intercept-only recalibration
and intercept-and-slope recalibration were compared.

The final test partition remained excluded from these
decisions.
""")

code("""
calibration = table("recalibration_comparison.csv")

final_summary = summary("final_statistical_summary.json")

display(final_summary)

figure(
    "final_statistical",
    "01_recalibration_comparison.png"
)
""")

md("""
### Interpretation

Intercept-only recalibration achieved the lowest
assessment log loss of 0.431398.

The calibration intercept was approximately 0.146815,
with the slope fixed at one.

Recalibration improved probability estimates without
changing the ranking of observations.

The final classification threshold was set at 0.23
using development-stage evidence.

This threshold prioritises identifying more potentially
negative customer experiences rather than maximising
majority-class accuracy.

It is an operational research threshold and should
be reviewed with the intended stakeholder before
real-world deployment.
""")

code("""
thresholds = table("threshold_comparison.csv")

figure("diagnostics", "05_threshold_analysis.png")
""")

md("""
The initial M3 threshold analysis demonstrates the
trade-off between missed negative reviews and false alerts.

Its development threshold of 0.21 must not be confused
with the final calibrated M5 threshold of 0.23.

The illustrative cost analysis assigns a cost of three
units to a false negative and one unit to a false positive.

These are hypothetical decision weights, not measured
restaurant financial losses.
""")


# ==========================================================
# UNCERTAINTY
# ==========================================================

md("""
## 12. Probability uncertainty

Approximate conditional 95% confidence intervals
were calculated for estimated review probabilities
using the coefficient covariance matrix.

On the logit scale, the standard error is:

$$
SE(\\hat{\\eta}) =
\\sqrt{x^T\\widehat{Cov}(\\hat{\\beta})x}
$$

The interval endpoints are transformed using the
logistic function.

These intervals quantify uncertainty in the estimated
conditional probability under the fitted model.
""")

code("""
display(pd.DataFrame(
    final_summary["uncertainty"].items(),
    columns=["Uncertainty measure", "Result"]
))

figure(
    "final_statistical",
    "02_probability_uncertainty.png"
)
""")

md("""
### Interpretation

The mean probability confidence interval width was
approximately 0.03528, equivalent to 3.53 percentage
points.

Approximately 8.63% of assessment observations had
intervals containing the operational alert threshold.

These cases deserve particular caution because the
estimated risk classification is sensitive to coefficient
uncertainty.

The intervals exclude calibration parameter uncertainty
and broader uncertainty arising from model specification,
future drift and unobserved predictors.

They are confidence intervals for estimated probabilities,
not conventional continuous-outcome prediction intervals.

The actual next-review outcome remains binary and uncertain.
""")


# ==========================================================
# FINAL EVALUATION
# ==========================================================

md("""
## 13. Final chronological holdout evaluation

**Examination reference: Part B, Question 5**

The frozen enhanced statistical model was evaluated
on the common chronological holdout of 7,671 reviews.

The same holdout was used for the baseline and final
machine learning model.

The reported results were generated by the existing
final evaluation script. This notebook reads those
results without reopening the holdout or changing
the fitted models.

**Reproducibility script:** `scripts/17_final_model_evaluation.py`
""")

code("""
test_results = pd.read_csv(
    RESULTS / "final_test_model_comparison.csv"
)

statistical_results = test_results[
    test_results["model"].isin([
        "Enhanced_Logistic_Regression",
        "Baseline"
    ])
]

display(statistical_results.T)

figure(
    "final_evaluation",
    "01_final_roc_comparison.png"
)

figure(
    "final_evaluation",
    "04_final_confusion_matrices.png"
)
""")

md("""
### Metric justification

ROC-AUC measures discrimination across classification
thresholds.

Average precision evaluates positive-class ranking
and is particularly informative under class imbalance.

Recall measures the proportion of negative reviews
successfully identified.

Precision measures the proportion of issued alerts
that correspond to actual negative reviews.

F1 balances precision and recall.

Balanced accuracy accounts for both class-specific
recall rates.

Log loss evaluates probabilistic predictions and
penalises confident incorrect predictions.

The Brier score measures mean squared probability error.

Accuracy is reported for completeness but is not
used as the sole criterion for model quality.
""")

code("""
intervals = pd.read_csv(
    RESULTS / "final_test_confidence_intervals.csv"
)

display(intervals[
    intervals["model"] == "Enhanced_Logistic_Regression"
])

figure(
    "final_evaluation",
    "05_auc_confidence_intervals.png"
)
""")

md("""
### Final statistical performance

The enhanced logistic model achieved:

- ROC-AUC: 0.762663.
- Average precision: 0.518391.
- Accuracy: 75.21%.
- Balanced accuracy: 68.91%.
- Precision: 45.12%.
- Recall: 57.66%.
- F1-score: 0.506231.
- Log loss: 0.443554.
- Brier score: 0.140637.

The model identified 975 negative reviews while
missing 716 negative reviews.

It generated 1,186 false-positive alerts.

Its log loss was approximately 16.33% lower than
the majority-class probability baseline.

The restaurant-cluster bootstrap 95% confidence
interval for ROC-AUC was approximately
0.734515 to 0.789321.

This supports useful discrimination while acknowledging
uncertainty across restaurants.
""")


# ==========================================================
# CONCLUSIONS
# ==========================================================

md("""
## 14. Stakeholder implications and limitations

The statistical evidence suggests that restaurant
management should prioritise monitoring:

1. Sustained deterioration in historical customer ratings.
2. Recent declines relative to long-term rating performance.
3. Inconsistent customer experiences.
4. Restaurants with repeated elevated-risk predictions.
5. Changes in the calibration of predicted risk over time.

Alerts should trigger proportionate human investigation,
including reviewing service processes, customer feedback
and operational conditions.

They should not automatically trigger disciplinary
action against restaurant employees.

### Model strengths

- Interpretable statistical coefficients.
- Leakage-aware historical feature construction.
- Restaurant-clustered statistical inference.
- Chronological and grouped validation.
- Probability calibration.
- Sensitivity and uncertainty analysis.
- Small computational and storage requirements.

### Model limitations

- Moderate rather than perfect discrimination.
- Substantial false-positive and false-negative counts.
- Dependence on historical review availability.
- Potential unobserved confounding.
- Online review selection and participation bias.
- Potential changes in customer behaviour over time.
- No demonstrated external validation for Uganda.
- Conditional uncertainty intervals omit some sources
  of uncertainty.

The data originate from selected Yelp markets in the
United States and Canada. Findings should not be
presented as validated estimates for Ugandan restaurants.

## 15. Conclusion

Enhanced logistic regression provides a transparent
and computationally efficient approach to estimating
subsequent negative restaurant review probability.

Historical reputation, recent rating trends and
rating variability provide useful predictive information.

The model substantially improves probabilistic prediction
relative to the majority-class baseline.

Nevertheless, it remains a decision-support research
prototype requiring local validation, ongoing monitoring
and human oversight.
""")


# ==========================================================
# INTEGRITY VERIFICATION
# ==========================================================

md("""
## 16. Model artefact and reproducibility verification

The statistical model is preserved as a frozen
serialised artefact.

The following check verifies that the notebook has
not modified any protected predictive model.
""")

code("""
integrity = []

for path in protected_models:
    current_hash = sha256(path)

    unchanged = (
        current_hash == original_hashes[path.name]
    )

    integrity.append({
        "Model": path.name,
        "Size_bytes": path.stat().st_size,
        "Unchanged": unchanged
    })

    assert unchanged, f"Model changed: {path.name}"

display(pd.DataFrame(integrity))

print("All frozen model integrity checks passed.")
print("No model retraining performed.")
print("No final test dataset loaded.")
print("Milestone 2 evidence presentation complete.")
""")

md("""
## Methodological references

1. P. Chapman et al., CRISP-DM 1.0:
   Step-by-Step Data Mining Guide, 2000.

2. D. W. Hosmer, S. Lemeshow and R. X. Sturdivant,
   Applied Logistic Regression, 3rd ed. Wiley, 2013.

3. G. James, D. Witten, T. Hastie and R. Tibshirani,
   An Introduction to Statistical Learning,
   2nd ed. Springer, 2021.

4. F. E. Harrell Jr., Regression Modeling Strategies,
   2nd ed. Springer, 2015.

5. T. Saito and M. Rehmsmeier,
   The Precision-Recall Plot Is More Informative than
   the ROC Plot When Evaluating Binary Classifiers
   on Imbalanced Datasets,
   PLOS ONE, vol. 10, no. 3, e0118432, 2015.

The project uses the Yelp Open Dataset subject to
its applicable dataset agreement. Redistribution
permission must be resolved before sharing restricted
data or derived artefacts.

---

**End of Milestone 2**
""")


# ==========================================================
# SAVE NOTEBOOK
# ==========================================================

nb["cells"] = cells

nb["metadata"] = {
    "kernelspec": {
        "display_name": "Python (DineSense)",
        "language": "python",
        "name": "dinesense"
    },
    "language_info": {
        "name": "python"
    }
}

nbf.write(nb, str(NOTEBOOK))

print("=" * 65)
print("MILESTONE 2 NOTEBOOK CREATED")
print("=" * 65)

print("Location:", NOTEBOOK)
print("Total cells:", len(cells))

print(
    "Markdown cells:",
    sum(c.cell_type == "markdown" for c in cells)
)

print(
    "Code cells:",
    sum(c.cell_type == "code" for c in cells)
)

print("Notebook ready for execution.")