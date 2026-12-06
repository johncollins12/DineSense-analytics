from pathlib import Path
import nbformat as nbf
import textwrap

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"
NOTEBOOKS.mkdir(exist_ok=True)

nb = nbf.v4.new_notebook()
cells = []


def md(content):
    cells.append(
        nbf.v4.new_markdown_cell(
            textwrap.dedent(content).strip()
        )
    )


def code(content):
    cells.append(
        nbf.v4.new_code_cell(
            textwrap.dedent(content).strip()
        )
    )


md("""
# DineSense Analytics

## Milestone 3: Machine Learning and Comparative Evaluation

**Institution:** Uganda Christian University

**Programme:** MSc Data Science and Analytics

**Course:** DSC8203 — Data Science Lifecycle

**Project:** Predicting Negative Restaurant Customer Ratings
Using Historical Review Patterns, Review Mining and
Data-Driven Decision Support

---

### Research objective

Develop and evaluate machine learning models capable of
estimating the probability that a restaurant's next customer
review will receive a rating of one or two stars.

The prediction uses only information available from
previously observed customer ratings.

### Examination coverage

- Question 6: Machine learning and feature selection.
- Question 7: Hyperparameter optimisation.
- Question 8: Feature ablation.
- Question 9: Comparative evaluation and recommendation.
- Question 10: Critical reflection and monitoring.

### Reproducibility

This notebook presents the experimental evidence generated
by the project's reproducible Python scripts.

It reads previously generated results rather than repeating
expensive model training or modifying the frozen models.

The final holdout results are presented for evaluation,
not for additional hyperparameter or threshold tuning.
""")


code("""
from pathlib import Path
import pandas as pd
import numpy as np
import json
import hashlib
from IPython.display import display, Image, Markdown

ROOT = Path.cwd()

if not (ROOT / "reports").exists():
    ROOT = ROOT.parent

RESULTS = ROOT / "reports" / "results"
FIGURES = ROOT / "reports" / "figures"
MODELS = ROOT / "models"

assert RESULTS.exists()
assert FIGURES.exists()
assert MODELS.exists()

pd.set_option("display.max_columns", None)
pd.set_option("display.max_colwidth", 100)
pd.set_option("display.float_format", lambda x: f"{x:.6f}")

SEED = 42

def table(name, columns=None, rows=None):
    path = RESULTS / name
    assert path.exists(), f"Missing result: {name}"

    df = pd.read_csv(path)

    if columns is not None:
        df = df[columns]

    if rows is not None:
        df = df.head(rows)

    display(df)
    return df

def summary(name):
    path = RESULTS / name
    assert path.exists(), f"Missing result: {name}"

    with open(path, encoding="utf-8") as f:
        result = json.load(f)

    print(json.dumps(result, indent=4))
    return result

def figure(folder, name):
    path = FIGURES / folder / name
    assert path.exists(), f"Missing figure: {path}"
    display(Image(filename=str(path)))

def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

protected_models = [
    "dinesense_Stat_model.pkl",
    "dinesense_ML_model.pkl",
    "dinesense_recommended_model.pkl"
]

initial_hashes = {
    name: checksum(MODELS / name)
    for name in protected_models
}

print("Experimental evidence environment ready.")
print("Random seed:", SEED)
print("Protected model artefacts:", len(initial_hashes))
""")


md("""
### Methodological interpretation

A fixed random seed supports reproducibility where stochastic
algorithms are used.

The saved model checksums provide an integrity safeguard:
the notebook must not silently modify the trained models.

Separating experimental scripts from the academic evidence
notebook also improves maintainability and allows individual
analytical stages to be reproduced independently.
""")


md("""
# Question 6 — Machine Learning and Feature Selection

## 6.1 Algorithm selection

Three supervised machine learning algorithms were evaluated.

### Decision Tree

A decision tree recursively partitions the predictor space
into regions associated with different outcome probabilities.

It provides an interpretable nonlinear benchmark and can
capture interactions without requiring their explicit
specification.

Its principal limitation is high variance. An unrestricted
tree may learn noise and produce unstable probabilities.

### Random Forest

Random Forest combines multiple decision trees using
bootstrap aggregation and random feature selection.

Averaging predictions can reduce variance and improve
generalisation relative to a single tree.

Its limitations include greater computational requirements,
larger model artefacts and less direct interpretability.

### Histogram Gradient Boosting

Histogram Gradient Boosting builds an additive ensemble of
trees that progressively correct prediction errors.

Histogram-based splitting improves computational efficiency
and allows nonlinear relationships to be modelled.

However, excessive complexity or inappropriate learning
rates can lead to overfitting.

### Alternative methods

Support vector machines and neural networks were not
prioritised because the dataset contains a relatively small
number of structured predictors and the stakeholder requires
interpretable probability estimates.

These alternatives might be investigated if future evidence
demonstrates that the selected models are insufficient.

### Relevance to the stakeholder

The comparison investigates whether nonlinear machine
learning offers meaningful improvements over transparent
statistical modelling for restaurant risk management.
""")


code("""
initial_ml = table("initial_ml_comparison.csv")

initial_summary = summary("initial_ml_summary.json")

initial_benchmark = table(
    "initial_statistical_ml_benchmark.csv"
)

figure(
    "machine_learning",
    "02_ml_auc_comparison.png"
)

figure(
    "machine_learning",
    "03_ml_generalisation.png"
)
""")


md("""
### Interpretation

The initial experiments establish the relative predictive
performance and generalisation behaviour of the candidate
algorithms before optimisation.

ROC-AUC evaluates discrimination, while log loss evaluates
the quality of predicted probabilities.

Accuracy alone is insufficient because negative reviews
represent a minority of the observations.

A model that predicts every review as non-negative may
achieve apparently strong accuracy while detecting no
negative reviews.

For management, probability quality and negative-review
detection are therefore more informative than accuracy alone.
""")


md("""
## 6.2 Filter feature selection

Mutual information was used as a filter method to evaluate
the statistical dependence between individual historical
predictors and the binary outcome.

Unlike ordinary linear correlation, mutual information can
capture nonlinear dependence.

However, it evaluates predictors individually and does not
fully account for redundancy or joint predictive effects.

Feature selection must be fitted using training observations
rather than the final test dataset.
""")


code("""
mi = table("mutual_information_features.csv")

figure(
    "machine_learning",
    "01_mutual_information.png"
)
""")


md("""
### Stakeholder interpretation

Historical rating characteristics provide useful information
about future negative-review risk.

Nevertheless, a high mutual information score does not
establish a causal relationship.

Management should treat these variables as predictive
signals rather than evidence that manipulating a rating
statistic will directly improve customer experience.
""")


md("""
## 6.3 Embedded feature selection

L1-regularised logistic regression was used as an embedded
feature selection method.

L1 regularisation can shrink some coefficients to zero,
allowing less informative or redundant predictors to be
excluded.

Standardisation is performed within the selection pipeline
because coefficient penalisation depends on feature scale.

This differs from the mutual information filter because
selection considers predictors jointly within a fitted model.
""")


code("""
embedded = table("embedded_feature_selection.csv")

selection_impact = table(
    "feature_selection_impact.csv"
)
""")


md("""
### Interpretation and operational implications

The feature selection comparison evaluates whether reducing
the predictor set improves predictive performance,
computational efficiency or maintainability.

A smaller feature set is not automatically superior.
Removing a variable can discard useful information,
particularly when nonlinear interactions are present.

The optimised Random Forest ultimately retained seven of
the eight original predictors.

Rating trend was excluded by embedded feature selection.

This does not mean that rating trend has no predictive value
in every model. The statistical model retains it, illustrating
that feature usefulness depends on model structure and
relationships with other predictors.
""")


md("""
# Question 7 — Hyperparameter Optimisation

## 7.1 Chronological cross-validation

Restaurant reviews are temporally ordered observations.

Randomly mixing earlier and later reviews during validation
could produce an unrealistically optimistic evaluation.

Chronological cross-validation instead trains models using
earlier observations and evaluates them using subsequent
observations.

Feature selection and any required scaling are fitted
within each training fold.

The final holdout remains outside model optimisation.

Repeated observations from the same restaurant also create
dependence. Chronological validation reflects the intended
sequential prediction task, while restaurant-grouped
validation provides a complementary assessment of
generalisation across establishments.
""")


code("""
folds = table("chronological_cv_folds.csv")

hyperparameter_summary = summary(
    "hyperparameter_summary.json"
)
""")


md("""
### Interpretation

Chronological folds provide a more realistic approximation
of future deployment than unrestricted random splitting.

The validation design does not guarantee that future
restaurants or market conditions will resemble the
development dataset.

The complementary restaurant-level assessment is therefore
important when interpreting generalisation.
""")


md("""
## 7.2 Grid search and search-space justification

Grid search evaluates specified combinations of
hyperparameters under a consistent validation procedure.

Log loss was used to prioritise the quality of probability
estimates.

For decision trees and Random Forest, depth and minimum leaf
size control complexity and reduce unstable estimates from
small terminal nodes.

Random Forest also varies the number of candidate features
considered at each split.

For Histogram Gradient Boosting, learning rate, iteration
count, leaf count and L2 regularisation control the balance
between flexibility and generalisation.

The search also compares alternative feature selection
strategies.
""")


code("""
search_files = {
    "Decision Tree": "grid_search_Decision_Tree.csv",
    "Random Forest": "grid_search_Random_Forest.csv",
    "Histogram Gradient Boosting":
        "grid_search_Histogram_Gradient_Boosting.csv"
}

for algorithm, filename in search_files.items():

    display(Markdown(f"### {algorithm}"))

    df = pd.read_csv(RESULTS / filename)

    parameter_columns = [
        c for c in df.columns
        if c.startswith("param_model__")
    ]

    print("Configurations evaluated:", len(df))

    print("Hyperparameter search space:")

    for column in parameter_columns:
        print(
            column,
            df[column].drop_duplicates().tolist()
        )

    preferred = [
        "feature_selection",
        "cv_log_loss",
        "cv_training_log_loss",
        "mean_test_roc_auc",
        "std_test_roc_auc",
        "cv_auc_gap",
        "rank_test_log_loss"
    ]

    available = [
        c for c in preferred
        if c in df.columns
    ]

    if "rank_test_log_loss" in df.columns:
        df = df.sort_values("rank_test_log_loss")

    elif "cv_log_loss" in df.columns:
        df = df.sort_values("cv_log_loss")

    display(
        df[parameter_columns + available].head(5)
    )
""")


md("""
### Interpretation

Restricting model complexity is particularly important
because many predictors describe overlapping aspects of
historical customer ratings.

Grid search is transparent and reproducible, although its
computational cost increases with the number of parameters.

Randomised search would be a reasonable alternative for a
substantially larger search space.

The selected configurations represent the best observed
choices within the investigated search space, rather than
proof of a globally optimal model.
""")


code("""
optimized = table("optimized_ml_comparison.csv")

improvement = table(
    "hyperparameter_improvement.csv"
)

figure(
    "hyperparameter_optimization",
    "01_optimized_cv_comparison.png"
)

figure(
    "hyperparameter_optimization",
    "02_optimization_improvement.png"
)

figure(
    "hyperparameter_optimization",
    "03_generalization_gap.png"
)
""")


md("""
## 7.3 Bias-variance considerations

The optimised machine learning candidate was Random Forest,
using embedded L1 feature selection.

Its selected configuration included:

- Maximum tree depth: 5.
- Maximum features: square root.
- Minimum samples per leaf: 100.
- Seven retained historical predictors.

Restricting depth and increasing minimum leaf size reduce
the likelihood of learning unstable patterns from small
groups of observations.

The generalisation gap should be interpreted alongside
validation performance and temporal changes in the data.

A small or negative gap is not, by itself, proof that
overfitting is absent because chronological folds can differ
in outcome prevalence and prediction difficulty.

For the stakeholder, controlled complexity supports more
stable probability estimates and reduces unnecessary
maintenance costs.
""")


md("""
## 7.4 Probability calibration

A model may rank observations effectively while producing
systematically inaccurate probabilities.

Calibration was therefore investigated using a chronological
validation partition divided into calibration and assessment
subsets.

The Random Forest was trained using 35,796 observations.
Calibration used 3,835 observations, while subsequent
assessment used 3,836 observations.

The final test partition was not used for calibration.
""")


code("""
ml_calibration = table(
    "ml_calibration_comparison.csv"
)

ml_summary = summary(
    "ml_calibration_ablation_summary.json"
)

figure(
    "ml_calibration_ablation",
    "01_ml_calibration.png"
)
""")


md("""
### Interpretation

Intercept-and-slope recalibration reduced assessment log
loss from approximately 0.434324 to 0.433247.

Brier score improved from approximately 0.136675 to
0.136195.

ROC-AUC remained unchanged at approximately 0.749325
because the recalibration was a monotonic transformation
of the original predictions.

Calibration improves the interpretation of risk estimates,
which is important when managers use predicted probabilities
to prioritise limited operational resources.
""")


md("""
## 7.5 Classification threshold selection

The default classification threshold of 0.50 was compared
with a threshold selected from development evidence.

A lower threshold increases sensitivity to potentially
negative customer experiences, but may also increase
unnecessary alerts.

Threshold selection therefore involves a practical trade-off
between missed negative reviews and false alerts.
""")


code("""
thresholds = table(
    "ml_threshold_comparison.csv"
)

figure(
    "ml_calibration_ablation",
    "02_ml_threshold_analysis.png"
)

calibrated_benchmark = table(
    "calibrated_model_benchmark.csv"
)
""")


md("""
### Interpretation

The selected Random Forest threshold was 0.25.

Assessment recall increased from 21.92% to 52.31%,
while F1-score increased from 0.3317 to 0.4817.

Precision decreased from 68.13% to 44.64%.

The threshold therefore detects more negative reviews at
the cost of additional false alerts.

The illustrative operational cost decreased from 1,907
to 1,622 units under the specified cost assumptions.

These cost units are hypothetical and do not represent
verified financial losses.

The selected threshold was frozen before final evaluation.
""")


md("""
# Question 8 — Feature Ablation Study

## 8.1 Methodological approach

Feature ablation measures the effect of removing one
predictor and retraining the model.

Each of the seven predictors retained by the optimised
Random Forest was removed individually.

The resulting model was retrained using the remaining
six predictors and evaluated against the corresponding
full-feature reference model.

Both reference and ablated predictions were evaluated
without probability recalibration to maintain a consistent
comparison.

The ablation experiments were conducted using development
data rather than the final test partition.

Predictors were ranked by the increase in log loss.
""")


code("""
ablation = table("feature_ablation_results.csv")

figure(
    "ml_calibration_ablation",
    "03_feature_ablation.png"
)

assert len(ablation) == 7

assert ablation["remaining_features"].eq(6).all()

print("Seven individual ablation experiments verified.")
""")


md("""
### Interpretation

Historical mean rating produced the largest deterioration
in log loss when removed, with an increase of approximately
0.001041.

Previous rating and recent mean rating ranked second
and third respectively.

Removing log prior review count produced a small improvement
in log loss of approximately 0.000147.

The modest differences suggest that several historical
predictors contain overlapping information.

These findings do not establish that review count should
always be removed. A different dataset, time period or
model structure may produce different results.

No final model was modified using these ablation findings
after holdout evaluation.

For restaurant management, historical customer experience
is an important predictive signal, but it should not be
interpreted as a direct causal explanation.
""")


md("""
## 8.2 Feature importance comparison

Three distinct approaches are considered:

1. Ablation: remove a feature and retrain the model.
2. Native importance: measure impurity reduction within
   the fitted Random Forest.
3. Permutation importance: disrupt a feature while keeping
   the fitted model unchanged.

The approaches answer different questions and may produce
different rankings.
""")


code("""
native = table("ml_native_feature_importance.csv")

permutation = table("ml_permutation_importance.csv")

figure(
    "ml_calibration_ablation",
    "04_permutation_importance.png"
)
""")


md("""
### Interpretation

Historical negative rate ranked first under both native
and permutation importance.

Historical mean rating ranked first under ablation.

This difference is consistent with redundancy among
historical rating variables.

When a model is retrained, remaining correlated predictors
may compensate for a removed feature.

Permutation importance instead disrupts information
used by an already fitted model.

Native impurity importance can also favour variables
with greater opportunities for splitting.

Rating trend had zero permutation importance in the
Random Forest because embedded selection excluded it.

This finding does not invalidate its contribution to
the enhanced logistic regression model.
""")


md("""
## 8.3 Distinguishing related analytical concepts

**Feature selection** determines which predictors should
be included in a model.

**Sensitivity analysis** investigates whether findings
change when modelling assumptions or analytical decisions
are modified.

**Feature ablation** removes a predictor and retrains the
model to measure its incremental predictive contribution.

**Feature importance** describes how strongly a fitted
model relies on a predictor according to a defined measure.

**Explainability** communicates how a model generates
a particular prediction.

These concepts are complementary rather than interchangeable.
""")


md("""
# Question 9 — Comparative Evaluation

## 9.1 Independent temporal feature audit

Before interpreting final predictive performance,
historical feature construction was independently verified.

The audit reconstructs historical predictors and checks
whether the information used for prediction precedes
the target review.

This is necessary because temporal leakage can produce
artificially strong predictive performance.
""")


code("""
audit = summary("feature_timing_audit_summary.json")

figure(
    "feature_audit",
    "01_feature_timing_verification.png"
)

assert audit["total_feature_mismatches"] == 0

assert audit["strict_historical_order_verified"]

assert audit["illustrative_future_outcome_invariance"]

assert not audit["test_partition_loaded"]

print("Historical feature audit: PASSED")
""")


md("""
### Interpretation

The audit independently checked 391,203 feature values
across 43,467 development observations.

No mismatches were detected.

The maximum absolute numerical difference was approximately
5.94 × 10^-15, consistent with floating-point rounding.

The future-outcome invariance test confirmed that changing
a future outcome did not alter an earlier historical
prediction profile.

The intended prediction protocol is sequential:
previously observed reviews may update the history before
the next review is predicted.

This is not a batch forecast in which all future review
outcomes are simultaneously unknown.

The audit provides strong evidence against the specific
temporal leakage mechanisms investigated, but does not
prove the absence of every possible source of bias.
""")


md("""
## 9.2 Common final holdout

The baseline, enhanced logistic regression and optimised
Random Forest were evaluated using the same chronological
holdout of 7,671 reviews from 338 restaurants.

The holdout contains 1,691 negative reviews, representing
approximately 22.04% of observations.

Model parameters, probability calibration and classification
thresholds were fixed before final evaluation.
""")


code("""
final_summary = summary(
    "final_test_evaluation_summary.json"
)

assert final_summary["same_test_observations"]

assert final_summary["frozen_models_unchanged"]

assert not final_summary["test_set_used_for_training"]

assert not final_summary[
    "test_set_used_for_threshold_tuning"
]

assert not final_summary[
    "test_set_used_for_calibration"
]

comparison = table(
    "final_test_model_comparison.csv",
    columns=[
        "model",
        "observations",
        "threshold",
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "average_precision",
        "log_loss",
        "brier_score",
        "model_size_bytes"
    ]
)

assert comparison["observations"].eq(7671).all()
""")


md("""
## 9.3 Evaluation metric justification

Accuracy measures the proportion of correctly classified
observations but can be misleading under class imbalance.

Balanced accuracy gives equal weight to sensitivity
and specificity.

Precision measures the proportion of alerts that correspond
to actual negative reviews.

Recall measures the proportion of actual negative reviews
successfully detected.

F1-score balances precision and recall.

ROC-AUC evaluates discrimination across classification
thresholds.

Average precision summarises precision-recall performance
and is useful for minority-class detection.

Log loss evaluates probabilistic predictions and penalises
confident incorrect predictions.

Brier score measures the mean squared error of predicted
probabilities.

Regression metrics such as ordinary R-squared and RMSE
on continuous outcomes are not the primary evaluation
criteria because the research target is binary.
""")


code("""
figure(
    "final_evaluation",
    "01_final_roc_comparison.png"
)

figure(
    "final_evaluation",
    "02_final_precision_recall.png"
)

figure(
    "final_evaluation",
    "03_final_calibration.png"
)
""")


md("""
### Comparative interpretation

The enhanced logistic regression achieved ROC-AUC of
approximately 0.7627, compared with 0.7614 for Random
Forest and 0.5000 for the baseline.

Both trained models substantially improved discrimination
relative to the baseline.

The baseline achieved the highest accuracy because it
classified all observations as non-negative at its
default threshold.

However, its recall was zero, making it unsuitable as
a negative-review early-warning system.

Random Forest achieved slightly higher precision than
logistic regression, while logistic regression achieved
higher recall and F1-score.

Machine learning did not demonstrate a clear improvement
over the enhanced statistical model.

A plausible explanation is that the engineered historical
features already capture much of the available predictive
signal in a form suitable for logistic regression.
""")


code("""
confusion = table(
    "final_test_model_comparison.csv",
    columns=[
        "model",
        "true_negatives",
        "false_positives",
        "false_negatives",
        "true_positives",
        "alert_rate",
        "illustrative_cost"
    ]
)

figure(
    "final_evaluation",
    "04_final_confusion_matrices.png"
)
""")


md("""
### Operational interpretation

The enhanced logistic regression detected 975 negative
reviews, compared with 906 detected by Random Forest.

It therefore detected 69 additional negative reviews,
while producing 149 additional false alerts.

Its recall of 57.66% indicates that approximately 42.34%
of actual negative reviews remained undetected.

The model should therefore complement existing customer
feedback procedures rather than replace them.

Managers must consider the workload generated by alerts
and the consequences of missed negative experiences.
""")


md("""
## 9.4 Predictive uncertainty

Reviews from the same restaurant are not necessarily
statistically independent.

Restaurant-level bootstrap resampling was used to estimate
uncertainty while preserving within-restaurant dependence.

The final evaluation used 1,000 bootstrap repetitions.

Paired comparisons evaluate differences between models
on the same resampled restaurant groups.
""")


code("""
intervals = table(
    "final_test_confidence_intervals.csv"
)

paired = table(
    "paired_model_comparison.csv"
)

figure(
    "final_evaluation",
    "05_auc_confidence_intervals.png"
)

figure(
    "final_evaluation",
    "06_final_log_loss.png"
)
""")


md("""
### Interpretation

The enhanced logistic regression ROC-AUC confidence
interval was approximately 0.7345 to 0.7893.

The Random Forest interval was approximately 0.7339
to 0.7876.

The paired confidence intervals for differences in ROC-AUC
and log loss both include zero.

Consequently, statistically established superiority of
either trained model cannot be claimed.

The recommendation must instead consider predictive
performance together with operational usefulness,
interpretability and deployment requirements.

These bootstrap intervals describe uncertainty conditional
on the fitted models and the observed evaluation setting.
They do not capture every source of uncertainty associated
with future deployment.
""")


md("""
## 9.5 Restaurant-level generalisation

The final holdout contains restaurants represented during
training and restaurants absent from the training partition.

Separate evaluation of these groups helps investigate
whether performance depends on prior representation of
an establishment in model training.
""")


code("""
generalisation = table(
    "restaurant_generalisation_results.csv",
    columns=[
        "subgroup",
        "model",
        "restaurants",
        "observations",
        "roc_auc",
        "recall",
        "log_loss",
        "observed_negative_rate",
        "mean_predicted_risk"
    ]
)
""")


md("""
### Interpretation

The enhanced logistic regression achieved ROC-AUC of
approximately 0.7495 for previously represented restaurants
and 0.7701 for restaurants absent from training.

However, recall decreased from approximately 59.62%
to 46.69% for the latter group.

The differences in outcome prevalence and sample composition
must be considered when comparing subgroup metrics.

These results do not establish generalisation to restaurants
without historical ratings.

Every eligible prediction requires at least five prior
reviews.

They also do not establish generalisation to Uganda or
other markets not represented in the dataset.
""")


md("""
## 9.6 Operational cost sensitivity

The illustrative cost function is:

Cost = false negatives × missed-review cost
       + false positives × false-alert cost.

Different cost ratios represent different management
priorities.

The evaluation compares the fixed model thresholds under
alternative cost assumptions rather than retuning the
thresholds on the final holdout.
""")


code("""
costs = table("operational_cost_sensitivity.csv")

display(
    costs.pivot(
        index="false_negative_cost",
        columns="model",
        values="illustrative_cost"
    )
)

figure(
    "explainability",
    "03_operational_cost_sensitivity.png"
)
""")


md("""
### Interpretation

At a missed-review to false-alert cost ratio of 3:1,
the enhanced logistic regression produced an illustrative
cost of 3,334 units.

Random Forest produced 3,392 units, while the baseline
produced 5,073 units.

The logistic regression therefore reduced illustrative
cost by approximately 34.28% relative to the baseline.

However, at a ratio of 2:1, Random Forest produced a
slightly lower cost than logistic regression.

At equal error costs, the baseline produced the lowest
cost among the evaluated fixed-threshold models.

The preferred model consequently depends on the actual
operational consequences of different errors.

The assumed cost ratios must be validated with the
stakeholder before operational adoption.
""")


md("""
## 9.7 Final model recommendation

The enhanced logistic regression is recommended because
it combines competitive predictive performance with
transparent explanations and low deployment complexity.

Its recommendation is based on the overall evaluation
rather than a claim of statistically proven superiority.
""")


code("""
recommendation = summary(
    "model_recommendation_summary.json"
)

assert recommendation["recommended_model"] == (
    "Enhanced_Logistic_Regression"
)

assert not recommendation[
    "statistical_superiority_established"
]

assert not recommendation[
    "test_model_parameters_modified"
]

assert not recommendation["test_threshold_modified"]

for name in protected_models:

    path = MODELS / name

    print(
        name,
        "| Size:",
        path.stat().st_size,
        "bytes"
    )

stat_size = (
    MODELS / "dinesense_Stat_model.pkl"
).stat().st_size

ml_size = (
    MODELS / "dinesense_ML_model.pkl"
).stat().st_size

print(
    "Random Forest to statistical model size ratio:",
    round(ml_size / stat_size, 2)
)
""")


md("""
### Justification

The enhanced logistic regression achieved the lowest
observed final log loss and the highest observed ROC-AUC,
recall and F1-score among the evaluated candidates.

Its statistical model artefact occupies 1,564 bytes,
compared with 721,305 bytes for Random Forest.

The recommended deployment bundle occupies 2,987 bytes.

The statistical model also provides coefficient-based
explanations that can be communicated to nontechnical
restaurant managers.

Random Forest remains a credible alternative because it
offers similar discrimination and produces fewer false
alerts at its selected threshold.

The recommended model is suitable for further controlled
evaluation, but prospective operational validation is
required before relying on its predictions in practice.
""")


md("""
## 9.8 Prediction explainability

The recommended model estimates negative-review risk
using historical rating characteristics.

Illustrative scenarios demonstrate how predicted risk
changes across different rating histories.

Local explanations communicate the contributions of
individual model terms to the estimated log odds.

These explanations describe the model's mathematical
behaviour and must not be interpreted as causal effects.
""")


code("""
scenarios = table(
    "illustrative_prediction_scenarios.csv"
)

figure(
    "explainability",
    "01_illustrative_risk_scenarios.png"
)

figure(
    "explainability",
    "02_local_prediction_explanation.png"
)

acceptance = table(
    "prediction_engine_acceptance_tests.csv"
)

assert acceptance["status"].eq("PASS").all()

assert np.allclose(
    acceptance["expected_probability"],
    acceptance["actual_probability"]
)

print("Prediction engine reference scenarios: PASSED")
""")


md("""
### Stakeholder interpretation

The prediction engine estimates approximately 6.39%
negative-review risk for the consistently high-rating
scenario and 67.89% for the persistently low-rating scenario.

The declining-rating scenario produces approximately
45.82% risk.

These examples demonstrate how the system translates
historical rating patterns into interpretable probabilities.

They are illustrative scenarios rather than forecasts
for named real-world restaurants.

The successful acceptance tests establish consistency
between the reference predictions and deployment engine,
not prospective predictive validity.
""")


md("""
# Question 10 — Critical Reflection and Monitoring

## 10.1 Evidence of temporal deterioration

Predictive relationships may change as customer
expectations, restaurant operations, platform participation
and market conditions evolve.

Temporal performance was examined within the final
chronological holdout.
""")


code("""
temporal = table(
    "temporal_test_performance.csv",
    columns=[
        "year",
        "model",
        "observations",
        "roc_auc",
        "recall",
        "log_loss",
        "observed_negative_rate",
        "mean_predicted_risk"
    ]
)

figure(
    "final_evaluation",
    "07_temporal_monitoring.png"
)
""")


md("""
### Interpretation

The recommended model ROC-AUC decreased from approximately
0.7784 in 2020 to 0.7522 in 2021 and 0.7348 in 2022.

Log loss increased from approximately 0.4248 to 0.4561
and 0.4671 over the corresponding periods.

The model also underestimated the observed negative-review
rate in each period.

These results suggest potential temporal deterioration
and calibration drift.

However, the 2022 evaluation contains only 226 observations
from a partial year.

Changes in sample composition, outcome prevalence and
statistical uncertainty may explain some of the differences.

The findings justify monitoring but do not independently
establish the cause or presence of concept drift.
""")


md("""
## 10.2 Additional data requirements

Future development should investigate the value of:

- Recent customer reviews from the intended deployment market.
- Waiting times and service delivery measurements.
- Complaint resolution outcomes.
- Order accuracy and operational quality indicators.
- Restaurant capacity and staffing conditions.
- Consistently recorded customer feedback across channels.

Any new predictor must be available before the target
review occurs.

Collecting current-review information and using it to
predict that same review would introduce target leakage.

Data collection should follow applicable privacy,
consent, licensing and data minimisation requirements.
""")


md("""
## 10.3 Proposed monitoring framework

The following monitoring rules are provisional management
recommendations, not thresholds validated by this study.

| Indicator | Proposed frequency | Proposed investigation trigger |
|---|---|---|
| Input validity | Every prediction | Invalid or missing ratings |
| Historical coverage | Every prediction | Fewer than five prior reviews |
| Feature distribution | Monthly | Material change from reference distribution |
| Outcome prevalence | Monthly | Change exceeding five percentage points |
| ROC-AUC | Monthly or quarterly | Sustained decrease exceeding 0.05 |
| Recall | Monthly or quarterly | Sustained decrease below 0.45 |
| Calibration | Monthly or quarterly | Observed and predicted risk differ by over five percentage points |
| Alert workload | Weekly | Alerts exceed available review capacity |
| Subgroup performance | Quarterly | Persistent unexplained performance differences |
| Data permissions | Before new acquisition or sharing | Expired or unresolved authorisation |

Monitoring should use sufficiently large evaluation windows
and account for uncertainty.

A single small-sample fluctuation should not automatically
trigger retraining.

Operational thresholds should be agreed with the stakeholder
and validated prospectively.
""")


md("""
## 10.4 Retraining and replacement strategy

Retraining should be considered when sustained deterioration
is supported by sufficiently reliable new observations.

The process should include:

1. Investigate data quality and possible distribution changes.
2. Confirm that the target definition remains appropriate.
3. Acquire legally permitted and relevant recent data.
4. Reconstruct historical predictors without temporal leakage.
5. Compare recalibration, retraining and alternative models.
6. Use chronological validation and a new untouched holdout.
7. Evaluate calibration, discrimination and operational costs.
8. Document the model version and obtain approval.
9. Retain the previous model for rollback where appropriate.

Recalibration may be sufficient when discrimination remains
stable but estimated probabilities become inaccurate.

Model replacement may be necessary when the underlying
predictive relationships change substantially.

A newly trained model should not automatically replace
the existing model without comparative evaluation.
""")


md("""
## 10.5 Ethical and operational limitations

### Platform selection bias

Online reviewers may not represent all restaurant customers.

Customers with unusually positive or negative experiences
may be more likely to publish reviews.

### Geographic limitations

The dataset represents selected North American markets.

The results do not establish predictive validity in Uganda.

Local prospective validation is required before applying
the model to Ugandan restaurant operations.

### Historical limitations

The available observations end in January 2022.

Current customer behaviour may differ from the historical
development and evaluation periods.

### Cold-start limitation

The model requires at least five prior ratings and cannot
provide a supported prediction for restaurants without
sufficient review history.

### Causal limitations

The study is observational.

Associations between historical ratings and future outcomes
do not establish causal effects of specific management
interventions.

### Privacy and licensing

Customer information should be minimised and handled
according to applicable data protection obligations.

Pseudonymisation does not necessarily constitute anonymity.

Dataset redistribution and publication permissions remain
subject to the applicable dataset agreement and must be
resolved before restricted artefacts are shared.

### Human oversight

Predictions should support investigation and prioritisation.

They should not be used as the sole basis for punitive
employee decisions or automatic conclusions about service
quality.

### Feedback effects

Interventions prompted by the system may change subsequent
customer outcomes and the distribution of future training
data.

These effects should be documented during prospective
evaluation.
""")


md("""
# Milestone 3 Conclusion

The machine learning experiments evaluated Decision Tree,
Random Forest and Histogram Gradient Boosting using
historical rating predictors.

Filter and embedded feature selection, chronological
cross-validation, grid search, calibration and feature
ablation were used to investigate predictive performance
and model complexity.

Random Forest emerged as the optimised machine learning
candidate.

However, the enhanced logistic regression achieved
competitive predictive performance, greater transparency,
higher negative-review recall and substantially smaller
model size.

Paired uncertainty analysis did not establish statistically
significant predictive superiority.

The enhanced logistic regression is therefore recommended
on the combined grounds of predictive performance,
interpretability, operational usefulness and maintainability.

Future work should prioritise prospective validation,
local data acquisition, monitoring and responsible
stakeholder adoption.
""")


md("""
## Reproducibility and supporting source scripts

The experimental evidence presented in this notebook is
generated by the following project scripts:

- `scripts/13_machine_learning.py`
- `scripts/14_hyperparameter_optimization.py`
- `scripts/15_ml_calibration_ablation.py`
- `scripts/16_feature_timing_audit.py`
- `scripts/17_final_model_evaluation.py`
- `scripts/18_recommend_model.py`
- `scripts/prediction_utils.py`
- `app/prediction_engine.py`
- `tests/test_prediction_engine.py`

The original scripts contain the model fitting,
feature selection, optimisation, evaluation and
verification implementations.

The notebook presents their generated evidence without
retraining the frozen models.

A complete reproducibility workflow requires the source
scripts, permitted data access, documented environment
and execution instructions.
""")


code("""
print("=" * 65)
print("MILESTONE 3 FINAL INTEGRITY VERIFICATION")
print("=" * 65)

final_hashes = {
    name: checksum(MODELS / name)
    for name in protected_models
}

assert initial_hashes == final_hashes

for name in protected_models:
    print(name, "| INTEGRITY PASSED")

assert audit["audit_status"] == "PASS"

assert final_summary["same_test_observations"]

assert len(ablation) == 7

assert acceptance["status"].eq("PASS").all()

print()
print("Historical feature verification: PASSED")
print("Common holdout verification: PASSED")
print("Ablation evidence verification: PASSED")
print("Prediction engine verification: PASSED")
print("Frozen model integrity: PASSED")
print("Model retraining performed by notebook: NO")
print("Final test dataset loaded by notebook: NO")
print()
print("MILESTONE 3 EVIDENCE NOTEBOOK COMPLETE")
""")


md("""
### Final verification interpretation

The notebook confirms that the required experimental
evidence is available and that the protected model
artefacts remain unchanged during notebook execution.

Successful execution establishes computational consistency
of this evidence presentation.

It does not replace independent methodological review,
prospective validation or final examination assessment.
""")


nb["cells"] = cells

nb["metadata"] = {
    "kernelspec": {
        "display_name": "Python (DineSense)",
        "language": "python",
        "name": "dinesense"
    },
    "language_info": {
        "name": "python",
        "file_extension": ".py",
        "mimetype": "text/x-python"
    }
}

output = (
    NOTEBOOKS /
    "03_milestone3_machine_learning.ipynb"
)

nbf.write(nb, output)

markdown_count = sum(
    cell.cell_type == "markdown"
    for cell in cells
)

code_count = sum(
    cell.cell_type == "code"
    for cell in cells
)

print("=" * 65)
print("MILESTONE 3 NOTEBOOK CREATED")
print("=" * 65)
print("Location:", output)
print("Total cells:", len(cells))
print("Markdown cells:", markdown_count)
print("Code cells:", code_count)
print("Notebook ready for execution.")