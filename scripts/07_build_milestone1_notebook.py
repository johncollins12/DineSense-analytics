
"""
DineSense Analytics
Milestone 1 Notebook Builder

Creates a reproducible Jupyter notebook from
the existing research scripts.
"""

from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]

NOTEBOOK_DIR = ROOT / "notebooks"
NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)

nb = nbf.v4.new_notebook()

cells = []


def markdown(text):
    cells.append(
        nbf.v4.new_markdown_cell(text.strip())
    )


def code(text):
    cells.append(
        nbf.v4.new_code_cell(text.strip())
    )


def run_script(filename):
    code(f'%run "scripts/{filename}"')


markdown("""
# DineSense Analytics

## Milestone 1: Business Understanding,
Data Acquisition, Preparation and Exploration

**Course:** DSC8203 - Data Science Lifecycle

**Programme:** Master of Science in Data Science (MSDS)

**Institution:** Uganda Christian University

**Methodology:** CRISP-DM

**Random seed:** 42

### Research title

Predicting Negative Restaurant Customer Ratings
Using Historical Review Patterns, Review Mining
and Data-Driven Decision Support.

### Research problem

Aggregate restaurant ratings may conceal emerging
customer dissatisfaction and service inconsistency.

This study investigates whether historical review
patterns can predict subsequent negative ratings
and support restaurant operations management.

### Research scope

Selected restaurant markets in the United States
and Canada represented in the Yelp Academic Dataset.

The findings are not assumed to generalise
automatically to Uganda or other countries.

### Project selection and justification

The restaurant sector was selected because customer
ratings and textual reviews provide complementary
evidence about service quality and customer experience.

Aggregate ratings alone may conceal deteriorating
performance, inconsistent experiences and emerging
customer dissatisfaction.

Unlike a purely descriptive analysis of historical
ratings, this project investigates whether information
available before a subsequent review can support an
early warning of elevated negative-review risk.

The availability of timestamped structured ratings
and related textual feedback makes the problem
suitable for statistical modelling, machine learning,
natural language processing and decision support
within the CRISP-DM framework.

### Named stakeholder and business context

The intended stakeholder for DineSense Analytics
is the restaurant operations and customer experience
management team of Cafe Javas Ltd (CJ's), Uganda.

The project investigates how historical customer
ratings and textual feedback can support the early
identification of elevated negative-review risk.

The proposed decision-support system aims to assist
restaurant managers in prioritising investigations,
identifying recurring customer concerns and making
evidence-informed operational decisions.

The research uses secondary data obtained from the
Yelp Academic Dataset rather than proprietary
Cafe Javas customer records.

Consequently, Cafe Javas is identified as an intended
beneficiary and illustrative application context,
not a commissioning organisation or participating
research partner.

Local data collection, calibration and prospective
validation would be necessary before operational
deployment within Cafe Javas or other Ugandan
restaurants.

### Sustainable Development Goal alignment

The project aligns with Sustainable Development
Goal 8: Decent Work and Economic Growth.

Target 8.2 emphasises productivity through
technological advancement and innovation, while
Target 8.3 supports productive enterprise activities,
entrepreneurship and innovation [1].

DineSense Analytics demonstrates how predictive
analytics could support more informed allocation
of managerial attention and service improvement
resources within restaurant operations.

This represents potential alignment with SDG 8,
rather than demonstrated achievement of national
productivity or employment outcomes.

### Uganda National Development Plan alignment

Uganda's Fourth National Development Plan
(NDP IV), covering FY2025/26 to FY2029/30,
emphasises private-sector development, productivity,
innovation and digital transformation [2].

The project aligns particularly with the
Private Sector Development Programme through
its demonstration of data-driven business
decision support.

It also illustrates the potential application
of digital technologies to operational efficiency
within the hospitality sector.

These connections represent policy relevance
rather than evidence of realised economic impact.

The prototype has not been validated using
Ugandan restaurant data.

### Policy references

[1] United Nations, "Goal 8: Decent Work and
Economic Growth." [Online]. Available:
https://sdgs.un.org/goals/goal8.
Accessed: Dec. 6, 2026.

[2] National Planning Authority, Uganda,
Fourth National Development Plan (NDP IV),
FY2025/26-FY2029/30, 2025, ch. 10.
[Online]. Available:
https://www.npa.go.ug/wp-content/uploads/2025/06/Fourth-National-Development-Plan-NDPIV-1.pdf.
Accessed: Dec. 6, 2026.

### Research objectives

1. Acquire and prepare structured and textual data.
2. Investigate historical factors associated with
   negative customer ratings.
3. Develop and compare statistical and machine
   learning predictive models.
4. Identify recurring customer dissatisfaction themes.
5. Develop an academic decision-support application.

### Research hypotheses

H01: Historical average ratings have no association
with subsequent negative rating probability.

H11: Lower historical average ratings are associated
with greater subsequent negative rating probability.

H02: Historical negative review proportions have no
association with subsequent negative rating probability.

H12: Higher historical negative review proportions
are associated with greater subsequent negative
rating probability.

### Dependent variable

Negative review:

- 1 = rating of one or two stars.
- 0 = rating of three, four or five stars.

The second category is described as non-negative,
not necessarily satisfied.

### Independent variables

Historical rating averages, historical negative
review proportions, recent review patterns,
historical rating variability and prior review counts.
""")

code("""
from pathlib import Path
import os
import pandas as pd
from IPython.display import display, Image

root = Path.cwd()

if root.name == "notebooks":
    root = root.parent

os.chdir(root)

assert Path("scripts").exists()

print("Project directory verified.")
""")

markdown("""
## Activity 1: Business dataset profiling

### Method justification

Sequential JSON processing was selected instead
of loading the entire dataset into memory.

It permits efficient inspection of the population,
observed data types, geographical coverage and
missing attributes.
""")

run_script("01_profile_business.py")

markdown("""
### Output interpretation

The profiling identified 150,346 business records,
including 52,268 restaurant businesses.

No malformed JSON or invalid JSON objects were
encountered.

Missing operating hours and inconsistent city
spellings were identified.

### Stakeholder implication

The dataset supports analysis across multiple
restaurant markets, but geographical and
operational metadata require careful validation.
""")

markdown("""
## Activity 2: Review dataset profiling

### Method justification

Sequential processing and business identifier
matching were used to establish referential
integrity and identify restaurant reviews.

The complete population was profiled before
sampling to understand class imbalance and
temporal coverage.
""")

run_script("02_profile_reviews.py")

markdown("""
### Output interpretation

The dataset contains 6,990,280 reviews,
including 4,724,471 valid restaurant reviews.

Approximately 20.57 percent of restaurant
reviews were negative.

Review dates range from February 2005
to January 2022.

### Stakeholder implication

Negative reviews constitute a meaningful
minority of customer feedback.

Accuracy alone would be an inadequate
measure of a predictive warning system.
""")

markdown("""
## Activity 3: Reproducible data acquisition

### Method justification

Simple random sampling of restaurant businesses
was selected instead of independently sampling
individual reviews.

Retaining complete histories supports chronological
feature engineering and reduces disruption of
historical review sequences.

The random seed is fixed at 42.
""")

run_script("03_acquire_data.py")

markdown("""
### Output interpretation

The acquisition produced 53,640 structured
observations from 500 restaurants and a
separate corpus of 5,000 text documents.

The structured dataset contains ten variables.

The text corpus can be linked to structured
observations using pseudonymous review identifiers.

### Stakeholder implication

The sample supports both quantitative prediction
and qualitative investigation of customer feedback.

### Ethics and data governance

Direct customer identifiers and business names
are excluded from the research datasets.

Hashed identifiers are pseudonymous rather
than guaranteed anonymous.

Review text may still contain personal information.

Restricted datasets remain local and excluded
from Git version control.

Redistribution permissions must be resolved
before examination submission.
""")

markdown("""
## Activity 4: Data cleaning and feature engineering

### Method justification

Rule-based validation was selected to detect
invalid identifiers, dates, ratings and counts.

Historical features use shifted review sequences
to exclude current and future outcome information.

A minimum history of five reviews permits
consistent calculation of recent review statistics.

Ambiguous same-timestamp reviews are excluded
to prevent unsupported chronological ordering.
""")

run_script("04_prepare_data.py")

markdown("""
### Output interpretation

The cleaned dataset contains 51,138 observations
from 487 restaurants.

Two ambiguous timestamp observations and
2,500 insufficient-history observations
were excluded.

Approximately 95.34 percent of the original
structured observations were retained.

No missing candidate predictor values remain.

### Stakeholder implication

The model is intended for restaurants with
sufficient historical customer feedback.

Its applicability to newly established
restaurants is limited.
""")

markdown("""
## Activity 5: Chronological partitioning

### Method justification

Chronological splitting was selected instead
of ordinary random splitting because reviews
have a temporal structure.

The final test set is reserved for common
evaluation of statistical and ML models.

Historical features are updated sequentially
using previously observed ratings.
""")

run_script("05_split_data.py")

markdown("""
### Output interpretation

Training: 35,796 observations.

Validation: 7,671 observations.

Testing: 7,671 observations.

The partitions are chronologically ordered
and contain no overlapping review identifiers.

### Stakeholder implication

The evaluation is designed to approximate
prospective use of the warning system.

Repeated restaurants and previously unseen
restaurants require additional evaluation.
""")

markdown("""
## Activity 6: Exploratory data analysis

### Method justification

Histograms, descriptive statistics and Q-Q plots
were used to investigate feature distributions.

Pearson and Spearman correlations were compared
to examine linear and monotonic associations.

Variance inflation factors were calculated to
investigate multicollinearity.

Restaurant-level aggregation was used for
preliminary hypothesis testing.

EDA is restricted to training observations.
""")

run_script("06_exploratory_analysis.py")

markdown("""
## Distribution and normality interpretation

Historical negative review proportions
are right-skewed, whereas historical average
ratings are left-skewed.

The log-transformed prior review count is
approximately symmetric.

Shapiro-Wilk tests indicate departures
from normality under conventional assumptions.

Repeated observations and large sample sizes
limit direct interpretation of normality p-values.

Logistic regression does not require
normally distributed predictors.
""")

code("""
display(Image(filename=
    "reports/figures/eda/02_feature_distributions.png"))

display(Image(filename=
    "reports/figures/eda/03_qq_plots.png"))
""")

markdown("""
## Count variable interpretation

Count variables exhibit variance greater
than their means.

Useful, funny and cool vote counts also
contain substantial proportions of zeros.

These findings would motivate investigation
of negative binomial or zero-inflated models
if counts were the prediction outcome.

The actual outcome is binary, supporting
the selection of logistic regression.

Vote counts are not predictive features
because they may accumulate after review publication.
""")

code("""
display(Image(filename=
    "reports/figures/eda/04_count_distributions.png"))
""")

markdown("""
## Correlation and multicollinearity

Historical average rating has a negative
Spearman correlation of approximately -0.304
with the negative review outcome.

Historical negative review proportion has
a positive correlation of approximately 0.301.

Both variables have VIF values exceeding ten.

Alternative regression specifications are
therefore required to reduce multicollinearity.

Rating trend is an exact linear combination
of historical and recent average ratings.

It must not be included alongside both
components in an unregularised regression.
""")

code("""
display(Image(filename=
    "reports/figures/eda/05_correlation_matrix.png"))
""")

markdown("""
## Outlier investigation

IQR-based analysis identified unusual but
potentially valid historical review patterns.

These observations are retained because
extreme dissatisfaction may be particularly
important to restaurant managers.

Statistical unusualness alone is not sufficient
evidence that an observation is erroneous.
""")

code("""
display(Image(filename=
    "reports/figures/eda/06_outlier_boxplots.png"))
""")

markdown("""
## Preliminary hypothesis testing

Across 296 eligible restaurants, Pearson
and Spearman tests agree on the direction
of both exploratory associations.

Historical mean rating is negatively associated
with observed negative review prevalence.

Historical negative review proportion is
positively associated with observed prevalence.

All reported p-values are below 0.001.

The exploratory null hypotheses are rejected
under the test assumptions.

However, overlapping historical and outcome
periods within restaurant aggregates limit
prospective interpretation.

Cluster-aware regression and chronological
evaluation are required for stronger evidence.
""")

code("""
display(pd.read_csv(
    "reports/results/eda_hypothesis_tests.csv"
))
""")

markdown("""
## Temporal and stakeholder insights

1. Low historical ratings identify a group
   with substantially greater negative prevalence.

2. Recent negative feedback provides a
   potential early warning indicator.

3. Greater historical rating variability
   suggests a need to investigate consistency.

4. Changing annual negative review prevalence
   supports continuous monitoring.

5. High-rated restaurants still receive
   negative feedback and require quality assurance.

These findings are associations and do not
establish causal relationships.
""")

code("""
display(Image(filename=
    "reports/figures/eda/07_annual_negative_trend.png"))

display(Image(filename=
    "reports/figures/eda/08_historical_rating_risk.png"))
""")

markdown("""
## Milestone 1 conclusion

A reproducible structured and textual research
dataset has been established.

Data preparation retained 51,138 modelling
observations with eight candidate predictors.

The exploratory findings support investigating
historical customer feedback as a predictor
of subsequent negative ratings.

The next milestone will develop a statistical
baseline and logistic regression specifications,
including interaction effects, cluster-aware
inference, diagnostic testing and sensitivity analysis.

### Outstanding documentation

- Resolve dataset redistribution permissions.
- Complete IEEE references.
- Apply official access-number filenames.
""")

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

output = (
    NOTEBOOK_DIR / "01_milestone1_data_understanding.ipynb"
)

nbf.write(nb, output)

print("Notebook created:", output)
print("Total notebook cells:", len(cells))
print("NOTEBOOK BUILD COMPLETE")
