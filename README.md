# DineSense Analytics

## Predicting Negative Restaurant Customer Ratings Using Historical Review Patterns, Review Mining and Data-Driven Decision Support

**Institution:** Uganda Christian University  
**Programme:** Master of Science in Data Science (MSDS)  
**Course:** DSC8203 — Data Science Lifecycle  
**Semester:** Advent 2026  
**Research methodology:** CRISP-DM

**Group members:**
- WESONGA JOHN COLLINS
- OJORU LINDWAY SCOVIA

## 1. Project overview

DineSense Analytics is an academic decision-support prototype that estimates the probability of a subsequent negative restaurant review using historical rating patterns. It combines statistical modelling, machine learning, exploratory natural language processing and an interactive Streamlit dashboard.

Café Javas Ltd, Uganda, is an illustrative intended stakeholder for restaurant operations and customer experience management. The research was not commissioned by the organisation, and the model has not been validated on Ugandan restaurant data.

The project conceptually supports SDG 8, particularly targets 8.2 and 8.3, and Uganda's Fourth National Development Plan (FY2025/26–2029/30) through innovation and business productivity.

## 2. Research objectives

- Acquire and prepare reproducible structured and textual review datasets.
- Investigate associations between historical rating patterns and subsequent negative reviews.
- Compare statistical and machine learning approaches on a common chronological holdout.
- Identify exploratory customer feedback themes using NLP.
- Develop an interpretable decision-support dashboard and responsible monitoring recommendations.

The binary target is 1 for a one- or two-star review and 0 for a three- to five-star review. The latter category is non-negative, not necessarily satisfied. The research hypotheses concern lower historical mean ratings and higher historical negative-review proportions being associated with greater subsequent negative-review risk.

## 3. Data source and preparation

Source: [Yelp Dataset](https://www.yelp.com/dataset). Local archive and Git records document acquisition activity on 5–6 December 2026; the precise download timestamp is not independently established. Sampled reviews span April 2005 to January 2022.

| Item | Count |
|---|---:|
| Original business records | 150,346 |
| Profiled restaurant records | 52,268 |
| Eligible restaurants | 52,267 |
| Original reviews profiled | 6,990,280 |
| Sampled restaurants | 500 |
| Structured observations | 53,640 |
| Structured source variables | 10 |
| Text documents | 5,000 |
| Clean modelling observations | 51,138 |
| Clean dataset variables | 23 |
| Training observations | 35,796 |
| Validation observations | 7,671 |
| Final test observations | 7,671 |

One restaurant with region code `XMS` was excluded under the supported-region eligibility check. Restaurant sampling uses seed 42. Historical features exclude the current and future reviews; ambiguous timestamps and observations with fewer than five prior ratings are excluded. Chronological partitioning (70/15/15) supports evaluation of subsequent-review predictions. Repeated restaurants are handled through temporal evaluation and cluster-aware statistical inference; this is not exclusively an unseen-restaurant evaluation.

Candidate predictors include log prior review count, historical mean rating, historical negative rate, recent mean rating, recent negative rate, previous rating, historical rating standard deviation and rating trend. Post-publication vote counts are excluded from prediction.

## 4. Main findings

The recommended model is enhanced logistic regression (M5), selected for its observed performance, interpretability, compact size and operational maintainability.

| Final holdout metric | Baseline | Random Forest | Enhanced logistic regression |
|---|---:|---:|---:|
| ROC-AUC | 0.5000 | 0.7614 | 0.7627 |
| F1-score | 0.0000 | 0.4986 | 0.5062 |
| Recall | 0.0000 | 0.5358 | 0.5766 |
| Log loss | 0.5301 | 0.4443 | 0.4436 |

The recommended model achieved a 16.33% log loss reduction relative to baseline and uses an alert threshold of 0.23. Statistical superiority over Random Forest was not established. The threshold and illustrative operational costs are research assumptions, not validated commercial policies.

Exploratory NLP identified nine feedback themes using TF-IDF, dimensionality reduction and K-means clustering. The analysis linked 4,024 text documents to structured observations. Service-delay themes warrant investigation, but weak cluster separation and restaurant concentration limit interpretation. Text themes complement predictions indirectly rather than introducing current-review text into the historical prediction model.

## 5. Project structure

```text
dinesense-analytics/
├── app.py
├── app/                       # Prediction engine
├── data/                      # Restricted local datasets
├── docs/                      # Project documentation
├── models/                    # Restricted local model artifacts
├── notebooks/                 # Four academic milestone notebooks
├── presentation/              # Examination slides
├── reports/                   # Report, results and figures
├── scripts/                   # Reproducible analytical workflow
├── tests/                     # Standalone automated tests
├── requirements.txt
├── PROGRESS.md
└── README.md
```

Some directories and artifacts are intentionally excluded from Git. Their presence in the local research workspace does not imply permission to distribute them.

## 6. Environment and installation

The verified research environment uses Windows, Python 3.13.14 and the pinned dependencies in `requirements.txt`, including pandas 3.1.2, NumPy 2.5.5, scikit-learn 1.9.1, statsmodels 0.15.0, NLTK 3.10.4, Streamlit 1.68.0 and Jupyter.

From the project root in PowerShell, for a new environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

Use the existing environment if it is already configured. The pinned Windows environment is the reference configuration; other platforms have not been independently tested. NLP execution may require the NLTK resources specified by the preprocessing script.

## 7. Reproducibility workflow

Obtain the Yelp dataset independently under applicable terms and place the business and review JSON files under `data/raw/yelp/`. Do not obtain restricted files from an unauthorised repository.

The numbered scripts document the following workflow:

| Scripts | Purpose |
|---|---|
| 01–06 | Profiling, acquisition, preparation, chronological splitting and EDA |
| 07 | Milestone 1 notebook builder |
| 08–12 | Baseline, logistic regression, diagnostics, sensitivity and statistical finalisation |
| 13–16 | Machine learning, optimisation, calibration, ablation and feature timing audit |
| 17–18 | Common final evaluation and model recommendation |
| 19–21 | NLP preprocessing, clustering and integration |
| 22–24 | Milestones 2–4 notebook builders |

Run individual scripts from the project root with `python scripts/<script_filename>.py`, following the numbered analytical workflow and each script's prerequisites. The notebook builders assemble academic notebooks; execution is a separate step. Regenerating notebooks or rerunning modelling scripts may overwrite existing outputs. Use a separate reproduction workspace rather than altering frozen examination artifacts. The common final holdout must not be used for tuning or feature selection.

Local notebooks:

- `notebooks/01_milestone1_data_understanding.ipynb`
- `notebooks/02_milestone2_statistical_modelling.ipynb`
- `notebooks/03_milestone3_machine_learning.ipynb`
- `notebooks/04_milestone4_nlp_dashboard.ipynb`

## 8. Dashboard and tests

With the required authorised local model and analytical artifacts available, launch:

```powershell
python -m streamlit run app.py
```

The dashboard supports historical rating input, risk prediction, coefficient-based explanations, customer feedback intelligence, performance review and governance guidance. It requires at least five prior ratings. Predictions are decision-support estimates, not guarantees.

Run the standalone tests from the project root:

```powershell
python tests/test_prediction_engine.py
python tests/test_dashboard.py
```

The recorded technical audit verified five reference prediction scenarios, 13 dashboard integration tests and 97 saved executed notebook code cells with no recorded errors. The fourth notebook was freshly executed during the audit; the first three were checked for saved execution outputs. The frozen recommended model was unchanged during testing.

## 9. Ethics, licensing and limitations

The Yelp dataset is subject to its applicable user agreement. This repository does not grant rights to redistribute Yelp records, review text, derived datasets or trained artifacts. Public release of research outputs and examination sharing must be checked against the applicable terms and permissions. Permission status remains unresolved. Do not publish restricted data, identifiable review content, credentials or private local paths. Pseudonymisation reduces direct identification risk but does not guarantee anonymity.

The data are historical, observational and platform-selected, primarily from US and Canadian markets. Associations are not causal evidence. The model is an academic prototype and requires prospective local validation, appropriate permissions and human oversight before operational adoption. Monitor data quality, drift, calibration, recall and alert frequency; investigate deterioration before retraining or replacing the model.

## 10. Contributors

- Group member 1: [Name and access number — complete before submission]
- Group member 2: [Name and access number — complete before submission]

Individual contribution records should reflect actual work and be supported by project evidence. Do not infer equal technical contributions solely from group membership.

## 11. Selected references

- Chapman et al., *CRISP-DM 1.0: Step-by-step data mining guide*, 2000.
- Yelp Inc., *Yelp Dataset Documentation & Terms*, 7 July 2023; applicable accepted agreement to be confirmed.
- United Nations, [Sustainable Development Goal 8](https://sdgs.un.org/goals/goal8).
- National Planning Authority, Uganda, *Fourth National Development Plan*, FY2025/26–2029/30.
- Hosmer, Lemeshow and Sturdivant, *Applied Logistic Regression*, 3rd ed., Wiley, 2013.
- Breiman, “Random Forests,” *Machine Learning*, vol. 45, pp. 5–32, 2001. https://doi.org/10.1023/A:1010933404324
- Rousseeuw, “Silhouettes: A graphical aid to the interpretation and validation of cluster analysis,” 1987. https://doi.org/10.1016/0377-0427(87)90125-7

See the final examination report for the fuller research discussion and bibliography.
