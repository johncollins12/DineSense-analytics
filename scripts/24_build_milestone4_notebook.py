from pathlib import Path
import nbformat as nbf
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"

NOTEBOOKS.mkdir(exist_ok=True)

OUTPUT = NOTEBOOKS / "04_milestone4_nlp_dashboard.ipynb"

nb = nbf.v4.new_notebook()
cells = []


def md(content):
    cells.append(
        nbf.v4.new_markdown_cell(
            dedent(content).strip()
        )
    )


def code(content):
    cells.append(
        nbf.v4.new_code_cell(
            dedent(content).strip()
        )
    )


def figure(folder, filename, interpretation):

    code(f"""
    show_figure(
        "{folder}",
        "{filename}"
    )
    """)

    md(interpretation)


# ============================================================
# TITLE AND INTRODUCTION
# ============================================================

md("""
# DineSense Analytics

## Milestone 4: Natural Language Processing and Decision Support

### Predicting Negative Restaurant Customer Ratings Using
### Historical Review Patterns, Review Mining and Data-Driven
### Decision Support

**Institution:** Uganda Christian University

**Programme:** Master of Science in Data Science and Analytics

**Course:** DSC8203 - Data Science Lifecycle

**Framework:** CRISP-DM

---

## Purpose

This notebook documents the natural language processing,
customer feedback analysis, integration of structured and
unstructured information, interactive dashboard deployment,
and stakeholder recommendations developed for DineSense Analytics.

The project defines a negative review as a rating of one or
two stars. Ratings of three, four and five stars constitute
the non-negative class.

The predictive model estimates the probability that the
next customer review will be negative using previously
observed ratings.

Text analytics provides complementary evidence concerning
recurring customer feedback themes.

The two analytical components are integrated indirectly
through a decision-support dashboard rather than by using
the text of the review being predicted as an input feature.
""")


md("""
## 1. Examination Coverage

This notebook addresses the following Milestone 4 activities:

1. Text preprocessing and representation.
2. Unsupervised text clustering and evaluation.
3. Integration of textual and structured analytical findings.
4. Interactive Streamlit decision-support dashboard.
5. Stakeholder recommendations, monitoring and ethical governance.

The notebook reproduces and verifies previously generated
analytical evidence. The original computational implementations
are maintained in the corresponding Python source scripts.

It does not retrain the predictive models or reopen the
final structured test partition.
""")


# ============================================================
# ENVIRONMENT
# ============================================================

md("""
## 2. Reproducible Environment

The analytical evidence is loaded from the project directory.

Relative paths are used to improve portability across
computers and operating systems.

SHA-256 fingerprints are recorded before analysis to verify
that the frozen predictive model artefacts remain unchanged.
""")


code("""
from pathlib import Path
import hashlib
import json
import sys

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from scipy.sparse import load_npz
from IPython.display import display, Image

ROOT = Path.cwd().resolve()

if ROOT.name == "notebooks":
    ROOT = ROOT.parent

RESULTS = ROOT / "reports" / "results"
FIGURES = ROOT / "reports" / "figures"
MODELS = ROOT / "models"
DATA = ROOT / "data" / "processed"

pd.set_option("display.max_columns", None)
pd.set_option("display.max_colwidth", 120)

def read_csv(filename):
    return pd.read_csv(RESULTS / filename)

def read_json(filename):
    with open(
        RESULTS / filename,
        encoding="utf-8"
    ) as file:
        return json.load(file)

def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

def show_figure(folder, filename):

    path = FIGURES / folder / filename

    assert path.exists(), f"Missing figure: {path}"

    display(
        Image(
            filename=str(path),
            width=950
        )
    )

protected_models = [
    "dinesense_Stat_model.pkl",
    "dinesense_ML_model.pkl",
    "dinesense_recommended_model.pkl"
]

initial_hashes = {
    name: sha256(MODELS / name)
    for name in protected_models
}

print("Python version:", sys.version.split()[0])
print("Pandas version:", pd.__version__)
print("NumPy version:", np.__version__)

print("Protected predictive models:",
      len(initial_hashes))

print("Environment initialization: PASSED")
""")


md("""
### Interpretation

Recording the initial model fingerprints supports
reproducibility and protects the integrity of the final
predictive artefacts.

The notebook is deliberately separated from model training
to prevent unintended changes following final holdout
evaluation.
""")


# ============================================================
# Q1: TEXT PREPROCESSING
# ============================================================

md("""
# 3. Text Preprocessing and Representation

## 3.1 Corpus selection and temporal restrictions

The original text corpus consisted of 5,000 sampled
restaurant reviews.

Only documents within the development period were retained.
The development cutoff was 15 February 2020 at 22:40:54.

This restriction prevents final holdout feedback from
influencing the discovery and interpretation of customer
experience themes.

**Source implementation:** scripts/19_nlp_preprocessing.py
""")


code("""
preprocessing = read_json(
    "nlp_preprocessing_summary.json"
)

corpus = read_csv(
    "nlp_corpus_statistics.csv"
)

display(pd.DataFrame({
    "Activity": [
        "Original documents",
        "Invalid documents",
        "Duplicate documents",
        "Later documents excluded",
        "Empty documents removed",
        "Final documents",
        "Restaurants represented",
        "Negative documents"
    ],
    "Count": [
        preprocessing["original_documents"],
        preprocessing["invalid_documents"],
        preprocessing["duplicate_documents"],
        preprocessing["later_documents_excluded"],
        preprocessing["empty_documents_removed"],
        preprocessing["final_documents"],
        preprocessing["unique_restaurants"],
        preprocessing["negative_documents"]
    ]
}))

assert preprocessing["final_documents"] == 4256
assert preprocessing["final_holdout_text_used"] is False

print(
    "Negative-review prevalence:",
    f'{preprocessing["negative_prevalence"]:.2%}'
)

print("Temporal restriction: VERIFIED")
""")


md("""
### Methodological justification and interpretation

Of the original 5,000 documents, 743 occurred after the
development cutoff and were excluded. One document became
empty following preprocessing.

The resulting corpus contained 4,256 documents representing
416 restaurants, including 781 negative reviews.

The negative-review prevalence was approximately 18.35%.

The retained corpus exceeds the examination requirement
of at least 300 text documents.

However, the sampled corpus is not a representative survey
of every restaurant customer. Platform participation,
restaurant selection and voluntary reviewing behaviour
may influence the observed distributions.

The stakeholder should interpret the results as evidence
from the sampled historical review population rather than
universal customer behaviour.
""")


md("""
## 3.2 Text cleaning and tokenisation

The preprocessing pipeline addresses unnecessary textual
variation and prepares the reviews for numerical analysis.

The implemented workflow includes:

- Text normalisation and lowercasing.
- Pattern-based filtering of potentially identifying content.
- Tokenisation.
- Stopword removal.
- Preservation of important negation words.
- Lemmatization.
- Removal of empty processed documents.

Tokenisation divides textual content into analysable units.

Stopword removal reduces frequent grammatical terms that
may contribute limited information to thematic discovery.

Negations are deliberately retained because they can
substantially alter the meaning of customer feedback.
""")


code("""
negations = preprocessing["negations_preserved"]

display(pd.DataFrame({
    "Preserved negation": negations
}))

examples = pd.DataFrame({
    "Illustrative customer statement": [
        "The food was good",
        "The food was not good",
        "I would recommend this restaurant",
        "I would never recommend this restaurant",
        "The order arrived without delay"
    ],
    "Important semantic distinction": [
        "Positive food description",
        "Negated positive description",
        "Recommendation",
        "Negated recommendation",
        "Absence of delay"
    ]
})

display(examples)

assert "not" in negations
assert "never" in negations
assert "no" in negations

assert preprocessing["negation_tests_passed"]

print("Negation preservation tests: PASSED")

print(
    "Documents containing negation:",
    preprocessing["documents_containing_negation"]
)
""")


md("""
### Interpretation

The illustrative statements demonstrate why indiscriminate
stopword removal can distort customer feedback.

The original preprocessing tests confirmed that important
negation terms were preserved.

A total of 2,797 documents contained preserved negation
terms. This supports the decision to retain them.

Nevertheless, negation preservation alone cannot fully
resolve sarcasm, complex linguistic context or the scope
of a negative expression.
""")


md("""
## 3.3 Lemmatization rather than stemming

Lemmatization was selected because it attempts to reduce
inflected words to meaningful dictionary forms.

Stemming is computationally inexpensive but can produce
truncated word forms that are difficult for restaurant
managers to interpret.

Since the final objective includes human interpretation
of customer feedback themes, readable vocabulary is
particularly valuable.

Lemmatization is not assumed to be universally superior.
Its usefulness depends on language, grammatical context
and the quality of the linguistic resources employed.
""")


code("""
word_statistics = pd.DataFrame({
    "Measure": [
        "Original word count",
        "Processed word count",
        "Word reduction percentage",
        "Documents containing negation"
    ],
    "Value": [
        preprocessing["original_word_count"],
        preprocessing["processed_word_count"],
        preprocessing["word_reduction_percentage"],
        preprocessing["documents_containing_negation"]
    ]
})

display(word_statistics)

display(corpus)

assert preprocessing["lemmatization_used"]
""")


md("""
### Interpretation

The original corpus contained 446,635 words, while the
processed corpus contained 230,585 words.

The preprocessing procedure therefore reduced the word
count by approximately 48.37%.

This reduction improves computational efficiency and
reduces vocabulary noise, although useful contextual
information may also be lost.

Negative reviews contained approximately 121.86 original
words on average, compared with 101.14 words among
non-negative reviews.

This descriptive difference suggests that negative
reviewers may provide more detailed accounts of their
experiences. It does not establish a causal relationship
between review length and dissatisfaction.

Current review length is not used to predict that same
review's rating because it would not be available before
the review was submitted.
""")


figure(
    "nlp",
    "01_document_length_comparison.png",
    """
    ### Document length interpretation

    The figure compares the distributions of document
    length across the negative and non-negative classes.

    Differences in review length provide contextual
    information about reviewing behaviour, but substantial
    overlap is expected.

    Managers should not classify a complaint as important
    solely because it contains more words.
    """
)


# ============================================================
# TEXT REPRESENTATION
# ============================================================

md("""
## 3.4 Bag-of-Words representation

Bag-of-Words represents a document through the frequencies
of vocabulary terms.

For a document d and term t, the corresponding feature
records the occurrence count of that term.

The representation is transparent and provides an
interpretable baseline for understanding commonly
occurring words.

Its main limitation is that frequent but relatively
uninformative terms can dominate the representation.
""")


code("""
bow = load_npz(
    DATA / "dinesense_bow_matrix.npz"
)

bow_terms = read_csv(
    "nlp_top_bow_terms.csv"
)

print("Bag-of-Words shape:", bow.shape)
print("Nonzero values:", bow.nnz)

display(bow_terms.head(15))

assert bow.shape == (4256, 5000)
""")


md("""
### Interpretation

The Bag-of-Words matrix contains 4,256 documents and
5,000 vocabulary features.

Frequently occurring terms include food, place, order,
service and the preserved negation word not.

These terms reflect the general subject matter of
restaurant customer feedback.

Frequency alone does not establish whether a word
distinguishes a specific customer experience theme.
""")


figure(
    "nlp",
    "02_top_bow_terms.png",
    """
    ### Stakeholder deduction

    Frequent references to food, orders and service
    demonstrate the relevance of these operational areas
    to customer feedback.

    More detailed thematic analysis is necessary before
    specific operational interventions can be recommended.
    """
)


md(r"""
## 3.5 TF-IDF representation

Term Frequency-Inverse Document Frequency assigns greater
importance to terms that are informative within individual
documents relative to the wider corpus.

A common smoothed formulation is:

$$
IDF(t)=\log\left(\frac{1+N}{1+DF(t)}\right)+1
$$

where:

- N represents the number of documents.
- DF(t) represents the number of documents containing t.

Term frequency is combined with inverse document
frequency to construct the TF-IDF representation.

The implemented vectorisation uses:

- A maximum vocabulary of 5,000 features.
- A minimum document frequency of five.
- A maximum document frequency of 90%.
- Unigrams and bigrams.

Bigrams preserve limited local word context, including
potentially useful combinations involving negation.

TF-IDF is selected for clustering because it reduces
the dominance of widely occurring vocabulary while
retaining interpretable textual features.
""")


code("""
tfidf = load_npz(
    DATA / "dinesense_tfidf_matrix.npz"
)

tfidf_terms = read_csv(
    "nlp_top_tfidf_terms.csv"
)

representation = read_csv(
    "nlp_representation_comparison.csv"
)

display(representation)
display(tfidf_terms.head(15))

sparsity = 100 * (
    1 - tfidf.nnz /
    (tfidf.shape[0] * tfidf.shape[1])
)

print("TF-IDF matrix:", tfidf.shape)
print("Sparsity:", round(sparsity, 4), "%")

assert tfidf.shape == (4256, 5000)
assert tfidf.nnz == 214152
""")


md("""
### Interpretation

Both numerical representations contain 214,152 nonzero
values and approximately 98.99% sparsity.

Sparse storage is therefore preferable to dense matrix
storage because most vocabulary terms do not occur in
most individual reviews.

Bag-of-Words and TF-IDF have the same dimensions and
nonzero structure in this implementation, but their
numerical weights differ.

TF-IDF provides a more suitable basis for identifying
distinctive vocabulary patterns than raw frequency alone.

The representation remains limited in its ability to
capture long-range semantic context and linguistic nuance.
""")


figure(
    "nlp",
    "03_top_tfidf_terms.png",
    """
    ### Stakeholder deduction

    TF-IDF supports the discovery of meaningful customer
    feedback patterns without requiring managers to read
    thousands of individual reviews.

    The resulting vocabulary should still be interpreted
    alongside domain knowledge and operational evidence.
    """
)


# ============================================================
# Q2: CLUSTERING
# ============================================================

md("""
# 4. Unsupervised Customer Feedback Clustering

## 4.1 Choice of analytical approach

Unsupervised clustering was selected instead of supervised
sentiment classification because the project already
contains a structured binary risk prediction model.

The objective of the text component is to discover
recurring customer experience themes rather than construct
a second model that predicts the same rating outcome.

K-means was selected because it provides a scalable,
reproducible clustering baseline and permits interpretation
through cluster-specific vocabulary.

Alternative approaches include hierarchical clustering,
density-based clustering and contextual embedding methods.

Hierarchical clustering can become computationally
expensive for larger document collections. Density-based
methods may struggle with sparse, high-dimensional text
representations. Contextual embeddings could improve
semantic representation but would introduce additional
computational and validation requirements.

K-means nevertheless assumes a geometry that may not
adequately represent overlapping natural-language themes.

**Source implementation:** scripts/20_nlp_clustering.py
""")


md("""
## 4.2 Dimensionality reduction

Truncated Singular Value Decomposition was evaluated
as an alternative to clustering directly in the original
TF-IDF feature space.

Unlike conventional mean-centred PCA, Truncated SVD
can operate efficiently on sparse text matrices.

The original 5,000-dimensional representation was reduced
to 100 components.

This transformation attempts to capture broader patterns
of term co-occurrence while reducing dimensionality.
""")


code("""
clustering = read_json(
    "nlp_clustering_summary.json"
)

display(pd.DataFrame({
    "Measure": [
        "Original dimensions",
        "SVD dimensions",
        "Explained variance",
        "Configurations evaluated"
    ],
    "Value": [
        clustering["original_dimensions"],
        clustering["svd_dimensions"],
        clustering["svd_explained_variance"],
        clustering["configurations_evaluated"]
    ]
}))
""")


md("""
### Interpretation

The 100 SVD components explain approximately 19.10%
of the original feature variance.

Although dimensionality is substantially reduced,
considerable information remains outside the retained
representation.

Consequently, dimensionality reduction cannot be
assumed to preserve every meaningful customer concern.

Its suitability must be assessed alongside clustering
quality, stability and semantic interpretability.
""")


md(r"""
## 4.3 Selection of the number of clusters

The K-means objective minimises within-cluster squared
distances:

$$
J=\sum_{i=1}^{N}\left\|x_i-\mu_{c_i}\right\|^2
$$

where x_i represents a document vector and mu represents
its assigned cluster centroid.

Eighteen configurations were evaluated by considering
two representations and cluster counts from two to ten.

Selection considered:

- Silhouette separation.
- Cluster size.
- Stability across repeated runs.
- Potential stakeholder interpretability.

A common TF-IDF evaluation space was used to support
comparison across the different fitted representations.
""")


code("""
comparison = read_csv(
    "nlp_cluster_comparison.csv"
)

display(comparison)

assert len(comparison) == 18

selected = comparison[
    (comparison["representation"] == "SVD_TFIDF")
    & (comparison["clusters"] == 9)
]

display(selected)

assert len(selected) == 1
""")


md("""
### Interpretation

The selected solution uses nine clusters fitted to
the SVD-reduced TF-IDF representation.

Its common-space silhouette score is approximately
0.008187.

The ten-cluster SVD configuration produced a slightly
higher silhouette score, but its smallest cluster
contained only 72 documents.

The selected nine-cluster solution retained a minimum
cluster size of 178 documents.

The two-cluster direct TF-IDF solution provides a simpler
and more stable alternative but offers less thematic
detail.

The nine-cluster configuration represents a pragmatic
balance between stability, cluster size and operational
interpretability rather than a clearly optimal or
strongly separated natural partition.
""")


figure(
    "clustering",
    "01_cluster_selection.png",
    """
    ### Interpretation of cluster selection

    The clustering evaluation illustrates the trade-off
    between increasing the number of clusters and
    maintaining meaningful group sizes.

    The very low common-space silhouette scores indicate
    substantial overlap among customer feedback themes.

    The selected clusters should be treated as exploratory
    thematic summaries rather than definitive categories.
    """
)


md("""
## 4.4 Cluster stability

The Adjusted Rand Index evaluates agreement between
alternative cluster assignments while correcting for
agreement expected by chance.

Stability analysis is important because K-means can
produce different solutions under different initialisations.
""")


code("""
stability = read_csv(
    "nlp_cluster_stability.csv"
)

display(stability)

print(
    "Selected mean Adjusted Rand Index:",
    clustering["mean_adjusted_rand_index"]
)
""")


md("""
### Interpretation

The selected nine-cluster SVD solution achieved a mean
Adjusted Rand Index of approximately 0.6031.

This indicates moderate agreement across repeated
clustering runs.

The direct TF-IDF two-cluster solution achieved a higher
mean Adjusted Rand Index of approximately 0.8472.

The nine-cluster solution was retained because it offers
more detailed operational themes while maintaining
acceptable stability for exploratory interpretation.

The result does not establish that the same nine themes
would necessarily emerge in another restaurant population.
""")


figure(
    "clustering",
    "05_cluster_stability.png",
    """
    ### Stakeholder deduction

    The stability comparison provides evidence concerning
    the repeatability of the discovered themes.

    Managers should use the themes as investigation
    categories rather than permanent customer classifications.
    """
)


figure(
    "clustering",
    "02_cluster_visualization.png",
    """
    ### Cluster visualisation interpretation

    The low-dimensional visualisation provides a
    qualitative view of the fitted document groups.

    Overlap between clusters is consistent with the
    very weak silhouette separation.

    The visualisation is not independent proof that the
    clusters represent distinct customer populations.
    """
)


# ============================================================
# CLUSTER INTERPRETATION
# ============================================================

md("""
## 4.5 Cluster composition and customer feedback themes

The fitted clusters were interpreted using distinctive
vocabulary and domain-relevant semantic patterns.

Theme labels are human interpretations of the numerical
clustering results.

The confidence labels describe qualitative confidence in
the interpretation of the vocabulary. They are not
statistical probabilities or confidence intervals.
""")


code("""
clusters = read_csv(
    "nlp_cluster_summary.csv"
)

themes = read_csv(
    "nlp_interpreted_themes.csv"
)

display(themes[[
    "cluster",
    "theme",
    "evidence",
    "confidence",
    "documents",
    "restaurants",
    "negative_rate"
]])

assert len(themes) == 9
assert clusters["documents"].sum() == 4256
assert clusters["negative_documents"].sum() == 781
""")


md("""
### Interpretation

The nine clusters include themes concerning service
delays, complaint handling, food quality, cuisine-specific
experiences, beverages and positive service.

The clusters combine operational, cuisine-related and
evaluative vocabulary.

This mixed structure is a limitation of unsupervised
clustering because the algorithm does not explicitly
separate sentiment, cuisine and service dimensions.

Nevertheless, the thematic summaries provide a useful
starting point for management investigation.
""")


figure(
    "clustering",
    "03_cluster_sizes.png",
    """
    ### Cluster size interpretation

    The largest cluster represents general food and menu
    experiences, containing 1,135 documents.

    The smallest cluster contains 178 documents.

    Unequal cluster sizes reflect the relative frequency
    of vocabulary patterns within the sampled corpus.
    """
)


figure(
    "clustering",
    "04_cluster_negative_rates.png",
    """
    ### Negative-review prevalence by cluster

    Service delays and complaint handling exhibit the
    highest observed negative-review prevalence.

    Positive service and dining experiences exhibit
    substantially lower negative-review prevalence.

    These differences describe observed associations.
    They do not establish that membership in a textual
    cluster causes a negative customer rating.
    """
)


md("""
## 4.6 Association between clusters and ratings

An exploratory chi-square analysis was used to assess
the association between cluster membership and the
binary rating outcome.

Cramer's V provides a descriptive measure of association
strength.

Because reviews are nested within restaurants, ordinary
chi-square inference does not fully account for
dependence among observations.
""")


code("""
association = clustering[
    "cluster_rating_association"
]

display(pd.DataFrame(
    association.items(),
    columns=["Measure", "Value"]
))
""")


md("""
### Interpretation

The chi-square statistic was approximately 1,127.42,
with eight degrees of freedom.

Cramer's V was approximately 0.515, indicating a
substantial descriptive association between cluster
membership and the observed rating outcome.

The conventional p-value should not be treated as
definitive inferential evidence because repeated reviews
within restaurants violate the simple independence
assumption.

Restaurant-level bootstrap analysis is therefore used
to provide more informative uncertainty estimates for
the theme-specific prevalence results.
""")


# ============================================================
# Q3: INTEGRATION
# ============================================================

md("""
# 5. Integration of Structured and Unstructured Analytics

## 5.1 Indirect contextual integration

The predictive model estimates next-review risk using
previously observed rating information.

The text analytics component identifies recurring
customer feedback themes from historical reviews.

The two components are integrated indirectly.

This strategy was selected because the text of the
review being predicted is unavailable at the prediction
time.

Using that review's text as a predictive input would
introduce information leakage.

A future extension could construct lagged historical
text features, but such an extension would require
separate temporal validation.

No predictive accuracy improvement is attributed to
the present NLP integration.

**Source implementation:** scripts/21_nlp_integration.py
""")


code("""
integration = read_json(
    "nlp_integration_summary.json"
)

display(pd.DataFrame({
    "Measure": [
        "Interpreted clusters",
        "Structured-text matches",
        "Unmatched documents",
        "Linkage rate",
        "Bootstrap repetitions",
        "Bootstrap unit"
    ],
    "Value": [
        integration["interpreted_clusters"],
        integration["structured_text_matches"],
        integration["unmatched_text_documents"],
        integration["structured_text_linkage_rate"],
        integration["bootstrap_repetitions"],
        integration["bootstrap_unit"]
    ]
}))

assert integration["structured_text_matches"] == 4024

assert integration["predictive_models_modified"] is False

assert integration[
    "predictive_accuracy_improvement_claimed"
] is False
""")


md("""
### Interpretation

A total of 4,024 text documents were linked to the
structured development dataset, corresponding to a
94.55% linkage rate.

The remaining 232 documents were not matched.

Unmatched documents were retained in the standalone
text analysis but were excluded from the linked
structured-context analysis.

The available aggregate evidence does not establish
the exact reason for every unmatched document.

The linkage supports complementary analysis of
historical rating patterns and customer feedback themes
without introducing current-review text into the
predictive model.
""")


md("""
## 5.2 Theme-specific negative-review prevalence

Relative prevalence compares the observed negative-review
rate within each theme against the overall negative-review
rate in the text corpus.

Restaurant-level bootstrap resampling was conducted
using 1,000 repetitions to account for clustering of
reviews within restaurants.

The resulting intervals are conditional on the fitted
clustering solution and do not include uncertainty
associated with discovering alternative cluster structures.
""")


code("""
display(themes[[
    "theme",
    "documents",
    "negative_documents",
    "negative_rate",
    "negative_rate_lower_95",
    "negative_rate_upper_95",
    "relative_prevalence",
    "share_of_negative_documents"
]])

service = themes.loc[
    themes["cluster"] == 1
].iloc[0]

print(
    "Service-related negative prevalence:",
    f'{service["negative_rate"]:.2%}'
)

print(
    "Relative prevalence:",
    round(service["relative_prevalence"], 2)
)

print(
    "Share of negative documents:",
    f'{service["share_of_negative_documents"]:.2%}'
)
""")


md("""
### Interpretation

Service delays and complaint handling contained
531 documents, including 367 negative reviews.

The observed negative-review prevalence was 69.11%,
approximately 3.77 times the overall corpus prevalence.

This theme accounted for approximately 46.99% of all
negative documents.

The restaurant-level bootstrap interval ranged from
approximately 64.73% to 73.58%.

These findings justify prioritising service operations
for further investigation.

They do not demonstrate that improving service speed
will necessarily reduce negative reviews by a particular
percentage.
""")


figure(
    "nlp_integration",
    "01_theme_risk_intervals.png",
    """
    ### Uncertainty interpretation

    The service-delay theme has substantially higher
    observed negative prevalence than the overall corpus.

    Some other themes have wider uncertainty intervals.

    Management should consider both estimated prevalence
    and uncertainty before prioritising interventions.
    """
)


figure(
    "nlp_integration",
    "02_negative_feedback_contribution.png",
    """
    ### Operational interpretation

    The contribution of each theme to the total number
    of negative documents complements prevalence analysis.

    A theme may exhibit moderate negative prevalence
    while contributing many complaints because it contains
    a large number of documents.

    Management priorities should therefore consider both
    prevalence and complaint volume.
    """
)


# ============================================================
# RESTAURANT CONCENTRATION
# ============================================================

md(r"""
## 5.3 Restaurant concentration and generalisability

Restaurant concentration was assessed using the
Herfindahl-Hirschman Index:

$$
HHI=\sum_{j=1}^{R}s_j^2
$$

where s_j represents the proportion of documents within
a theme contributed by restaurant j.

The effective restaurant count is calculated as:

$$
R_{effective}=\frac{1}{HHI}
$$

This analysis helps identify themes dominated by a
small number of restaurants.
""")


code("""
concentration = read_csv(
    "nlp_restaurant_concentration.csv"
)

display(concentration)

specialty = concentration.loc[
    concentration["cluster"] == 5
].iloc[0]

print(
    "Largest restaurant share in specialty dining:",
    f'{specialty["largest_restaurant_share"]:.2%}'
)

print(
    "Effective restaurant count:",
    round(specialty["effective_restaurant_count"], 2)
)
""")


md("""
### Interpretation

The specialty dining and tasting menu cluster contained
247 documents from 18 restaurants.

However, one restaurant contributed approximately
84.62% of the documents.

Its effective restaurant count was approximately 1.39,
demonstrating substantial concentration.

The low negative-review prevalence in this cluster
should therefore not be generalised to specialty
restaurants as a whole.

By comparison, the service-delay cluster represented
214 restaurants and had a largest individual
restaurant contribution of approximately 2.45%.

The concentration analysis strengthens the interpretation
by distinguishing widely distributed patterns from
restaurant-specific vocabulary effects.
""")


figure(
    "nlp_integration",
    "03_restaurant_concentration.png",
    """
    ### Stakeholder deduction

    Concentrated themes require local verification before
    their apparent practices are transferred to other
    restaurants.

    Broadly distributed feedback patterns may provide
    more useful starting points for cross-restaurant
    operational investigation.
    """
)


# ============================================================
# STRUCTURED CONTEXT
# ============================================================

md("""
## 5.4 Historical rating context

The linked development records were used to compare
historical rating characteristics across the discovered
text themes.

This analysis provides contextual evidence concerning
the relationship between previously observed restaurant
performance and subsequent customer feedback.
""")


code("""
context = read_csv(
    "nlp_structured_context.csv"
)

display(context)

assert context["linked_documents"].sum() == 4024

display(context.loc[
    context["cluster"].isin([1, 6, 7])
])
""")


md("""
### Interpretation

Among linked documents in the service-delay theme,
the mean historical rating was approximately 3.50 stars.

The mean recent rating was approximately 3.40 stars,
with a negative historical rating trend of approximately
-0.102.

The observed negative-review prevalence among the
500 linked service-delay documents was 68.40%.

By comparison, the positive service theme exhibited
a historical mean rating of approximately 3.99 stars
and a linked negative-review prevalence of approximately
4.35%.

These patterns are consistent with the structured
model's finding that historical rating performance
and recent deterioration provide useful predictive
information.

However, the text themes are identified after reviews
have been submitted. They are contextual explanations
of historical patterns rather than prospective
predictive features or causal explanations.
""")


figure(
    "nlp_integration",
    "04_historical_rating_context.png",
    """
    ### Integrated management deduction

    The structured model identifies elevated next-review
    risk, while historical text themes identify potential
    operational areas for investigation.

    Managers should combine both forms of evidence with
    current restaurant records, direct observations and
    customer communication.
    """
)


# ============================================================
# Q4: DASHBOARD
# ============================================================

md("""
# 6. Interactive Decision-Support Dashboard

## 6.1 Deployment architecture

Streamlit was selected because it supports the integration
of Python analytical models, visualisations and interactive
input controls within a single web application.

Compared with developing a separate frontend and backend,
Streamlit reduces development complexity and facilitates
reproducible analytical demonstrations.

The deployment architecture consists of:

1. A user-facing Streamlit application.
2. A reusable prediction engine.
3. A frozen recommended statistical model.
4. Historical feature calculation.
5. Probability estimation and uncertainty calculation.
6. Prediction explanations and recommendations.
7. Aggregate customer feedback intelligence.
8. Model performance and monitoring information.

The dashboard is a decision-support system and does not
automatically implement management interventions.

**Application:** app.py

**Prediction engine:** app/prediction_engine.py

**Automated tests:** tests/test_dashboard.py and
tests/test_prediction_engine.py
""")


code("""
deployment_files = [
    ROOT / "app.py",
    ROOT / "app" / "__init__.py",
    ROOT / "app" / "prediction_engine.py",
    ROOT / "tests" / "test_dashboard.py",
    ROOT / "tests" / "test_prediction_engine.py",
    MODELS / "dinesense_recommended_model.pkl"
]

inventory = pd.DataFrame([
    {
        "File": str(path.relative_to(ROOT)),
        "Exists": path.exists(),
        "Size bytes": path.stat().st_size
        if path.exists() else 0
    }
    for path in deployment_files
])

display(inventory)

assert inventory["Exists"].all()
""")


md("""
### Interpretation

Separating the prediction engine from the dashboard
improves maintainability and allows the prediction
logic to be tested independently of the user interface.

The frozen model is loaded for inference rather than
retrained during dashboard interaction.

Only trusted, locally generated model artefacts should
be loaded because Python pickle deserialisation is
unsafe when applied to untrusted files.
""")


md("""
## 6.2 Recommended predictive model

The enhanced logistic regression model was recommended
following comparison with the Random Forest alternative
and the simple probability baseline.

The recommended model uses a classification threshold
of 0.23 and requires at least five historical ratings.

The threshold supports an investigation alert rather
than an automatic management decision.
""")


code("""
recommendation = read_json(
    "model_recommendation_summary.json"
)

performance = read_csv(
    "final_test_model_comparison.csv"
)

display(performance[[
    "model",
    "roc_auc",
    "average_precision",
    "log_loss",
    "brier_score",
    "recall",
    "f1_score"
]])

print(
    "Recommended model:",
    recommendation["recommended_model"]
)

print(
    "Alert threshold:",
    recommendation["classification_threshold"]
)

assert recommendation[
    "statistical_superiority_established"
] is False
""")


md("""
### Interpretation

The recommended logistic regression model achieved
a final holdout ROC-AUC of approximately 0.7627,
an F1-score of 0.5062 and a log loss of 0.4436.

Its observed log loss was approximately 16.33% lower
than the simple baseline.

The model detected 975 of the 1,691 negative reviews
in the final holdout.

Although its observed performance was slightly better
than Random Forest on several metrics, paired bootstrap
intervals did not establish clear statistical superiority.

Interpretability, compact model size and operational
maintainability therefore contributed to the recommendation.
""")


# ============================================================
# DASHBOARD SCREENSHOTS
# ============================================================

md("""
## 6.3 Executive overview

The executive overview summarises the principal
analytical findings and provides navigation to the
decision-support functions.
""")


figure(
    "dashboard",
    "overview.png",
    """
    ### Stakeholder deduction

    The executive overview provides a concise starting
    point for understanding the historical dataset,
    predictive model and customer feedback analysis.
    """
)


md("""
## 6.4 Interactive risk prediction

Users enter previously observed ratings in chronological
order, beginning with the oldest rating.

The prediction engine calculates the required historical
features and applies the frozen recommended model.

The resulting probability estimates the risk that the
next customer review will contain one or two stars.
""")


figure(
    "dashboard",
    "elevated risk.png",
    """
    ### Elevated-risk scenario

    The declining-rating scenario produces a predicted
    negative-review probability of approximately 45.82%.

    This exceeds the 23% investigation threshold.

    Management should investigate recent deterioration
    rather than interpret the prediction as a guaranteed
    negative customer outcome.
    """
)


figure(
    "dashboard",
    "low risk.png",
    """
    ### Lower-risk scenario

    The consistently high-rating scenario produces a
    predicted probability of approximately 6.39%.

    This is below the investigation threshold.

    Routine monitoring remains necessary because a low
    estimated probability does not eliminate the
    possibility of a negative review.
    """
)


md("""
## 6.5 Input validation

The prediction engine accepts integer ratings from one
to five and requires a minimum of five observations.

Invalid input must be rejected rather than silently
corrected or passed to the predictive model.
""")


figure(
    "dashboard",
    "input validation.png",
    """
    ### Interpretation

    The validation interface prevents unsupported rating
    values from generating misleading predictions.

    Input validation contributes to deployment reliability
    and protects against invalid feature calculations.
    """
)


md("""
## 6.6 Model explainability

The dashboard presents historical feature information
and coefficient-based contributions to the estimated
risk.

These explanations describe how the fitted model
combines its inputs.

They are not estimates of causal effects or guaranteed
changes following management interventions.
""")


figure(
    "dashboard",
    "model explainability.png",
    """
    ### Interpretation

    The explainability interface helps stakeholders
    understand the historical information contributing
    to a particular risk estimate.
    """
)


figure(
    "dashboard",
    "model explainability continued.png",
    """
    ### Additional explainability evidence

    Detailed feature contributions support transparent
    communication of model behaviour.

    Contributions should be interpreted jointly because
    historical rating features may be related to each
    other.
    """
)


md("""
## 6.7 Customer feedback intelligence

The customer feedback interface presents the nine
interpreted themes, observed negative-review prevalence,
uncertainty and suggested investigation priorities.
""")


figure(
    "dashboard",
    "customer feedback.png",
    """
    ### Interpretation

    Historical feedback themes complement the predictive
    model by providing potential areas for management
    investigation.

    Theme prevalence must not be interpreted as the
    predicted probability for a specific restaurant.
    """
)


figure(
    "dashboard",
    "customer feedback continued.png",
    """
    ### Additional customer feedback evidence

    The detailed feedback information supports comparison
    of operational themes and their associated
    recommendations.

    Restaurant concentration and weak cluster separation
    remain important limitations.
    """
)


md("""
## 6.8 Model performance transparency

The model performance interface presents comparative
results from the common chronological holdout.

Displaying multiple metrics prevents reliance on
accuracy alone, which can be misleading when negative
reviews form a minority class.
""")


figure(
    "dashboard",
    "model performance.png",
    """
    ### Interpretation

    The comparative interface demonstrates the trade-off
    between discrimination, probability accuracy and
    classification performance.
    """
)


figure(
    "dashboard",
    "model performance continued.png",
    """
    ### Additional model performance evidence

    Management should consider false alerts and missed
    negative reviews alongside aggregate performance.

    The operational usefulness of the threshold depends
    on actual intervention costs and available resources.
    """
)


md("""
## 6.9 Monitoring and ethical governance

The monitoring interface communicates the need for
continued evaluation, data governance and responsible
interpretation of predictive outputs.
""")


figure(
    "dashboard",
    "monitoring and ethics.png",
    """
    ### Interpretation

    The monitoring interface supports responsible use
    by communicating the limitations of the historical
    evidence and the need for ongoing evaluation.
    """
)


figure(
    "dashboard",
    "monitoring and ethics continued.png",
    """
    ### Additional governance evidence

    Operational adoption requires appropriate data
    permissions, prospective validation, monitoring
    procedures and accountable human oversight.
    """
)


# ============================================================
# TESTING
# ============================================================

md("""
## 6.10 Prediction engine acceptance testing

Five illustrative rating scenarios were used to verify
that the reusable prediction engine reproduces the
expected frozen-model probabilities.

These tests assess implementation consistency rather
than predictive performance on new restaurant customers.
""")


code("""
acceptance = read_csv(
    "prediction_engine_acceptance_tests.csv"
)

display(acceptance)

assert len(acceptance) == 5

assert acceptance["status"].eq("PASS").all()

assert np.allclose(
    acceptance["expected_probability"],
    acceptance["actual_probability"],
    atol=1e-10,
    rtol=0
)

print(
    "Maximum prediction difference:",
    acceptance["absolute_difference"].max()
)

print("Prediction engine acceptance: PASSED")
""")


md("""
### Interpretation

All five reference scenarios reproduced their expected
probabilities without numerical discrepancies.

The scenarios cover consistently high ratings, declining
ratings, improving ratings, persistently low ratings and
mixed customer experiences.

The improving-rating scenario remains above the alert
threshold because the model considers the complete
historical feature profile rather than recent improvement
alone.
""")


md("""
## 6.11 Automated dashboard integration testing

Streamlit AppTest was used to verify the interaction
between the application interface, prediction engine
and supporting analytical evidence.

Automated tests provide repeatable verification and
reduce the risk of introducing deployment errors when
the application is modified.
""")


code("""
dashboard_tests = read_csv(
    "dashboard_integration_tests.csv"
)

dashboard_summary = read_json(
    "dashboard_testing_summary.json"
)

display(dashboard_tests)

display(pd.DataFrame(
    dashboard_summary.items(),
    columns=["Measure", "Value"]
))

assert len(dashboard_tests) == 13

assert dashboard_tests["status"].eq("PASS").all()

assert dashboard_summary["failed"] == 0

assert dashboard_summary[
    "frozen_model_integrity_verified"
]

print("Dashboard integration testing: PASSED")
""")


md("""
### Interpretation

All 13 automated integration tests passed.

The tests cover executive overview information,
reference predictions, invalid input rejection,
minimum history requirements, explainability,
customer feedback, model performance, monitoring
and frozen model integrity.

This establishes functional consistency within the
tested environment.

It does not establish production scalability,
cybersecurity certification, user acceptance or
prospective operational effectiveness.
""")


md("""
## 6.12 Running the dashboard

From the project root, activate the virtual environment
and execute:

```powershell
python -m streamlit run app.py```

The application opens in a web browser and provides
interactive access to the analytical decision-support
functions.

The dashboard should be launched from the project root
to ensure that the required model and analytical
artefacts are accessible.
""")


# ============================================================
# CRITICAL REFLECTION
# ============================================================

md("""
# 7. Critical Reflection and Limitations

## 7.1 Natural language processing limitations

The discovered customer feedback themes provide useful
descriptive evidence, but weak cluster separation limits
the extent to which the themes can be treated as distinct
categories of customer experience.

Restaurant concentration also affects generalisability.
Themes dominated by individual restaurants should not
be interpreted as representative of the wider restaurant
population.

The cluster labels are analytical interpretations rather
than independently validated customer experience
categories.

## 7.2 Predictive modelling limitations

The recommended model estimates the probability that
the next customer review will contain one or two stars,
conditional on the available historical rating features.

It does not establish the causes of negative customer
experiences.

Historical evaluation does not guarantee equivalent
performance under future operating conditions.

The investigation threshold of 0.23 represents an
operational decision rule rather than a universal
definition of unacceptable restaurant performance.

## 7.3 Integration limitations

Customer feedback themes are retrospective because
review text becomes available after the customer
experience has occurred.

Consequently, these themes complement the predictive
model through contextual interpretation rather than
serving as prospective predictors.

The integration of structured and unstructured evidence
supports investigation but does not establish causal
relationships.

## 7.4 Deployment limitations

Automated acceptance and integration testing provide
evidence of functional consistency within the tested
environment.

Production deployment would require additional
security assessment, prospective validation, user
acceptance testing and operational monitoring.

## 7.5 Ethical considerations

The system should support accountable human judgement
rather than replace it.

Predicted risk should not be used as the sole basis for
disciplinary action against restaurant employees.

Customer privacy, data permissions, representativeness
and responsible communication of uncertainty remain
important considerations.
""")


# ============================================================
# FUTURE DEVELOPMENT
# ============================================================

md("""
# 8. Recommendations and Future Development

Future development should investigate:

1. Prospective evaluation using newly collected reviews.
2. Restaurant-level and temporal performance monitoring.
3. Independent validation of customer feedback themes.
4. Improved multilingual text representation.
5. Assessment of intervention costs and alert thresholds.
6. Stakeholder usability and acceptance testing.
7. Secure deployment and appropriate access controls.
8. Monitoring of probability calibration and data drift.

Any future model changes should be evaluated using
appropriate chronological validation procedures before
being introduced into operational use.
""")


# ============================================================
# CONCLUSION
# ============================================================

md("""
# 9. Conclusion

This milestone extends DineSense Analytics beyond
structured predictive modelling by incorporating
customer review text analysis and interactive
decision-support functionality.

Natural language processing provides interpretable
historical customer feedback themes, while the
recommended logistic regression model estimates
next-review risk using previously observed ratings.

The Streamlit dashboard integrates predictive risk,
model explanations, customer feedback intelligence,
performance evidence and ethical governance information.

The combined system demonstrates how statistical
modelling, machine learning, natural language processing
and software engineering can support evidence-informed
restaurant management.

The system remains a decision-support prototype rather
than a fully validated production management system.
""")


# ============================================================
# NOTEBOOK ASSEMBLY
# ============================================================

nb.cells = cells

nb.metadata["kernelspec"] = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3"
}

nb.metadata["language_info"] = {
    "name": "python"
}

nbf.validate(nb)

nbf.write(nb, OUTPUT)

print("=" * 75)
print("MILESTONE 4 NOTEBOOK GENERATED")
print("=" * 75)
print("Notebook:", OUTPUT)
print("Total cells:", len(nb.cells))
print(
    "Markdown cells:",
    sum(c.cell_type == "markdown" for c in nb.cells)
)
print(
    "Code cells:",
    sum(c.cell_type == "code" for c in nb.cells)
)
print("=" * 75)
