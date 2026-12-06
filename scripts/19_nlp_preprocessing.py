
"""
DineSense Analytics
Milestone 4.1: NLP Preprocessing and Text Representation
"""

import json
import re
import time
import unicodedata
import html

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from scipy import sparse

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.stem import PorterStemmer

from sklearn.feature_extraction.text import (
    CountVectorizer,
    TfidfVectorizer
)

# ==================================================
# 1. Configuration
# ==================================================

START = time.perf_counter()

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "reports" / "results"
MODELS = ROOT / "models"

FIGURES = ROOT / "reports" / "figures" / "nlp"

FIGURES.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

SEED = 42

DEVELOPMENT_CUTOFF = pd.Timestamp(
    "2020-02-15 22:40:54"
)

print("=" * 70)
print("DINESENSE NLP PREPROCESSING")
print("=" * 70)

# ==================================================
# 2. Load and validate review documents
# ==================================================

df = pd.read_csv(
    DATA / "dinesense_text.csv"
)

required = [
    "review_id",
    "restaurant_id",
    "review_date",
    "stars",
    "review_text"
]

assert set(required).issubset(df.columns)

original_documents = len(df)

df["review_date"] = pd.to_datetime(
    df["review_date"],
    errors="coerce"
)

df["stars"] = pd.to_numeric(
    df["stars"],
    errors="coerce"
)

invalid_rows = (
    df["review_id"].isna()
    | df["restaurant_id"].isna()
    | df["review_date"].isna()
    | df["review_text"].isna()
    | ~df["stars"].isin([1, 2, 3, 4, 5])
)

invalid_count = int(invalid_rows.sum())

df = df.loc[~invalid_rows].copy()

duplicate_count = int(
    df["review_id"].duplicated().sum()
)

df = df.drop_duplicates(
    subset="review_id"
)

# Use development-period documents only.
# Do not use final holdout review text.

future_documents = int(
    (
        df["review_date"]
        > DEVELOPMENT_CUTOFF
    ).sum()
)

df = df.loc[
    df["review_date"] <= DEVELOPMENT_CUTOFF
].copy()

df = df.reset_index(drop=True)

df["negative_review"] = (
    df["stars"] <= 2
).astype(int)

assert len(df) >= 300

print("\nDOCUMENT VALIDATION")

print("Original documents:", original_documents)
print("Invalid documents:", invalid_count)
print("Duplicate IDs:", duplicate_count)
print("Later documents excluded:", future_documents)
print("Development documents:", len(df))

# ==================================================
# 3. Stopwords and negation preservation
# ==================================================

english_stopwords = set(
    stopwords.words("english")
)

negations = {
    "no",
    "not",
    "nor",
    "never",
    "neither",
    "cannot",
    "without"
}

custom_stopwords = (
    english_stopwords - negations
)

lemmatizer = WordNetLemmatizer()
stemmer = PorterStemmer()

print("\nSTOPWORD CONFIGURATION")

print("Original stopwords:", len(english_stopwords))
print("Final stopwords:", len(custom_stopwords))
print("Preserved negations:", sorted(negations))

# ==================================================
# 4. Text normalization
# ==================================================

def normalize_text(text):

    text = html.unescape(str(text))

    text = unicodedata.normalize(
        "NFKC",
        text
    )

    text = text.lower()

    text = text.replace("\u2019", "'")

    # Remove web links and email addresses.

    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text
    )

    text = re.sub(
        r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b",
        " ",
        text
    )

    # Remove common telephone number patterns.

    text = re.sub(
        r"(?<!\w)(?:\+?1[\s.-]?)?"
        r"\(?\d{3}\)?[\s.-]?"
        r"\d{3}[\s.-]?\d{4}(?!\w)",
        " ",
        text
    )

    # Expand negative contractions before
    # punctuation removal.

    text = re.sub(
        r"\bwon't\b",
        "will not",
        text
    )

    text = re.sub(
        r"\bcan't\b",
        "can not",
        text
    )

    text = re.sub(
        r"\bshan't\b",
        "shall not",
        text
    )

    text = re.sub(
        r"n't\b",
        " not",
        text
    )

    # Retain alphabetic English tokens.

    tokens = re.findall(
        r"[a-z]+",
        text
    )

    return tokens


def preprocess_text(text):

    tokens = normalize_text(text)

    filtered = [
        token
        for token in tokens
        if token not in custom_stopwords
        and len(token) >= 2
    ]

    # Noun lemmatization followed by
    # conservative verb lemmatization.

    lemmas = [
        lemmatizer.lemmatize(
            lemmatizer.lemmatize(token),
            pos="v"
        )
        for token in filtered
    ]

    lemmas = [
        token
        for token in lemmas
        if token not in custom_stopwords
    ]

    return " ".join(lemmas)


# ==================================================
# 5. Synthetic preprocessing demonstrations
# ==================================================

examples = [

    "The food was delicious and the staff were friendly.",

    "The service wasn't good and I will never return.",

    "I can't recommend this restaurant.",

    "The meals were overpriced and the tables were dirty.",

    "We waited for our orders, but the food was not fresh."
]

print("\nSYNTHETIC PREPROCESSING EXAMPLES")

example_rows = []

for text in examples:

    tokens = normalize_text(text)

    cleaned = preprocess_text(text)

    example_rows.append({

        "original_text": text,

        "normalized_tokens":
            " ".join(tokens),

        "processed_text":
            cleaned
    })

    print("\nOriginal:", text)
    print("Processed:", cleaned)

assert "not" in preprocess_text(
    "The food wasn't good."
).split()

assert "never" in preprocess_text(
    "I will never return."
).split()

assert "not" in preprocess_text(
    "I can't recommend it."
).split()

pd.DataFrame(example_rows).to_csv(

    RESULTS / "nlp_preprocessing_examples.csv",

    index=False
)

print("\nNegation preservation: PASSED")

# ==================================================
# 6. Stemming versus lemmatization
# ==================================================

comparison_words = [

    "restaurants",
    "customers",
    "waiting",
    "delicious",
    "services",
    "friendly",
    "complaints",
    "orders",
    "served",
    "cleanliness"
]

word_comparison = pd.DataFrame([{

    "original_word": word,

    "stemming":
        stemmer.stem(word),

    "lemmatization":
        lemmatizer.lemmatize(
            lemmatizer.lemmatize(word),
            pos="v"
        )

} for word in comparison_words])

print("\nSTEMMING VS LEMMATIZATION")

print(
    word_comparison.to_string(index=False)
)

word_comparison.to_csv(

    RESULTS / "nlp_stemming_comparison.csv",

    index=False
)

# ==================================================
# 7. Process the review corpus
# ==================================================

df["original_word_count"] = (
    df["review_text"]
    .astype(str)
    .str.split()
    .str.len()
)

df["processed_text"] = (
    df["review_text"]
    .apply(preprocess_text)
)

df["processed_word_count"] = (
    df["processed_text"]
    .str.split()
    .str.len()
)

empty_documents = int(
    (
        df["processed_word_count"] == 0
    ).sum()
)

df = df.loc[
    df["processed_word_count"] > 0
].copy()

df = df.reset_index(drop=True)

assert len(df) >= 300

original_words = int(
    df["original_word_count"].sum()
)

processed_words = int(
    df["processed_word_count"].sum()
)

word_reduction = float(

    100 * (
        original_words - processed_words
    ) / original_words
)

negation_documents = int(

    df["processed_text"].str.contains(

        r"\b(?:no|not|nor|never|neither|cannot|without)\b",

        regex=True

    ).sum()
)

print("\nPROCESSED CORPUS")

print("Usable documents:", len(df))
print("Empty documents removed:", empty_documents)
print("Original word count:", original_words)
print("Processed word count:", processed_words)
print("Word reduction percentage:", round(word_reduction, 2))
print("Documents containing negation:", negation_documents)

# ==================================================
# 8. Bag of Words representation
# ==================================================

bow_vectorizer = CountVectorizer(

    tokenizer=str.split,

    token_pattern=None,

    lowercase=False,

    min_df=5,

    max_df=0.90,

    max_features=5000,

    ngram_range=(1, 2)
)

bow_matrix = bow_vectorizer.fit_transform(
    df["processed_text"]
)

# ==================================================
# 9. TF-IDF representation
# ==================================================

tfidf_vectorizer = TfidfVectorizer(

    tokenizer=str.split,

    token_pattern=None,

    lowercase=False,

    min_df=5,

    max_df=0.90,

    max_features=5000,

    ngram_range=(1, 2),

    sublinear_tf=True,

    norm="l2"
)

tfidf_matrix = tfidf_vectorizer.fit_transform(
    df["processed_text"]
)

assert bow_matrix.shape[0] == len(df)
assert tfidf_matrix.shape[0] == len(df)

# ==================================================
# 10. Representation comparison
# ==================================================

def matrix_statistics(name, matrix):

    rows, columns = matrix.shape

    total_cells = rows * columns

    return {

        "representation": name,

        "documents": rows,

        "vocabulary_size": columns,

        "nonzero_values": int(matrix.nnz),

        "sparsity_percentage": float(

            100 * (
                1 - matrix.nnz / total_cells
            )
        ),

        "sparse_storage_bytes": int(

            matrix.data.nbytes
            + matrix.indices.nbytes
            + matrix.indptr.nbytes
        )
    }


representation_comparison = pd.DataFrame([

    matrix_statistics(
        "Bag_of_Words",
        bow_matrix
    ),

    matrix_statistics(
        "TF_IDF",
        tfidf_matrix
    )
])

print("\nTEXT REPRESENTATION COMPARISON")

print(
    representation_comparison
    .round(4)
    .to_string(index=False)
)

representation_comparison.to_csv(

    RESULTS / "nlp_representation_comparison.csv",

    index=False
)

# ==================================================
# 11. Save NLP artifacts locally
# ==================================================

sparse.save_npz(

    DATA / "dinesense_bow_matrix.npz",

    bow_matrix
)

sparse.save_npz(

    DATA / "dinesense_tfidf_matrix.npz",

    tfidf_matrix
)

joblib.dump(

    bow_vectorizer,

    MODELS / "bow_vectorizer.pkl"
)

joblib.dump(

    tfidf_vectorizer,

    MODELS / "tfidf_vectorizer.pkl"
)

# Original review text is not duplicated.
# Processed text remains restricted data.

output_columns = [

    "review_id",

    "restaurant_id",

    "review_date",

    "stars",

    "negative_review",

    "original_word_count",

    "processed_word_count",

    "processed_text"
]

df[output_columns].to_csv(

    DATA / "dinesense_text_processed.csv",

    index=False
)

# ==================================================
# 12. Corpus descriptive statistics
# ==================================================

corpus_statistics = df.groupby(
    "negative_review"
).agg(

    documents=(
        "review_id",
        "count"
    ),

    mean_original_words=(
        "original_word_count",
        "mean"
    ),

    median_original_words=(
        "original_word_count",
        "median"
    ),

    mean_processed_words=(
        "processed_word_count",
        "mean"
    )

).reset_index()

print("\nCORPUS STATISTICS BY RATING CLASS")

print(
    corpus_statistics.round(4)
    .to_string(index=False)
)

corpus_statistics.to_csv(

    RESULTS / "nlp_corpus_statistics.csv",

    index=False
)

# ==================================================
# 13. Document length figure
# ==================================================

fig, ax = plt.subplots(
    figsize=(10, 6)
)

ax.hist(

    df["original_word_count"],

    bins=50,

    alpha=0.55,

    label="Original documents"
)

ax.hist(

    df["processed_word_count"],

    bins=50,

    alpha=0.65,

    label="Processed documents"
)

ax.set_xlabel("Words per document")
ax.set_ylabel("Document frequency")

ax.set_title(
    "Review Length Before and After Preprocessing"
)

ax.legend()

fig.tight_layout()

fig.savefig(

    FIGURES / "01_document_length_comparison.png",

    dpi=300
)

plt.close(fig)

# ==================================================
# 14. Corpus vocabulary statistics
# ==================================================

bow_terms = (
    bow_vectorizer.get_feature_names_out()
)

bow_counts = np.asarray(
    bow_matrix.sum(axis=0)
).ravel()

tfidf_terms = (
    tfidf_vectorizer.get_feature_names_out()
)

tfidf_weights = np.asarray(
    tfidf_matrix.mean(axis=0)
).ravel()

top_bow = pd.DataFrame({

    "term": bow_terms,

    "frequency": bow_counts

}).sort_values(

    "frequency",

    ascending=False

).head(20)

top_tfidf = pd.DataFrame({

    "term": tfidf_terms,

    "mean_tfidf": tfidf_weights

}).sort_values(

    "mean_tfidf",

    ascending=False

).head(20)

top_bow.to_csv(

    RESULTS / "nlp_top_bow_terms.csv",

    index=False
)

top_tfidf.to_csv(

    RESULTS / "nlp_top_tfidf_terms.csv",

    index=False
)

# Vocabulary terms may contain identifying
# information. Inspect locally before disclosure.

for table, column, title, filename in [

    (
        top_bow,
        "frequency",
        "Most Frequent Corpus Terms",
        "02_top_bow_terms.png"
    ),

    (
        top_tfidf,
        "mean_tfidf",
        "Highest Mean TF-IDF Terms",
        "03_top_tfidf_terms.png"
    )
]:

    plot_data = table.sort_values(column)

    fig, ax = plt.subplots(
        figsize=(10, 8)
    )

    ax.barh(

        plot_data["term"],

        plot_data[column]
    )

    ax.set_xlabel(
        column.replace("_", " ").title()
    )

    ax.set_title(title)

    fig.tight_layout()

    fig.savefig(

        FIGURES / filename,

        dpi=300
    )

    plt.close(fig)

# ==================================================
# 15. Saved artifact verification
# ==================================================

loaded_matrix = sparse.load_npz(

    DATA / "dinesense_tfidf_matrix.npz"
)

loaded_vectorizer = joblib.load(

    MODELS / "tfidf_vectorizer.pkl"
)

assert loaded_matrix.shape == tfidf_matrix.shape

assert (
    loaded_matrix != tfidf_matrix
).nnz == 0

reconstructed = loaded_vectorizer.transform(

    df["processed_text"].head(10)
)

np.testing.assert_allclose(

    reconstructed.toarray(),

    tfidf_matrix[:10].toarray(),

    atol=1e-12
)

print("\nSaved NLP artifacts: VERIFIED")

# ==================================================
# 16. Final summary
# ==================================================

summary = {

    "original_documents":
        original_documents,

    "invalid_documents":
        invalid_count,

    "duplicate_documents":
        duplicate_count,

    "later_documents_excluded":
        future_documents,

    "empty_documents_removed":
        empty_documents,

    "final_documents":
        len(df),

    "unique_restaurants":
        int(df["restaurant_id"].nunique()),

    "negative_documents":
        int(df["negative_review"].sum()),

    "negative_prevalence":
        float(df["negative_review"].mean()),

    "original_word_count":
        original_words,

    "processed_word_count":
        processed_words,

    "word_reduction_percentage":
        word_reduction,

    "documents_containing_negation":
        negation_documents,

    "negations_preserved":
        sorted(negations),

    "bow_vocabulary_size":
        bow_matrix.shape[1],

    "tfidf_vocabulary_size":
        tfidf_matrix.shape[1],

    "tfidf_matrix_shape":
        list(tfidf_matrix.shape),

    "minimum_document_frequency":
        5,

    "maximum_document_frequency":
        0.90,

    "ngram_range":
        [1, 2],

    "lemmatization_used":
        True,

    "negation_tests_passed":
        True,

    "saved_artifacts_verified":
        True,

    "development_cutoff":
        str(DEVELOPMENT_CUTOFF),

    "integration_strategy":
        "Indirect contextual integration",

    "final_holdout_text_used":
        False,

    "predictive_models_modified":
        False,

    "privacy_limitation":
        "Pattern-based filtering does not guarantee anonymization.",

    "language_limitation":
        "English-oriented preprocessing without formal language detection.",

    "processing_seconds":
        round(time.perf_counter() - START, 2)
}

with (

    RESULTS / "nlp_preprocessing_summary.json"

).open("w", encoding="utf-8") as file:

    json.dump(
        summary,
        file,
        indent=4
    )

print("\n" + "=" * 70)

print("FINAL NLP PREPROCESSING SUMMARY")

print("=" * 70)

print(json.dumps(summary, indent=4))

print("\nThree NLP figures generated.")

print("Bag of Words matrix saved.")

print("TF-IDF matrix saved.")

print("Processed corpus saved locally.")

print("Predictive models remain unchanged.")

print("\nNLP PREPROCESSING COMPLETE")
