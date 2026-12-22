"""
data_preprocessing.py
---------------------
Handles all data loading, cleaning, preprocessing, and TF-IDF feature
extraction steps for the Email and SMS Spam Detection project.

Main responsibilities:
1. Download the public UCI SMS Spam Collection dataset if it is not present.
2. Load the dataset safely using Pandas (supports TSV and common CSV formats).
3. Inspect dataset quality (missing values, duplicates, class counts).
4. Remove missing values and duplicate messages.
5. Clean raw text (lowercase, normalize URLs/money/numbers, remove punctuation
   and common English stopwords).
6. Convert cleaned text into numerical features using TF-IDF Vectorizer.
"""

import csv
import io
import os
import re
import string
import urllib.request
import zipfile
from typing import Dict, Tuple

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# -----------------------------------------------------------------------------
# Configuration & Constants
# -----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
DATASET_PATH = os.path.join(DATA_DIR, "SMSSpamCollection")
DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
)

# A lightweight built-in list of common English stopwords.
# Keeping this list directly in code avoids extra downloads (like NLTK corpora)
# and ensures the project runs smoothly offline for beginners.
STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an",
    "and", "any", "are", "as", "at", "be", "because", "been", "before",
    "being", "below", "between", "both", "but", "by", "can", "could", "did",
    "do", "does", "doing", "down", "during", "each", "few", "for", "from",
    "further", "had", "has", "have", "having", "he", "her", "here", "hers",
    "herself", "him", "himself", "his", "how", "i", "if", "in", "into", "is",
    "it", "its", "itself", "just", "me", "more", "most", "my", "myself", "no",
    "nor", "not", "now", "of", "off", "on", "once", "only", "or", "other",
    "our", "ours", "ourselves", "out", "over", "own", "s", "same", "she",
    "should", "so", "some", "such", "t", "than", "that", "the", "their",
    "theirs", "them", "themselves", "then", "there", "these", "they", "this",
    "those", "through", "to", "too", "under", "until", "up", "very", "was",
    "we", "were", "what", "when", "where", "which", "while", "who", "whom",
    "why", "will", "with", "would", "you", "your", "yours", "yourself",
    "yourselves",
}


# -----------------------------------------------------------------------------
# 1. Dataset Download & Loading
# -----------------------------------------------------------------------------
def download_dataset(dataset_path: str = DATASET_PATH) -> str:
    """Download and extract the UCI SMS Spam Collection dataset if missing."""
    if os.path.exists(dataset_path):
        return dataset_path

    os.makedirs(os.path.dirname(dataset_path), exist_ok=True)
    print(f"Downloading SMS Spam Collection dataset from {DATASET_URL} ...")
    response = urllib.request.urlopen(DATASET_URL, timeout=30)
    archive_bytes = response.read()

    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as zip_file:
        zip_file.extractall(os.path.dirname(dataset_path))

    print(f"Dataset saved to: {dataset_path}")
    return dataset_path


def load_dataset(dataset_path: str = DATASET_PATH) -> pd.DataFrame:
    """
    Load the SMS Spam Collection dataset into a Pandas DataFrame with two
    standardized columns: 'label' and 'message'.

    Supports:
    - Original UCI tab-separated file ('SMSSpamCollection')
    - Common CSV versions (e.g., Kaggle 'spam.csv' with v1/v2 or label/message)
    """
    if not os.path.exists(dataset_path):
        download_dataset(dataset_path)

    if dataset_path.lower().endswith(".csv"):
        df = pd.read_csv(dataset_path, encoding="latin-1")
        # Handle Kaggle spam.csv format (v1 = label, v2 = message)
        if {"v1", "v2"}.issubset(df.columns):
            df = df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "message"})
        elif {"label", "message"}.issubset(df.columns):
            df = df[["label", "message"]]
        else:
            df = df.iloc[:, :2].copy()
            df.columns = ["label", "message"]
    else:
        # UCI SMSSpamCollection is tab-separated without header or CSV quoting.
        # Using csv.QUOTE_NONE prevents accidental quote parsing issues.
        df = pd.read_csv(
            dataset_path,
            sep="\t",
            header=None,
            names=["label", "message"],
            quoting=csv.QUOTE_NONE,
            encoding="utf-8",
            on_bad_lines="skip",
        )

    return df


# -----------------------------------------------------------------------------
# 2. Text Cleaning
# -----------------------------------------------------------------------------
def clean_text(text: str) -> str:
    """
    Clean a single email or SMS message before vectorization.

    Steps:
    1. Convert text to lowercase so 'FREE' and 'free' are treated identically.
    2. Normalize URLs, currency symbols, and long phone-like numbers into
       meaningful tokens (spam messages frequently use these patterns).
    3. Remove punctuation and remaining standalone digits.
    4. Remove common English stopwords and extra spaces.
    """
    if not isinstance(text, str):
        return ""

    # Step 1: Lowercase
    text = text.lower()

    # Step 2: Normalize common spam indicators
    text = re.sub(r"http\S+|www\.\S+", " urltoken ", text)
    text = re.sub(r"[\$£€]", " moneytoken ", text)
    text = re.sub(r"\b\d{5,}\b", " phonetoken ", text)

    # Step 3: Remove punctuation and remaining numbers
    text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
    text = re.sub(r"\d+", " ", text)

    # Step 4: Remove stopwords and very short single-character tokens
    tokens = [
        word for word in text.split()
        if word not in STOPWORDS and len(word) > 1
    ]

    return " ".join(tokens)


# -----------------------------------------------------------------------------
# 3. DataFrame Cleaning & Summary Statistics
# -----------------------------------------------------------------------------
def preprocess_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """
    Clean the dataset DataFrame and return both the cleaned DataFrame and a
    summary dictionary describing what was cleaned.
    """
    raw_rows = len(df)
    missing_values = int(df[["label", "message"]].isna().sum().sum())

    # Work on a copy to avoid modifying the original DataFrame
    cleaned_df = df.copy()

    # Step 1: Handle missing values
    cleaned_df = cleaned_df.dropna(subset=["label", "message"])

    # Normalize whitespace and label casing
    cleaned_df["label"] = cleaned_df["label"].astype(str).str.strip().str.lower()
    cleaned_df["message"] = cleaned_df["message"].astype(str).str.strip()

    # Keep only valid ham/spam labels and non-empty messages
    cleaned_df = cleaned_df[
        cleaned_df["label"].isin(["ham", "spam"])
        & (cleaned_df["message"].str.len() > 0)
    ]

    # Step 2: Count and remove duplicate messages
    duplicate_rows = int(cleaned_df.duplicated(subset=["message"]).sum())
    cleaned_df = cleaned_df.drop_duplicates(subset=["message"], keep="first").reset_index(drop=True)

    # Step 3: Encode labels numerically for scikit-learn (ham=0, spam=1)
    cleaned_df["label_num"] = cleaned_df["label"].map({"ham": 0, "spam": 1})

    # Step 4: Add simple text length features for Exploratory Data Analysis (EDA)
    cleaned_df["char_length"] = cleaned_df["message"].str.len()
    cleaned_df["word_count"] = cleaned_df["message"].str.split().str.len()

    # Step 5: Clean message text
    cleaned_df["clean_message"] = cleaned_df["message"].apply(clean_text)

    # Build a clear dataset summary dictionary
    ham_count = int((cleaned_df["label"] == "ham").sum())
    spam_count = int((cleaned_df["label"] == "spam").sum())
    summary = {
        "raw_rows": raw_rows,
        "missing_values_found": missing_values,
        "duplicate_rows_removed": duplicate_rows,
        "cleaned_rows": len(cleaned_df),
        "ham_count": ham_count,
        "spam_count": spam_count,
        "ham_percentage": round(ham_count / len(cleaned_df) * 100, 2) if len(cleaned_df) else 0.0,
        "spam_percentage": round(spam_count / len(cleaned_df) * 100, 2) if len(cleaned_df) else 0.0,
        "avg_ham_length": round(float(cleaned_df.loc[cleaned_df["label"] == "ham", "char_length"].mean()), 1),
        "avg_spam_length": round(float(cleaned_df.loc[cleaned_df["label"] == "spam", "char_length"].mean()), 1),
        "avg_ham_words": round(float(cleaned_df.loc[cleaned_df["label"] == "ham", "word_count"].mean()), 1),
        "avg_spam_words": round(float(cleaned_df.loc[cleaned_df["label"] == "spam", "word_count"].mean()), 1),
    }

    return cleaned_df, summary


# -----------------------------------------------------------------------------
# 4. TF-IDF Vectorization
# -----------------------------------------------------------------------------
def create_tfidf_vectorizer(max_features: int = 3000) -> TfidfVectorizer:
    """
    Create a TF-IDF Vectorizer that converts text messages into numerical
    feature vectors.

    Using unigrams + bigrams (1, 2) lets the model learn both single words
    (e.g., 'free') and short phrases (e.g., 'claim prize').
    """
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )


def vectorize_text(
    X_train: pd.Series,
    X_test: pd.Series,
    max_features: int = 3000,
):
    """
    Fit TF-IDF on the training messages ONLY (to avoid data leakage), then
    transform both training and testing messages into sparse feature matrices.
    """
    vectorizer = create_tfidf_vectorizer(max_features=max_features)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    return vectorizer, X_train_tfidf, X_test_tfidf


# -----------------------------------------------------------------------------
# Quick Standalone Verification
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    raw_df = load_dataset()
    clean_df, stats = preprocess_dataframe(raw_df)

    print("=== Data Preprocessing Summary ===")
    for key, value in stats.items():
        print(f"  {key}: {value}")

    print("\n=== Sample Cleaned Messages ===")
    print(clean_df[["label", "message", "clean_message"]].head(5).to_string(index=False))
