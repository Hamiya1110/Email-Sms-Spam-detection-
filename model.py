"""
model.py
--------
Handles Exploratory Data Analysis (EDA) visualizations, machine learning model
training, evaluation, saving/loading trained artifacts, and message prediction.

Models included:
1. Multinomial Naive Bayes (primary model - classic, fast, effective for text)
2. Logistic Regression (comparison model - strong linear baseline)

Usage (run from terminal to train, evaluate, and save models & charts):
    python model.py
"""

from collections import Counter
import json
import os
from typing import Dict, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from data_preprocessing import (
    BASE_DIR,
    clean_text,
    load_dataset,
    preprocess_dataframe,
    vectorize_text,
)

# -----------------------------------------------------------------------------
# Paths & Visual Styling
# -----------------------------------------------------------------------------
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

VECTORIZER_PATH = os.path.join(MODELS_DIR, "tfidf_vectorizer.joblib")
NB_MODEL_PATH = os.path.join(MODELS_DIR, "naive_bayes_model.joblib")
LR_MODEL_PATH = os.path.join(MODELS_DIR, "logistic_regression_model.joblib")
METRICS_PATH = os.path.join(MODELS_DIR, "evaluation_metrics.json")

HAM_COLOR = "#2E86AB"
SPAM_COLOR = "#D64550"

# Set a clean, readable Seaborn theme
sns.set_theme(style="whitegrid")


# -----------------------------------------------------------------------------
# 1. Exploratory Data Analysis (EDA) Chart Functions
# -----------------------------------------------------------------------------
def plot_class_distribution_bar(df: pd.DataFrame) -> plt.Figure:
    """Create a bar chart showing the count of Ham vs Spam messages."""
    counts = df["label"].value_counts().reindex(["ham", "spam"]).fillna(0)
    labels = ["Not Spam (Ham)", "Spam"]
    values = counts.values

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, values, color=[HAM_COLOR, SPAM_COLOR], width=0.55, edgecolor="white")
    ax.set_title("Distribution of Ham vs Spam Messages", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("Number of Messages")
    ax.set_ylim(0, max(values) * 1.15)

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(values) * 0.02,
            f"{int(val):,}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    fig.tight_layout()
    return fig


def plot_class_distribution_pie(df: pd.DataFrame) -> plt.Figure:
    """Create a pie chart showing the percentage of Ham vs Spam messages."""
    counts = df["label"].value_counts().reindex(["ham", "spam"]).fillna(0)
    labels = ["Not Spam (Ham)", "Spam"]

    fig, ax = plt.subplots(figsize=(6, 4))
    wedges, texts, autotexts = ax.pie(
        counts.values,
        labels=labels,
        autopct="%1.1f%%",
        startangle=140,
        colors=[HAM_COLOR, SPAM_COLOR],
        explode=(0, 0.06),
        textprops={"fontsize": 11},
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
    )
    for autotext in autotexts:
        autotext.set_color("white")
        autotext.set_fontweight("bold")

    ax.set_title("Ham vs Spam Percentage Share", fontsize=13, fontweight="bold", pad=12)
    fig.tight_layout()
    return fig


def plot_message_length_distribution(df: pd.DataFrame) -> plt.Figure:
    """Compare character length distributions of Ham and Spam messages."""
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(
        data=df[df["label"] == "ham"],
        x="char_length",
        bins=40,
        color=HAM_COLOR,
        alpha=0.55,
        label="Not Spam (Ham)",
        ax=ax,
    )
    sns.histplot(
        data=df[df["label"] == "spam"],
        x="char_length",
        bins=40,
        color=SPAM_COLOR,
        alpha=0.70,
        label="Spam",
        ax=ax,
    )
    ax.set_title("Message Length Distribution (Characters)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Message Length (characters)")
    ax.set_ylabel("Frequency")
    ax.set_xlim(0, 350)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_top_words(df: pd.DataFrame, label: str = "spam", top_n: int = 10) -> plt.Figure:
    """Create a horizontal bar chart of the most frequent cleaned words."""
    subset = df[df["label"] == label]["clean_message"]
    words = " ".join(subset).split()
    most_common = Counter(words).most_common(top_n)

    if not most_common:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "No words available", ha="center", va="center")
        return fig

    top_words_list, top_counts = zip(*reversed(most_common))
    color = SPAM_COLOR if label == "spam" else HAM_COLOR
    title_label = "Spam" if label == "spam" else "Ham (Not Spam)"

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(top_words_list, top_counts, color=color, edgecolor="white")
    ax.set_title(f"Top {top_n} Frequent Words in {title_label} Messages", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Count")
    fig.tight_layout()
    return fig


# -----------------------------------------------------------------------------
# 2. Model Evaluation Chart Functions
# -----------------------------------------------------------------------------
def plot_confusion_matrix(cm: np.ndarray, model_name: str) -> plt.Figure:
    """Plot a clear Seaborn heatmap for a binary confusion matrix."""
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Ham (0)", "Spam (1)"],
        yticklabels=["Ham (0)", "Spam (1)"],
        annot_kws={"size": 13, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix - {model_name}", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    fig.tight_layout()
    return fig


def plot_model_comparison(metrics_dict: Dict[str, Dict]) -> plt.Figure:
    """Plot a grouped bar chart comparing evaluation metrics across models."""
    metric_keys = ["accuracy", "precision", "recall", "f1_score"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score"]

    model_names = list(metrics_dict.keys())
    x = np.arange(len(metric_labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    colors = ["#2E86AB", "#F18F01"]

    for i, name in enumerate(model_names):
        scores = [metrics_dict[name][k] * 100 for k in metric_keys]
        offset = (i - (len(model_names) - 1) / 2) * width
        bars = ax.bar(x + offset, scores, width, label=name, color=colors[i % len(colors)], edgecolor="white")
        for bar, score in zip(bars, scores):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                score + 0.6,
                f"{score:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    ax.set_title("Model Performance Comparison (%)", fontsize=13, fontweight="bold", pad=28)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(75, 106)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False)
    fig.tight_layout()
    return fig


# -----------------------------------------------------------------------------
# 3. Training, Evaluation & Saving Pipeline
# -----------------------------------------------------------------------------
def evaluate_model(model, X_test_tfidf, y_test) -> Tuple[Dict, str]:
    """Compute Accuracy, Precision, Recall, F1-score, and Confusion Matrix."""
    y_pred = model.predict(X_test_tfidf)
    cm = confusion_matrix(y_test, y_pred)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "test_samples": int(len(y_test)),
    }
    report = classification_report(
        y_test, y_pred, target_names=["Ham (0)", "Spam (1)"], digits=4
    )
    return metrics, report


def train_and_save_models(
    test_size: float = 0.2,
    random_state: int = 42,
    save_plots: bool = True,
) -> Dict:
    """
    Full ML training pipeline:
    1. Load and clean the SMS Spam Collection dataset.
    2. Split data into stratified train (80%) and test (20%) sets.
    3. Convert text to TF-IDF features (fitted on training data only).
    4. Train Multinomial Naive Bayes and Logistic Regression models.
    5. Evaluate both models and save artifacts to models/ and outputs/.
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    # Step 1: Load & preprocess data
    raw_df = load_dataset()
    clean_df, data_summary = preprocess_dataframe(raw_df)

    # Step 2: Train-test split (stratify keeps the same spam/ham ratio in both sets)
    X = clean_df["clean_message"]
    y = clean_df["label_num"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Step 3: TF-IDF vectorization
    vectorizer, X_train_tfidf, X_test_tfidf = vectorize_text(
        X_train, X_test, max_features=3000
    )

    # Step 4: Initialize and train models
    nb_model = MultinomialNB()
    nb_model.fit(X_train_tfidf, y_train)

    lr_model = LogisticRegression(max_iter=1000, random_state=random_state)
    lr_model.fit(X_train_tfidf, y_train)

    # Step 5: Evaluate models
    nb_metrics, nb_report = evaluate_model(nb_model, X_test_tfidf, y_test)
    lr_metrics, lr_report = evaluate_model(lr_model, X_test_tfidf, y_test)

    results = {
        "data_summary": data_summary,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "vocabulary_size": int(len(vectorizer.vocabulary_)),
        "models": {
            "Naive Bayes": nb_metrics,
            "Logistic Regression": lr_metrics,
        },
        "reports": {
            "Naive Bayes": nb_report,
            "Logistic Regression": lr_report,
        },
    }

    # Step 6: Save trained vectorizer, models, and metrics
    joblib.dump(vectorizer, VECTORIZER_PATH)
    joblib.dump(nb_model, NB_MODEL_PATH)
    joblib.dump(lr_model, LR_MODEL_PATH)

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Step 7: Save EDA and evaluation charts as PNG images
    if save_plots:
        plot_specs = [
            (plot_class_distribution_bar(clean_df), "class_distribution_bar.png"),
            (plot_class_distribution_pie(clean_df), "class_distribution_pie.png"),
            (plot_message_length_distribution(clean_df), "message_length_distribution.png"),
            (plot_top_words(clean_df, label="spam"), "top_spam_words.png"),
            (plot_top_words(clean_df, label="ham"), "top_ham_words.png"),
            (
                plot_confusion_matrix(np.array(nb_metrics["confusion_matrix"]), "Naive Bayes"),
                "confusion_matrix_naive_bayes.png",
            ),
            (
                plot_confusion_matrix(np.array(lr_metrics["confusion_matrix"]), "Logistic Regression"),
                "confusion_matrix_logistic_regression.png",
            ),
            (plot_model_comparison(results["models"]), "model_comparison.png"),
        ]
        for fig, filename in plot_specs:
            fig.savefig(os.path.join(OUTPUTS_DIR, filename), dpi=150, bbox_inches="tight")
            plt.close(fig)

    return results


# -----------------------------------------------------------------------------
# 4. Loading Saved Models & Predicting New Messages
# -----------------------------------------------------------------------------
def artifacts_exist() -> bool:
    """Check whether all saved model files already exist."""
    return all(
        os.path.exists(path)
        for path in [VECTORIZER_PATH, NB_MODEL_PATH, LR_MODEL_PATH, METRICS_PATH]
    )


def load_artifacts():
    """
    Load the saved TF-IDF vectorizer, both trained models, and evaluation
    metrics. Trains automatically if the files have not been generated yet.
    """
    if not artifacts_exist():
        train_and_save_models()

    vectorizer = joblib.load(VECTORIZER_PATH)
    models = {
        "Naive Bayes": joblib.load(NB_MODEL_PATH),
        "Logistic Regression": joblib.load(LR_MODEL_PATH),
    }
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics_data = json.load(f)

    return vectorizer, models, metrics_data


def predict_message(message: str, vectorizer, model) -> Dict:
    """
    Predict whether a user-entered email or SMS message is Spam or Not Spam.

    Returns a dictionary with the readable label, probability scores, and the
    cleaned version of the text so beginners can see how the model processed it.
    """
    cleaned = clean_text(message)
    features = vectorizer.transform([cleaned])
    prediction = int(model.predict(features)[0])

    # Extract class probabilities (index 0 = Ham, index 1 = Spam)
    probabilities = model.predict_proba(features)[0]
    ham_prob = float(probabilities[0])
    spam_prob = float(probabilities[1])
    is_spam = prediction == 1

    return {
        "is_spam": is_spam,
        "label": "Spam Message" if is_spam else "Not Spam Message",
        "confidence": (spam_prob if is_spam else ham_prob) * 100,
        "ham_probability": ham_prob * 100,
        "spam_probability": spam_prob * 100,
        "cleaned_text": cleaned,
    }


# -----------------------------------------------------------------------------
# Standalone Execution (Training & Summary Printout)
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    print("Training Email & SMS Spam Detection models...\n")
    output = train_and_save_models(save_plots=True)

    summary = output["data_summary"]
    print("=== Dataset Summary ===")
    print(f"Raw messages:          {summary['raw_rows']:,}")
    print(f"Missing values found:  {summary['missing_values_found']}")
    print(f"Duplicates removed:    {summary['duplicate_rows_removed']:,}")
    print(f"Cleaned messages:      {summary['cleaned_rows']:,}")
    print(f"  Ham (Not Spam):      {summary['ham_count']:,} ({summary['ham_percentage']}%)")
    print(f"  Spam:                {summary['spam_count']:,} ({summary['spam_percentage']}%)")
    print(f"Train / Test split:    {output['train_samples']:,} / {output['test_samples']:,}")
    print(f"TF-IDF features used:  {output['vocabulary_size']:,}")

    print("\n=== Model Evaluation Results ===")
    print(f"{'Model':<22} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1-Score':>10}")
    print("-" * 64)
    for model_name, m in output["models"].items():
        print(
            f"{model_name:<22} "
            f"{m['accuracy'] * 100:>9.2f}% "
            f"{m['precision'] * 100:>9.2f}% "
            f"{m['recall'] * 100:>9.2f}% "
            f"{m['f1_score'] * 100:>9.2f}%"
        )

    for model_name, report in output["reports"].items():
        print(f"\n--- Classification Report: {model_name} ---")
        print(report)

    print("=== Sample Predictions (Naive Bayes) ===")
    vec, loaded_models, _ = load_artifacts()
    sample_messages = [
        "Congratulations! You have won a FREE $1,000 gift card. Click http://claim-now.example to claim!",
        "Hey, are we still meeting at the coffee shop at 5 pm today?",
        "URGENT: Your bank account needs verification. Call 09061701461 immediately to claim your refund.",
        "Please find the updated internship project report attached for tomorrow's review.",
    ]
    for msg in sample_messages:
        res = predict_message(msg, vec, loaded_models["Naive Bayes"])
        print(f"[{res['label']} | {res['confidence']:.1f}%] {msg}")

    print(f"\nSaved models to: {MODELS_DIR}")
    print(f"Saved charts to: {OUTPUTS_DIR}")
