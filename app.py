"""
app.py
------
Simple and clean Streamlit web application for:
"Email and SMS Spam Detection Using Python"

Features:
1. Interactive Spam Predictor (enter any email or SMS and click Predict).
2. Exploratory Data Analysis (bar chart, pie chart, message lengths, top words).
3. Model Evaluation (metrics comparison, confusion matrices, classification report).
4. Project overview and 3-week internship summary.

Run with:
    streamlit run app.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from data_preprocessing import load_dataset, preprocess_dataframe
from model import (
    load_artifacts,
    plot_class_distribution_bar,
    plot_class_distribution_pie,
    plot_confusion_matrix,
    plot_message_length_distribution,
    plot_model_comparison,
    plot_top_words,
    predict_message,
)

# -----------------------------------------------------------------------------
# Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Email & SMS Spam Detection",
    page_icon="📧",
    layout="wide",
    initial_sidebar_state="expanded",
)


# -----------------------------------------------------------------------------
# Cached Data & Model Loading (keeps the UI fast)
# -----------------------------------------------------------------------------
@st.cache_resource
def get_trained_artifacts():
    """Load TF-IDF vectorizer, trained models, and evaluation metrics."""
    return load_artifacts()


@st.cache_data
def get_dataset():
    """Load and preprocess the SMS Spam Collection dataset for EDA."""
    raw_df = load_dataset()
    clean_df, summary = preprocess_dataframe(raw_df)
    return clean_df, summary


vectorizer, models, metrics_data = get_trained_artifacts()
clean_df, data_summary = get_dataset()


# -----------------------------------------------------------------------------
# Sample Messages for Quick Testing
# -----------------------------------------------------------------------------
SAMPLE_MESSAGES = {
    "SMS Spam Example": (
        "WINNER!! As a valued customer you have been selected to receive a "
        "£900 prize reward! To claim call 09061701461. Valid 12 hours only."
    ),
    "Email Spam Example": (
        "URGENT: Claim your FREE $1,000 bonus cash now! Visit "
        "http://free-bonus-offer.example before midnight. Limited time offer!"
    ),
    "Normal SMS Example": (
        "Hey! I am running about 10 minutes late. Can we meet near the library?"
    ),
    "Normal Email Example": (
        "Hi team, please find the weekly meeting notes attached. "
        "Let me know if you have any feedback before Friday."
    ),
}


# -----------------------------------------------------------------------------
# Sidebar Controls
# -----------------------------------------------------------------------------
with st.sidebar:
    st.title("📧 Spam Detector")
    st.caption("3-Week AI/ML Internship Project using Python & Scikit-learn")
    st.divider()

    selected_model_name = st.radio(
        "Choose Classification Model",
        options=["Naive Bayes", "Logistic Regression"],
        index=0,
        help="Multinomial Naive Bayes is the primary model; Logistic Regression is included for comparison.",
    )
    selected_model = models[selected_model_name]

    st.divider()
    st.subheader("Quick Dataset Stats")
    st.write(f"**Cleaned Messages:** {data_summary['cleaned_rows']:,}")
    st.write(f"**Not Spam (Ham):** {data_summary['ham_count']:,} ({data_summary['ham_percentage']}%)")
    st.write(f"**Spam:** {data_summary['spam_count']:,} ({data_summary['spam_percentage']}%)")

    model_acc = metrics_data["models"][selected_model_name]["accuracy"] * 100
    st.metric(f"{selected_model_name} Accuracy", f"{model_acc:.2f}%")


# -----------------------------------------------------------------------------
# Main Header
# -----------------------------------------------------------------------------
st.title("Email and SMS Spam Detection Using Python")
st.write(
    "A beginner-friendly machine learning web application that classifies "
    "email and SMS messages as **Spam Message** or **Not Spam Message (Ham)** "
    "using **TF-IDF** features and **Scikit-learn**."
)

tab_predict, tab_eda, tab_eval, tab_about = st.tabs(
    ["🔍 Predict Message", "📊 Dataset & EDA", "📈 Model Evaluation", "ℹ️ About Project"]
)


# -----------------------------------------------------------------------------
# Tab 1: Interactive Spam Prediction
# -----------------------------------------------------------------------------
with tab_predict:
    st.subheader("Check an Email or SMS Message")
    st.write("Enter any message below or load a sample example to test the model.")

    # Initialize session state so sample buttons populate the text area cleanly
    if "message_input" not in st.session_state:
        st.session_state["message_input"] = ""

    st.caption("Try a sample message:")
    sample_cols = st.columns(len(SAMPLE_MESSAGES))
    for col, (label, text) in zip(sample_cols, SAMPLE_MESSAGES.items()):
        if col.button(label, width="stretch"):
            st.session_state["message_input"] = text

    user_message = st.text_area(
        "Message Text",
        key="message_input",
        height=150,
        placeholder="Type or paste an email or SMS message here...",
    )

    def clear_message():
        """Callback to clear the text area before widgets re-instantiate."""
        st.session_state["message_input"] = ""

    btn_col1, btn_col2, _ = st.columns([1.2, 1, 4])
    predict_clicked = btn_col1.button("Predict", type="primary", width="stretch")
    btn_col2.button("Clear", on_click=clear_message, width="stretch")

    if predict_clicked:
        if not user_message.strip():
            st.warning("Please enter an email or SMS message before clicking Predict.")
        else:
            result = predict_message(user_message, vectorizer, selected_model)

            st.divider()
            st.subheader("Prediction Result")

            if result["is_spam"]:
                st.error(f"### 🚨 Spam Message")
                st.write(
                    f"The **{selected_model_name}** model classified this as **Spam** "
                    f"with **{result['spam_probability']:.2f}%** confidence."
                )
            else:
                st.success(f"### ✅ Not Spam Message")
                st.write(
                    f"The **{selected_model_name}** model classified this as **Not Spam (Ham)** "
                    f"with **{result['ham_probability']:.2f}%** confidence."
                )

            # Simple probability breakdown
            prob_col1, prob_col2 = st.columns(2)
            with prob_col1:
                st.metric("Spam Probability", f"{result['spam_probability']:.2f}%")
                st.progress(min(max(result["spam_probability"] / 100.0, 0.0), 1.0))
            with prob_col2:
                st.metric("Not Spam (Ham) Probability", f"{result['ham_probability']:.2f}%")
                st.progress(min(max(result["ham_probability"] / 100.0, 0.0), 1.0))

            with st.expander("See how the text was cleaned before prediction"):
                st.write("**Original message:**")
                st.code(user_message, language=None)
                st.write("**Cleaned message (sent to TF-IDF Vectorizer):**")
                st.code(result["cleaned_text"] or "(empty after cleaning)", language=None)


# -----------------------------------------------------------------------------
# Tab 2: Exploratory Data Analysis (EDA)
# -----------------------------------------------------------------------------
with tab_eda:
    st.subheader("Exploratory Data Analysis (EDA)")
    st.write("Dataset used: **UCI SMS Spam Collection** (publicly available labeled SMS dataset).")

    # Key summary metric cards
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Raw Messages", f"{data_summary['raw_rows']:,}")
    m2.metric("Duplicates Removed", f"{data_summary['duplicate_rows_removed']:,}")
    m3.metric("Cleaned Messages", f"{data_summary['cleaned_rows']:,}")
    m4.metric("Ham (Not Spam)", f"{data_summary['ham_count']:,}")
    m5.metric("Spam", f"{data_summary['spam_count']:,}")

    st.divider()

    # Bar chart & Pie chart side by side
    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        fig_bar = plot_class_distribution_bar(clean_df)
        st.pyplot(fig_bar)
        plt.close(fig_bar)
    with chart_col2:
        fig_pie = plot_class_distribution_pie(clean_df)
        st.pyplot(fig_pie)
        plt.close(fig_pie)

    # Message length histogram
    st.subheader("Message Length Comparison")
    len_col1, len_col2, len_col3, len_col4 = st.columns(4)
    len_col1.metric("Avg Ham Length", f"{data_summary['avg_ham_length']} chars")
    len_col2.metric("Avg Spam Length", f"{data_summary['avg_spam_length']} chars")
    len_col3.metric("Avg Ham Words", f"{data_summary['avg_ham_words']} words")
    len_col4.metric("Avg Spam Words", f"{data_summary['avg_spam_words']} words")

    fig_len = plot_message_length_distribution(clean_df)
    st.pyplot(fig_len)
    plt.close(fig_len)

    # Top frequent words charts
    st.subheader("Most Common Words (After Text Cleaning)")
    word_col1, word_col2 = st.columns(2)
    with word_col1:
        fig_spam_words = plot_top_words(clean_df, label="spam", top_n=10)
        st.pyplot(fig_spam_words)
        plt.close(fig_spam_words)
    with word_col2:
        fig_ham_words = plot_top_words(clean_df, label="ham", top_n=10)
        st.pyplot(fig_ham_words)
        plt.close(fig_ham_words)

    st.subheader("Sample Cleaned Dataset")
    st.dataframe(
        clean_df[["label", "message", "clean_message", "char_length", "word_count"]].head(15),
        width="stretch",
    )


# -----------------------------------------------------------------------------
# Tab 3: Model Evaluation & Comparison
# -----------------------------------------------------------------------------
with tab_eval:
    st.subheader("Model Training & Evaluation Results")
    st.write(
        f"Training samples: **{metrics_data['train_samples']:,}** (80%) | "
        f"Testing samples: **{metrics_data['test_samples']:,}** (20%) | "
        f"TF-IDF features: **{metrics_data['vocabulary_size']:,}**"
    )

    # Comparison table
    rows = []
    for name, m in metrics_data["models"].items():
        rows.append(
            {
                "Model": name,
                "Accuracy (%)": round(m["accuracy"] * 100, 2),
                "Precision (%)": round(m["precision"] * 100, 2),
                "Recall (%)": round(m["recall"] * 100, 2),
                "F1-Score (%)": round(m["f1_score"] * 100, 2),
            }
        )
    comparison_df = pd.DataFrame(rows)
    st.dataframe(comparison_df, width="stretch", hide_index=True)

    # Model comparison bar chart
    fig_comp = plot_model_comparison(metrics_data["models"])
    st.pyplot(fig_comp)
    plt.close(fig_comp)

    # Confusion matrices side by side
    st.subheader("Confusion Matrices")
    cm_col1, cm_col2 = st.columns(2)
    with cm_col1:
        nb_cm = np.array(metrics_data["models"]["Naive Bayes"]["confusion_matrix"])
        fig_nb_cm = plot_confusion_matrix(nb_cm, "Naive Bayes")
        st.pyplot(fig_nb_cm)
        plt.close(fig_nb_cm)
    with cm_col2:
        lr_cm = np.array(metrics_data["models"]["Logistic Regression"]["confusion_matrix"])
        fig_lr_cm = plot_confusion_matrix(lr_cm, "Logistic Regression")
        st.pyplot(fig_lr_cm)
        plt.close(fig_lr_cm)

    with st.expander("View detailed classification reports"):
        for name, report in metrics_data["reports"].items():
            st.write(f"**{name}**")
            st.code(report, language=None)

    st.info(
        "**Beginner Metric Guide:** "
        "**Accuracy** = overall percentage of correct predictions. "
        "**Precision** = when the model says Spam, how often it is truly Spam. "
        "**Recall** = out of all actual Spam messages, how many the model caught. "
        "**F1-Score** = balanced average of Precision and Recall."
    )


# -----------------------------------------------------------------------------
# Tab 4: About Project
# -----------------------------------------------------------------------------
with tab_about:
    st.subheader("About This Project")
    st.write(
        "This project was built as a **3-week beginner AI/ML internship project** "
        "to demonstrate the end-to-end Natural Language Processing (NLP) workflow "
        "using simple, interpretable Python libraries."
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(
            """
            **Project Structure**
            - `data_preprocessing.py` — Loads dataset, removes duplicates/missing values, cleans text, builds TF-IDF features.
            - `model.py` — Creates EDA & evaluation charts, trains Naive Bayes and Logistic Regression, saves models.
            - `app.py` — Interactive Streamlit web application for prediction and visualization.
            - `requirements.txt` — List of Python packages required to run the project.
            - `README.md` — Complete documentation, setup guide, and internship timeline.
            """
        )
    with col_b:
        st.markdown(
            """
            **3-Week Internship Roadmap**
            - **Week 1:** Dataset collection, data cleaning, missing/duplicate handling, and EDA charts.
            - **Week 2:** Text cleaning, TF-IDF vectorization, training Naive Bayes & Logistic Regression, evaluation metrics.
            - **Week 3:** Building the Streamlit web app, testing real examples, and writing project documentation.
            """
        )
