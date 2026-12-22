# Email and SMS Spam Detection Using Python

A beginner-friendly AI/ML internship project (3 weeks) that classifies an **email or SMS message** as **Spam Message** or **Not Spam Message (Ham)** using Python, Scikit-learn, TF-IDF vectorization, and an interactive Streamlit web interface.

---

## Project Objective

Build a simple, clean, and understandable machine learning application that automatically detects unwanted spam messages while avoiding deep learning or overly complex algorithms.

**Technologies Used:**
- **Python 3.12** — Core programming language
- **Pandas** — Loading, cleaning, and analyzing the dataset
- **NumPy** — Numerical operations and array handling
- **Matplotlib & Seaborn** — EDA charts and confusion matrix heatmaps
- **Scikit-learn** — TF-IDF vectorization, train/test split, Naive Bayes, Logistic Regression, and evaluation metrics
- **Joblib** — Saving and loading trained models
- **Streamlit** — Interactive web user interface

---

## Project Structure

```text
email-sms-spam-detection/
├── data/
│   ├── SMSSpamCollection          # Public UCI SMS Spam Collection dataset (tab-separated)
│   └── readme                     # Original dataset description from UCI
├── models/                        # Created automatically when running model.py
│   ├── tfidf_vectorizer.joblib    # Fitted TF-IDF vectorizer (3,000 features)
│   ├── naive_bayes_model.joblib   # Trained Multinomial Naive Bayes model
│   ├── logistic_regression_model.joblib # Trained Logistic Regression model
│   └── evaluation_metrics.json    # Saved metrics, reports, and confusion matrices
├── outputs/                       # Created automatically when running model.py
│   ├── class_distribution_bar.png
│   ├── class_distribution_pie.png
│   ├── message_length_distribution.png
│   ├── top_spam_words.png
│   ├── top_ham_words.png
│   ├── confusion_matrix_naive_bayes.png
│   ├── confusion_matrix_logistic_regression.png
│   └── model_comparison.png
├── data_preprocessing.py          # Step 1: Load, clean, inspect, and vectorize data
├── model.py                       # Step 2: EDA plots, train/evaluate models, predict
├── app.py                         # Step 3: Streamlit web interface
├── requirements.txt               # Python dependencies
└── README.md                      # Full project documentation
```

---

## Explanation of Each File & Major Code Sections

### 1. `data_preprocessing.py`
Prepares raw text messages so machine learning models can understand them:
- **Dataset Download & Loading (`download_dataset`, `load_dataset`)**: Reads the public UCI `SMSSpamCollection` file using Pandas (and automatically downloads it if missing). Also supports common CSV variants like Kaggle's `spam.csv` (`v1`/`v2` or `label`/`message` columns).
- **Text Cleaning (`clean_text`)**:
  - Converts text to lowercase (`FREE` → `free`).
  - Normalizes common spam clues: URLs → `urltoken`, currency symbols (`$`, `£`, `€`) → `moneytoken`, and long phone-like numbers → `phonetoken`.
  - Removes punctuation, leftover digits, and common English stopwords using a lightweight built-in stopword list (no extra NLTK download required).
- **DataFrame Preprocessing (`preprocess_dataframe`)**: Handles missing values, removes duplicate messages, encodes labels (`ham` → `0`, `spam` → `1`), computes character length and word count for EDA, and builds a summary dictionary.
- **TF-IDF Vectorization (`create_tfidf_vectorizer`, `vectorize_text`)**: Uses `TfidfVectorizer(max_features=3000, ngram_range=(1, 2), sublinear_tf=True)`. Fits **only on the training set** to prevent data leakage, then transforms both train and test sets.

### 2. `model.py`
Creates charts, trains the classifiers, evaluates them, and provides a prediction helper:
- **EDA Charts**: Bar chart (`plot_class_distribution_bar`), pie chart (`plot_class_distribution_pie`), message length histogram (`plot_message_length_distribution`), and top 10 frequent words (`plot_top_words`).
- **Evaluation Charts**: Seaborn confusion matrix heatmap (`plot_confusion_matrix`) and side-by-side model comparison chart (`plot_model_comparison`).
- **Training Pipeline (`train_and_save_models`)**:
  - Splits cleaned data into **80% training (4,128)** and **20% testing (1,032)** using stratified sampling so both sets preserve the same Spam/Ham ratio.
  - Trains **Multinomial Naive Bayes** (`MultinomialNB`) as the primary model.
  - Trains **Logistic Regression** (`LogisticRegression`) as an optional comparison model.
  - Evaluates both models using Accuracy, Precision, Recall, F1-Score, Confusion Matrix, and Classification Report.
  - Saves models to `models/` and PNG charts to `outputs/`.
- **Inference Helper (`load_artifacts`, `predict_message`)**: Loads saved models and returns the label (`"Spam Message"` or `"Not Spam Message"`), confidence probabilities, and cleaned text for any user input.

### 3. `app.py`
Builds a clean, beginner-friendly **Streamlit** web application organized into four tabs:
- **Predict Message**: Text box, sample buttons (SMS Spam, Email Spam, Normal SMS, Normal Email), **Predict** button, clear **Spam Message / Not Spam Message** result banner, probability progress bars, and an expandable view showing how the text was cleaned.
- **Dataset & EDA**: Summary metric cards, Ham vs Spam bar and pie charts, message length histogram, top frequent words charts, and a preview table of the cleaned dataset.
- **Model Evaluation**: Metrics comparison table, grouped bar chart, side-by-side confusion matrix heatmaps, full classification reports, and a beginner-friendly guide to each metric.
- **About Project**: Project file summary and 3-week internship roadmap.

### 4. `requirements.txt`
Lists the minimum required Python libraries (`pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `streamlit`, `joblib`).

### 5. `README.md`
Explains the entire project, dataset, results, setup steps, and 3-week internship plan.

---

## Dataset Information

- **Name**: SMS Spam Collection v.1 (UCI Machine Learning Repository)
- **Source**: [UCI ML Repository — SMS Spam Collection](https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip)
- **Format**: Tab-separated file (`label \t message`), no header row.
- **Auto-download**: Included in `data_preprocessing.py`. If `data/SMSSpamCollection` is not present, running `python model.py` or `streamlit run app.py` downloads it automatically.

### Dataset Summary (After Preprocessing)

| Metric | Value |
| --- | ---: |
| Raw messages | 5,574 |
| Missing values found | 0 |
| Duplicate messages removed | 414 |
| Cleaned unique messages | 5,160 |
| Not Spam (`ham`) messages | 4,518 (87.56%) |
| Spam (`spam`) messages | 642 (12.44%) |
| Average `ham` length / words | 70.9 chars / 14.2 words |
| Average `spam` length / words | 137.4 chars / 23.7 words |
| Train / Test split (80/20 stratified) | 4,128 / 1,032 |
| TF-IDF vocabulary features | 3,000 |

---

## Model Evaluation Results

Evaluated on **1,032 unseen test messages** (904 Ham, 128 Spam):

| Model | Accuracy | Precision (Spam) | Recall (Spam) | F1-Score (Spam) |
| --- | ---: | ---: | ---: | ---: |
| **Multinomial Naive Bayes** | **97.97%** | 99.08% | **84.38%** | **91.14%** |
| **Logistic Regression** | 97.77% | **100.00%** | 82.03% | 90.13% |

### Confusion Matrices

**Multinomial Naive Bayes**
- True Ham predicted as Ham (TN): **903**
- True Ham predicted as Spam (FP): **1**
- True Spam predicted as Ham (FN): **20**
- True Spam predicted as Spam (TP): **108**

**Logistic Regression**
- True Ham predicted as Ham (TN): **904**
- True Ham predicted as Spam (FP): **0**
- True Spam predicted as Ham (FN): **23**
- True Spam predicted as Spam (TP): **105**

### Sample Predictions (Naive Bayes)

| Input Message | Prediction | Confidence |
| --- | --- | ---: |
| *"Congratulations! You have won a FREE $1,000 gift card. Click http://claim-now.example to claim!"* | **Spam Message** | 95.2% |
| *"Hey, are we still meeting at the coffee shop at 5 pm today?"* | **Not Spam Message** | 99.0% |
| *"URGENT: Your bank account needs verification. Call 09061701461 immediately to claim your refund."* | **Spam Message** | 93.0% |
| *"Please find the updated internship project report attached for tomorrow's review."* | **Not Spam Message** | 90.9% |

> **Why Naive Bayes works well here:** It is fast, simple, mathematically grounded in word probabilities, and handles sparse TF-IDF matrices naturally. Both models achieve near-100% precision (almost zero false alarms on legitimate messages).

---

## How to Install and Run

### 1. Open the project folder
```bash
cd email-sms-spam-detection
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. (Optional) Verify preprocessing only
```bash
python data_preprocessing.py
```

### 4. Train models and generate EDA & evaluation charts
```bash
python model.py
```
This trains both models, prints evaluation metrics and sample predictions, saves models to `models/`, and saves charts to `outputs/`.

### 5. Launch the Streamlit web application
```bash
streamlit run app.py
```
If `streamlit` is not on your Windows `PATH`, run:
```bash
python -m streamlit run app.py
```
Then open the local URL shown in your terminal (usually `http://localhost:8501`).

---

## 3-Week Internship Roadmap

| Week | Focus | Deliverables |
| --- | --- | --- |
| **Week 1** | Data Understanding & EDA | Download UCI SMS Spam Collection dataset, inspect missing/duplicate rows, build bar chart, pie chart, message length histogram, and top word charts. |
| **Week 2** | NLP Preprocessing & ML Models | Implement `clean_text()` and TF-IDF vectorization, split data (80/20 stratified), train Naive Bayes & Logistic Regression, evaluate with Accuracy, Precision, Recall, F1-Score, and Confusion Matrix. |
| **Week 3** | Web App & Documentation | Build Streamlit UI (`app.py`), test real SMS and email examples, save trained models and charts, and finalize `README.md` for internship presentation. |

---

## Notes & Limitations

- The dataset primarily consists of SMS messages; very long HTML/marketing emails may occasionally have slightly different vocabulary patterns. Normalizing URLs, currency symbols, and phone numbers helps the model generalize well to common email spam too.
- The dataset is imbalanced (87.56% Ham vs 12.44% Spam), which is why evaluating **Precision, Recall, and F1-Score** alongside Accuracy is important.
