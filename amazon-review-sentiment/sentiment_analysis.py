"""
Amazon Product Review Sentiment Analysis
Week 3 internship project - Codomax Digital Solutions

Pipeline:
  1. Load reviews (text + star rating) with pandas
  2. Label: rating >= 4 -> positive (1), rating <= 2 -> negative (0), 3 stars dropped
  3. Clean text with a small regex-based function
  4. Convert text to numerical features with TF-IDF (unigrams + bigrams)
  5. Split into train / test sets (stratified)
  6. Train a Logistic Regression classifier with scikit-learn
  7. Evaluate with accuracy, F1-score, confusion matrix
  8. Save the model and predict sentiment for new reviews

Usage:
  python sentiment_analysis.py                  # uses data/reviews.csv
  python sentiment_analysis.py path/to/file.csv
"""

import re
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split

# ---- Configuration -------------------------------------------------------
DATA_PATH = sys.argv[1] if len(sys.argv) > 1 else "data/reviews.csv"
TEXT_COL = "review_text"   # change these two if your dataset uses other names
RATING_COL = "rating"      # e.g. "Text" and "Score" in some Kaggle datasets
MODEL_PATH = "models/sentiment_model.joblib"
RANDOM_STATE = 42


# ---- Step 1 & 2: load and label -----------------------------------------
def load_and_label(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[[TEXT_COL, RATING_COL]].dropna()
    df[RATING_COL] = pd.to_numeric(df[RATING_COL], errors="coerce")
    df = df.dropna(subset=[RATING_COL])
    # Neutral (3-star) reviews are ambiguous for a binary positive/negative task
    df = df[df[RATING_COL] != 3].copy()
    df["label"] = (df[RATING_COL] >= 4).astype(int)  # 1 = positive, 0 = negative
    return df


# ---- Step 3: clean text --------------------------------------------------
def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"<.*?>", " ", text)                  # HTML tags
    text = re.sub(r"http\S+|www\.\S+", " ", text)       # URLs
    text = re.sub(r"[^a-z\s']", " ", text)              # keep letters only
    text = re.sub(r"\s+", " ", text).strip()            # extra whitespace
    return text


def main() -> None:
    # Step 1-2
    df = load_and_label(DATA_PATH)
    print(f"Loaded {len(df)} labelled reviews from {DATA_PATH}")
    counts = np.bincount(df["label"].values, minlength=2)
    print(f"Negative: {counts[0]}  Positive: {counts[1]}\n")

    # Step 3
    df["clean_text"] = df[TEXT_COL].apply(clean_text)
    df = df[df["clean_text"].str.len() > 0]

    X = df["clean_text"]
    y = df["label"]

    # Step 5: train / test split (stratified keeps class ratio in both sets)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # Step 4: text -> numbers. Bigrams let the model see "not good" as one unit.
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Step 6: train classifier
    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(X_train_vec, y_train)

    # Step 7: evaluate
    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, pos_label=1)

    print("=== Evaluation on test set ===")
    print(f"Accuracy : {acc:.3f}")
    print(f"F1-score : {f1:.3f}  (positive class)\n")
    print("Confusion matrix (rows = actual, cols = predicted; 0 = neg, 1 = pos):")
    print(confusion_matrix(y_test, y_pred), "\n")
    print(classification_report(y_test, y_pred, target_names=["Negative", "Positive"]))

    # Step 8: save model and predict on new reviews
    joblib.dump({"vectorizer": vectorizer, "model": model}, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}\n")

    new_reviews = [
        "This blender is powerful and easy to clean. Love it!",
        "Arrived broken and the seller ignored my emails.",
        "It is okay, nothing special but it does the job.",
    ]
    print("=== Predictions on new reviews ===")
    for review in new_reviews:
        vec = vectorizer.transform([clean_text(review)])
        pred = model.predict(vec)[0]
        prob = model.predict_proba(vec)[0][pred]
        label = "Positive" if pred == 1 else "Negative"
        print(f"[{label} {prob:.2f}] {review}")


if __name__ == "__main__":
    main()
