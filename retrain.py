from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


def load_dataset(path: Path):
    rows = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            text = (row.get("text") or "").strip()
            tone = (row.get("tone") or "").strip().lower()
            if text and tone:
                rows.append((text, tone))
    return rows


def main():
    data_path = Path(__file__).parent / "data" / "tone_training_data.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    rows = load_dataset(data_path)
    X = [text for text, _ in rows]
    y = [tone for _, tone in rows]

    model_bank = {
        "word_lr": Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 3), lowercase=True)),
                ("clf", LogisticRegression(max_iter=800, class_weight="balanced")),
            ]
        ),
        "char_lr": Pipeline(
            [
                ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 6), lowercase=True)),
                ("clf", LogisticRegression(max_iter=900, class_weight="balanced")),
            ]
        ),
        "word_nb": Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
                ("clf", ComplementNB(alpha=0.25)),
            ]
        ),
        "svm_cal": Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
                ("clf", CalibratedClassifierCV(estimator=LinearSVC(C=1.3), cv=3)),
            ]
        ),
        "sgd_cal": Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
                ("clf", CalibratedClassifierCV(estimator=SGDClassifier(loss="hinge", alpha=1e-4, max_iter=2000), cv=3)),
            ]
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    print(f"Rows: {len(rows)}")
    print("\n5-fold CV leaderboard")
    print("-" * 56)
    print(f"{'Model':<12}{'Accuracy':>12}{'Macro F1':>14}{'Fit Time(s)':>14}")
    print("-" * 56)

    leaderboard = []
    for name, model in model_bank.items():
        scores = cross_validate(
            model,
            X,
            y,
            cv=cv,
            scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"},
            n_jobs=1,
            return_train_score=False,
        )
        acc = float(np.mean(scores["test_accuracy"]))
        f1 = float(np.mean(scores["test_f1_macro"]))
        fit_time = float(np.mean(scores["fit_time"]))
        leaderboard.append((name, acc, f1))
        print(f"{name:<12}{acc:>12.4f}{f1:>14.4f}{fit_time:>14.3f}")

    best_name, _, _ = max(leaderboard, key=lambda item: (item[2], item[1]))
    print("-" * 56)
    print(f"Best model by macro F1: {best_name}")

    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    final_model = model_bank[best_name]
    final_model.fit(x_train, y_train)
    y_pred = final_model.predict(x_test)

    print("\nHoldout classification report")
    print(classification_report(y_test, y_pred, digits=3))
    print("Tone distribution:")

    counts = {}
    for _, tone in rows:
        counts[tone] = counts.get(tone, 0) + 1
    for tone, count in sorted(counts.items()):
        print(f" - {tone}: {count}")

    print("\nApp relearning remains automatic on startup from CSV.")
    print("To improve quality: add harder real-world examples, then restart Flask.")


if __name__ == "__main__":
    main()
