from __future__ import annotations

import csv
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from tone_engine import ToneEngine

CANONICAL_TONES = ("friendly", "aggressive", "dry", "flirtatious", "neutral")
LABEL_ALIASES = {
    "passive_aggressive": "aggressive",
    "sarcastic": "aggressive",
    "emotional": "neutral",
}
ENSEMBLE_WEIGHTS = {
    "word_lr": 0.24,
    "char_lr": 0.32,
    "word_nb": 0.12,
    "svm_cal": 0.16,
    "sgd_cal": 0.09,
    "style_model": 0.07,
}


def normalize_tone(tone: str) -> str:
    cleaned = tone.strip().lower()
    return LABEL_ALIASES.get(cleaned, cleaned)


def load_dataset(path: Path) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            text = (row.get("text") or "").strip()
            tone = normalize_tone(row.get("tone") or "")
            if text and tone in CANONICAL_TONES:
                rows.append((text, tone))
    return rows


def build_model_bank() -> dict[str, Pipeline]:
    return {
        "word_lr": Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 3), lowercase=True, min_df=1)),
                ("clf", LogisticRegression(max_iter=800, class_weight="balanced")),
            ]
        ),
        "char_lr": Pipeline(
            [
                ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 6), lowercase=True, min_df=1)),
                ("clf", LogisticRegression(max_iter=900, class_weight="balanced")),
            ]
        ),
        "word_nb": Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True, min_df=1)),
                ("clf", ComplementNB(alpha=0.25)),
            ]
        ),
        "svm_cal": Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True, min_df=1)),
                ("clf", CalibratedClassifierCV(estimator=LinearSVC(C=1.3), cv=3)),
            ]
        ),
        "sgd_cal": Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True, min_df=1)),
                (
                    "clf",
                    CalibratedClassifierCV(
                        estimator=SGDClassifier(loss="hinge", alpha=1e-4, max_iter=2000),
                        cv=3,
                    ),
                ),
            ]
        ),
    }


def ensemble_predict(
    model_bank: dict[str, Pipeline],
    texts: list[str],
    engine: ToneEngine,
) -> list[str]:
    labels = list(CANONICAL_TONES)
    predictions: list[str] = []
    for text in texts:
        combined = {tone: 0.001 for tone in labels}
        for name, model in model_bank.items():
            probs = model.predict_proba([text])[0]
            for label, prob in zip(model.classes_, probs):
                if label in combined:
                    combined[label] += ENSEMBLE_WEIGHTS[name] * float(prob)
        style = engine._style_probabilities(text)
        for tone in labels:
            combined[tone] += ENSEMBLE_WEIGHTS["style_model"] * style[tone]
        total = sum(combined.values()) or 1.0
        combined = {k: v / total for k, v in combined.items()}
        predictions.append(max(combined, key=combined.get))
    return predictions


def evaluate_rewrite_rankers(engine: ToneEngine) -> None:
    features, pairs, labels = engine._build_rewrite_ranker_dataset()
    print(f"Rewrite training rows: {len(labels)} (CSV + synthetic + hard negatives)")

    if len(labels) < 12 or len(set(labels.tolist())) < 2:
        print("Not enough rewrite rows for evaluation.")
        return

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    feature_scores = cross_validate(
        LogisticRegression(max_iter=900, class_weight="balanced"),
        features,
        labels,
        cv=cv,
        scoring={"accuracy": "accuracy", "f1": "f1"},
        n_jobs=1,
    )
    feat_acc = float(np.mean(feature_scores["test_accuracy"]))
    feat_f1 = float(np.mean(feature_scores["test_f1"]))

    pair_clf = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True, min_df=1, max_features=6000)),
            ("clf", LogisticRegression(max_iter=900, class_weight="balanced")),
        ]
    )
    pair_scores = cross_validate(
        pair_clf,
        pairs,
        labels,
        cv=cv,
        scoring={"accuracy": "accuracy", "f1": "f1"},
        n_jobs=1,
    )
    pair_acc = float(np.mean(pair_scores["test_accuracy"]))
    pair_f1 = float(np.mean(pair_scores["test_f1"]))

    print(f"Feature ranker 5-fold CV: accuracy {feat_acc:.4f} | F1 {feat_f1:.4f}")
    print(f"Pair ranker 5-fold CV:    accuracy {pair_acc:.4f} | F1 {pair_f1:.4f}")

    if feat_acc > 0.97 and pair_acc > 0.97:
        print(
            "Note: Very high rewrite scores often mean easy synthetic negatives. "
            "Add harder rows to data/rewrite_training_data.csv."
        )

    rw_x_train, rw_x_test, rw_y_train, rw_y_test = train_test_split(
        features, labels, test_size=0.2, random_state=42, stratify=labels
    )
    ranker = engine.rewrite_feature_ranker
    ranker.fit(rw_x_train, rw_y_train)
    holdout_acc = accuracy_score(rw_y_test, ranker.predict(rw_x_test))
    holdout_auc = roc_auc_score(rw_y_test, ranker.predict_proba(rw_x_test)[:, 1])
    print(f"Feature ranker holdout:  accuracy {holdout_acc:.4f} | ROC-AUC {holdout_auc:.4f}")


def print_recommendations(rows: list[tuple[str, str]], best_name: str, ensemble_f1: float) -> None:
    counts = Counter(tone for _, tone in rows)
    print("\nQuality recommendations")
    print("-" * 56)
    min_count = min(counts.values()) if counts else 0
    if min_count < 25:
        print("- Add more examples for your weakest tone classes (aim for 25+ each).")
    if ensemble_f1 < 0.72:
        print("- Tone F1 is below target; add diverse real messages to tone_training_data.csv.")
    else:
        print("- Tone ensemble quality is solid for local inference.")
    print(f"- Production ensemble favors char_lr (weight {ENSEMBLE_WEIGHTS['char_lr']}); best single model: {best_name}.")
    print("- Add rewrite good/bad pairs to data/rewrite_training_data.csv, then restart Flask.")


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.metrics")

    data_path = Path(__file__).parent / "data" / "tone_training_data.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    rows = load_dataset(data_path)
    if len(rows) < 30:
        raise ValueError("Need at least 30 labeled rows after normalization.")

    X = [text for text, _ in rows]
    y = [tone for _, tone in rows]
    model_bank = build_model_bank()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    print(f"Rows: {len(rows)} (canonical tones: {', '.join(CANONICAL_TONES)})")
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
    print(f"Best single model by macro F1: {best_name}")

    print("\nFitting ensemble components for holdout evaluation...")
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    for model in model_bank.values():
        model.fit(x_train, y_train)

    print("Loading tone engine (trains tone + rewrite ML from CSV)...")
    engine = ToneEngine()
    y_pred = ensemble_predict(model_bank, x_test, engine)
    ensemble_acc = accuracy_score(y_test, y_pred)
    ensemble_f1 = f1_score(y_test, y_pred, average="macro")
    print(f"Weighted ensemble holdout: accuracy {ensemble_acc:.4f} | macro F1 {ensemble_f1:.4f}")

    print("\nHoldout classification report (ensemble, 5 canonical tones)")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=list(CANONICAL_TONES),
            zero_division=0,
            digits=3,
        )
    )

    print("Tone distribution:")
    for tone, count in sorted(Counter(y).items()):
        print(f" - {tone}: {count}")

    print("\nRewrite ML ranker evaluation")
    print("-" * 56)
    evaluate_rewrite_rankers(engine)

    print_recommendations(rows, best_name, ensemble_f1)
    print("\nDone. Restart Flask to load relearned models from CSV:")
    print("  source .venv/bin/activate && python app.py")


if __name__ == "__main__":
    main()
