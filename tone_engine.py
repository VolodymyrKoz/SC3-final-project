from __future__ import annotations

import csv
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


@dataclass
class ToneResult:
    tone: str
    confidence: float
    explanation: str
    probabilities: Dict[str, float]
    ml_breakdown: Dict[str, Dict[str, float]]


@dataclass
class RewritePlan:
    audience: str
    target_tone: str
    source_tone: str
    intent_kind: str
    formality: str
    is_question: bool
    has_urgency: bool
    deescalate: bool


@dataclass
class RewriteResult:
    rewritten_text: str
    ml_confidence: float
    source_tone: str
    target_tone: str
    audience: str
    candidates_scored: int


class ToneEngine:
    """
    Local multi-component AI:
    - Stacked ensemble tone classifier (4 models + style model + rules)
    - Context-aware rewrite planner (audience, intent, formality)
    - Semantic style transfer from similar training examples
    - Multi-candidate optimizer with clarity and intent preservation scoring
    - ML rewrite ranker (numeric features + TF-IDF pair classifier) trained locally at startup
    """

    def __init__(self) -> None:
        self.tones: List[str] = ["friendly", "aggressive", "dry", "flirtatious", "neutral"]
        self.audiences: List[str] = ["boss", "colleague", "friend", "family", "partner", "general"]
        self.dataset_path = Path(__file__).parent / "data" / "tone_training_data.csv"
        self.rewrite_dataset_path = Path(__file__).parent / "data" / "rewrite_training_data.csv"
        self.stop_words = set(ENGLISH_STOP_WORDS)
        self.stop_words.update({"im", "ive", "youre", "youve", "cant", "dont", "thats", "lets"})
        self.filler_words = {
            "like", "just", "really", "very", "literally", "actually", "basically", "um", "uh",
        }
        self.label_aliases = {
            "passive_aggressive": "aggressive",
            "sarcastic": "aggressive",
            "emotional": "neutral",
        }

        self.training_samples = self._build_training_samples()
        self.models = self._build_ensemble_models()
        self.memory_vectorizer, self.memory_matrix = self._build_memory_index()
        self.rule_keywords = self._build_rule_keywords()
        self.threat_patterns = [
            r"\bi want you to die\b",
            r"\byou should die\b",
            r"\bgo die\b",
            r"\bkill yourself\b",
            r"\bi will kill you\b",
            r"\bhope you die\b",
            r"\bdead to me\b",
            r"\bim going to kill you\b",
        ]
        self.toxic_patterns = [
            r"\bbitch\b",
            r"\bfuck\b",
            r"\bfucking\b",
            r"\basshole\b",
            r"\bmotherfucker\b",
            r"\bdumbass\b",
            r"\bnigga\b",
            r"\bnigger\b",
            r"\bslut\b",
            r"\bwhore\b",
            r"\bcunt\b",
        ]
        (
            self.rewrite_feature_ranker,
            self.rewrite_pair_vectorizer,
            self.rewrite_pair_ranker,
        ) = self._build_rewrite_rankers()

    def _build_rule_keywords(self) -> Dict[str, set]:
        return {
            "friendly": {"thanks", "appreciate", "please", "glad", "happy", "awesome", "great", "love", "cheers"},
            "aggressive": {"stupid", "hate", "idiot", "shut up", "ridiculous", "useless", "now", "immediately"},
            "dry": {"ok", "k", "fine", "sure", "noted", "received", "yep", "alright"},
            "flirtatious": {"cute", "hot", "gorgeous", "babe", "miss you", "xoxo", "darling", "handsome"},
        }

    def _build_training_samples(self) -> List[Tuple[str, str]]:
        base_samples: List[Tuple[str, str]] = [
            ("Thanks so much, you are amazing!", "friendly"),
            ("I really appreciate your help today", "friendly"),
            ("That sounds great, happy to do it", "friendly"),
            ("You did a fantastic job, thank you!", "friendly"),
            ("Super helpful response, appreciate you", "friendly"),
            ("What were you thinking?? This is ridiculous", "aggressive"),
            ("Do it now. I'm tired of repeating myself.", "aggressive"),
            ("This makes no sense and I'm annoyed", "aggressive"),
            ("Stop wasting my time and fix this now", "aggressive"),
            ("This is unacceptable", "aggressive"),
            ("ok", "dry"),
            ("Noted.", "dry"),
            ("Received. Will do.", "dry"),
            ("Fine.", "dry"),
            ("As discussed.", "dry"),
            ("Hey handsome, miss your smile", "flirtatious"),
            ("You look so cute today ;)", "flirtatious"),
            ("Thinking about you all day babe", "flirtatious"),
            ("Sweet dreams darling", "flirtatious"),
            ("You make me blush", "flirtatious"),
            ("Please review the document by 5 PM", "neutral"),
            ("I will send the update tomorrow morning", "neutral"),
            ("Can we discuss this later?", "neutral"),
            ("The package has been delivered", "neutral"),
            ("Please confirm your availability", "neutral"),
        ]
        base_samples.extend(self._load_csv_samples())
        return base_samples

    def _build_ensemble_models(self) -> Dict[str, Pipeline]:
        x_train = [text for text, _ in self.training_samples]
        y_train = [label for _, label in self.training_samples]

        models: Dict[str, Pipeline] = {}
        models["word_lr"] = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 3), lowercase=True, min_df=1)),
                ("clf", LogisticRegression(max_iter=800, class_weight="balanced")),
            ]
        )
        models["char_lr"] = Pipeline(
            [
                ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 6), lowercase=True, min_df=1)),
                ("clf", LogisticRegression(max_iter=900, class_weight="balanced")),
            ]
        )
        models["word_nb"] = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True, min_df=1)),
                ("clf", ComplementNB(alpha=0.25)),
            ]
        )
        models["svm_cal"] = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True, min_df=1)),
                (
                    "clf",
                    CalibratedClassifierCV(
                        estimator=LinearSVC(C=1.3),
                        cv=3,
                    ),
                ),
            ]
        )
        models["sgd_cal"] = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True, min_df=1)),
                (
                    "clf",
                    CalibratedClassifierCV(
                        estimator=SGDClassifier(loss="hinge", alpha=1e-4, max_iter=2000, tol=1e-3),
                        cv=3,
                    ),
                ),
            ]
        )

        for model in models.values():
            model.fit(x_train, y_train)
        return models

    def _build_memory_index(self) -> Tuple[TfidfVectorizer, np.ndarray]:
        texts = [text for text, _ in self.training_samples]
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, min_df=1)
        matrix = vectorizer.fit_transform(texts)
        return vectorizer, matrix

    def _load_csv_samples(self) -> List[Tuple[str, str]]:
        if not self.dataset_path.exists():
            return []
        loaded: List[Tuple[str, str]] = []
        with self.dataset_path.open("r", encoding="utf-8", newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            for row in reader:
                text = (row.get("text") or "").strip()
                tone = (row.get("tone") or "").strip().lower()
                tone = self.label_aliases.get(tone, tone)
                if text and tone in self.tones:
                    loaded.append((text, tone))
        return loaded

    def analyze(self, text: str) -> ToneResult:
        clean_text = text.strip()
        if not clean_text:
            return ToneResult(
                tone="neutral",
                confidence=0.0,
                explanation="No message was provided.",
                probabilities={tone: 0.0 for tone in self.tones},
                ml_breakdown={},
            )

        ensemble_probs, breakdown = self._ensemble_probabilities(clean_text)
        rule_probs, reasons = self._apply_rules(clean_text, ensemble_probs)
        best_tone = max(rule_probs, key=rule_probs.get)
        confidence = float(rule_probs[best_tone])

        return ToneResult(
            tone=best_tone,
            confidence=round(confidence, 4),
            explanation=self._build_explanation(best_tone, confidence, reasons),
            probabilities={k: round(v, 4) for k, v in rule_probs.items()},
            ml_breakdown=breakdown,
        )

    def rewrite(self, text: str, target_tone: str, audience: str = "general") -> RewriteResult:
        source_text = text.strip()
        target = target_tone if target_tone in self.tones else "neutral"
        recipient = audience if audience in self.audiences else "general"
        if not source_text:
            return RewriteResult(
                rewritten_text="",
                ml_confidence=0.0,
                source_tone="neutral",
                target_tone=target,
                audience=recipient,
                candidates_scored=0,
            )

        source_analysis = self.analyze(source_text)
        context = self._extract_context_profile(source_text, recipient)
        plan = self._build_rewrite_plan(source_analysis.tone, target, context)
        style_examples = self._retrieve_top_examples(source_text, target, top_k=5)

        candidates = self._generate_rewrite_candidates(
            source_text=source_text,
            plan=plan,
            style_examples=style_examples,
            context=context,
        )
        rewritten, ml_confidence = self._select_best_candidate(
            source_text, candidates, plan, context
        )
        return RewriteResult(
            rewritten_text=rewritten,
            ml_confidence=round(ml_confidence, 4),
            source_tone=source_analysis.tone,
            target_tone=target,
            audience=recipient,
            candidates_scored=len(candidates),
        )

    def _ensemble_probabilities(self, text: str) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
        model_weights = {
            "word_lr": 0.24,
            "char_lr": 0.32,
            "word_nb": 0.12,
            "svm_cal": 0.16,
            "sgd_cal": 0.09,
            "style_model": 0.07,
        }
        breakdown: Dict[str, Dict[str, float]] = {}
        combined = {tone: 0.001 for tone in self.tones}

        for name, model in self.models.items():
            probs = self._predict_from_model(model, text)
            breakdown[name] = {k: round(v, 4) for k, v in probs.items()}
            for tone in self.tones:
                combined[tone] += model_weights[name] * probs[tone]

        style_probs = self._style_probabilities(text)
        breakdown["style_model"] = {k: round(v, 4) for k, v in style_probs.items()}
        for tone in self.tones:
            combined[tone] += model_weights["style_model"] * style_probs[tone]

        return self._normalize(combined), breakdown

    def _predict_from_model(self, model: Pipeline, text: str) -> Dict[str, float]:
        probs = model.predict_proba([text])[0]
        labels = model.classes_
        out = {tone: 0.001 for tone in self.tones}
        for label, prob in zip(labels, probs):
            out[label] = float(prob)
        return self._normalize(out)

    def _style_probabilities(self, text: str) -> Dict[str, float]:
        lowered = text.lower()
        words = lowered.split()
        exclamations = text.count("!")
        question_marks = text.count("?")
        uppercase_ratio = self._uppercase_ratio(text)
        emoji_hits = sum(1 for e in [":)", "😊", "❤️", ";)", "😘", "😍"] if e in text)

        features = {tone: 0.2 for tone in self.tones}
        if exclamations >= 2 or uppercase_ratio > 0.33:
            features["aggressive"] += 0.45
        if len(words) <= 2:
            features["dry"] += 0.35
        if emoji_hits > 0:
            features["friendly"] += 0.2
            features["flirtatious"] += 0.35
        if any(w in lowered for w in ["thanks", "appreciate", "please", "kind"]):
            features["friendly"] += 0.25
        if any(w in lowered for w in ["deadline", "meeting", "attached", "document", "report"]):
            features["neutral"] += 0.25
        if question_marks >= 2:
            features["aggressive"] += 0.1
        if self._contains_toxic_language(lowered):
            features["aggressive"] += 0.95
            features["friendly"] = max(0.05, features["friendly"] - 0.2)
            features["flirtatious"] = max(0.05, features["flirtatious"] - 0.25)
            features["dry"] = max(0.05, features["dry"] - 0.1)
        if self._contains_threatening_language(lowered):
            features["aggressive"] += 1.0
            features["friendly"] = max(0.05, features["friendly"] - 0.15)
            features["flirtatious"] = max(0.05, features["flirtatious"] - 0.15)
        return self._normalize(features)

    def _apply_rules(self, text: str, probs: Dict[str, float]) -> Tuple[Dict[str, float], List[str]]:
        lowered = text.lower()
        adjusted = probs.copy()
        reasons: List[str] = []

        if self._contains_toxic_language(lowered):
            adjusted["aggressive"] += 1.25
            adjusted["friendly"] *= 0.18
            adjusted["flirtatious"] *= 0.12
            adjusted["neutral"] *= 0.55
            reasons.append("Profanity or abusive wording strongly indicates aggressive tone")

        if self._contains_threatening_language(lowered):
            adjusted["aggressive"] += 1.5
            adjusted["friendly"] *= 0.2
            adjusted["flirtatious"] *= 0.2
            adjusted["neutral"] *= 0.5
            reasons.append("Threatening or violent language strongly indicates aggressive tone")

        for tone, keywords in self.rule_keywords.items():
            matches = [kw for kw in keywords if kw in lowered]
            if matches:
                adjusted[tone] += min(0.05 * len(matches), 0.2)
                reasons.append(f"Keyword evidence indicates {tone} tone")

        if text.count("!") >= 2:
            adjusted["aggressive"] += 0.12
            reasons.append("Multiple exclamation marks increase aggressive confidence")
        if any(token in lowered for token in ["dear", "darling", "handsome", "gorgeous"]):
            adjusted["flirtatious"] += 0.14
            reasons.append("Affectionate terms increase flirtatious confidence")
        if len(text.split()) <= 2 and lowered.strip() in {"ok", "k", "fine", "sure", "noted", "yep"}:
            adjusted["dry"] += 0.18
            reasons.append("Very short acknowledgement indicates dry tone")

        return self._normalize(adjusted), reasons

    def _contains_threatening_language(self, lowered_text: str) -> bool:
        return any(re.search(pattern, lowered_text) for pattern in self.threat_patterns)

    def _contains_toxic_language(self, lowered_text: str) -> bool:
        return any(re.search(pattern, lowered_text) for pattern in self.toxic_patterns)

    def _retrieve_top_examples(self, text: str, target_tone: str, top_k: int = 3) -> List[str]:
        query = self.memory_vectorizer.transform([text])
        sims = cosine_similarity(query, self.memory_matrix)[0]
        ranked: List[Tuple[float, str]] = []
        for idx, (sample_text, tone) in enumerate(self.training_samples):
            if tone == target_tone:
                ranked.append((float(sims[idx]), sample_text))
        ranked.sort(key=lambda item: item[0], reverse=True)
        return [text for _, text in ranked[:top_k]] if ranked else []

    def _build_rewrite_plan(
        self,
        source_tone: str,
        target_tone: str,
        context: Dict[str, object],
    ) -> RewritePlan:
        audience = str(context.get("audience", "general"))
        if audience == "boss":
            formality = "formal"
        elif audience in {"colleague", "general"}:
            formality = "balanced"
        else:
            formality = "casual"

        toxicity = bool(context.get("toxicity", False))
        deescalate = toxicity or (
            source_tone == "aggressive" and target_tone in {"friendly", "neutral", "dry"}
        )

        return RewritePlan(
            audience=audience,
            target_tone=target_tone,
            source_tone=source_tone,
            intent_kind=str(context.get("intent_kind", "statement")),
            formality=formality,
            is_question=bool(context.get("is_question", False)),
            has_urgency=bool(context.get("has_urgency", False)),
            deescalate=deescalate,
        )

    def _generate_rewrite_candidates(
        self,
        source_text: str,
        plan: RewritePlan,
        style_examples: List[str],
        context: Dict[str, object],
    ) -> List[str]:
        normalized = self._normalize_text(source_text)
        core = self._polish_for_clarity(normalized, plan)
        if plan.deescalate:
            core = self._deescalate_if_needed(core, plan.source_tone, plan.target_tone)
            core = self._soften_hostile_phrases(core)
        core = self._rewrite_by_context(core, plan.target_tone, context)
        core = re.sub(r"\bthis this\b", "this", core, flags=re.IGNORECASE)
        core = self._extract_core_message(core)

        candidates: List[str] = []
        paraphrases = [
            core,
            self._deep_paraphrase(core, plan, variant=0),
            self._deep_paraphrase(core, plan, variant=1),
        ]

        bases = list(dict.fromkeys(paraphrases + self._intensify_bases(core, plan)))
        for phrase in bases:
            candidates.extend(self._build_tone_variants(phrase, plan))
            candidates.append(self._compose_with_plan(phrase, plan))
            candidates.append(self._apply_tone_frame(phrase, plan.target_tone, context))

        for example in (style_examples or [])[:5]:
            transferred = self._style_transfer_from_example(core, example, plan)
            if transferred:
                candidates.append(transferred)
                candidates.append(self._compose_with_plan(transferred, plan))
            grafted = self._graft_from_style_example(core, example, plan)
            if grafted:
                candidates.append(grafted)

        if plan.target_tone in {"dry", "neutral"} and len(core.split()) <= 14:
            candidates.append(self._minimal_rewrite(core, plan))

        deduped: List[str] = []
        seen: set = set()
        for candidate in candidates:
            cleaned = " ".join(candidate.split())
            key = cleaned.lower()
            if key not in seen and cleaned:
                seen.add(key)
                deduped.append(cleaned)
        return deduped[:20]

    def _build_rewrite_rankers(self) -> Tuple[LogisticRegression, TfidfVectorizer, LogisticRegression]:
        features, pairs, labels = self._build_rewrite_ranker_dataset()
        feature_ranker = LogisticRegression(max_iter=900, class_weight="balanced")
        pair_vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, min_df=1, max_features=6000)
        pair_ranker = LogisticRegression(max_iter=900, class_weight="balanced")

        if len(labels) >= 12 and len(set(labels.tolist())) > 1:
            feature_ranker.fit(features, labels)
            pair_matrix = pair_vectorizer.fit_transform(pairs)
            pair_ranker.fit(pair_matrix, labels)
        else:
            feature_ranker.fit(np.zeros((2, 26)), [0, 1])
            fallback_pairs = pairs[:2] if len(pairs) >= 2 else [
                "hello ||| hi ||| tone:neutral aud:general intent:statement",
                "angry ||| calm ||| tone:friendly aud:boss intent:request",
            ]
            pair_vectorizer.fit(fallback_pairs)
            pair_ranker.fit(pair_vectorizer.transform(fallback_pairs), [0, 1])

        return feature_ranker, pair_vectorizer, pair_ranker

    def _load_rewrite_csv_samples(self) -> List[Tuple[str, str, str, str, str, int]]:
        if not self.rewrite_dataset_path.exists():
            return []
        loaded: List[Tuple[str, str, str, str, str, int]] = []
        with self.rewrite_dataset_path.open("r", encoding="utf-8", newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            for row in reader:
                source = (row.get("source_text") or "").strip()
                rewritten = (row.get("rewritten_text") or "").strip()
                target_tone = (row.get("target_tone") or "neutral").strip().lower()
                source_tone = (row.get("source_tone") or "neutral").strip().lower()
                audience = (row.get("audience") or "general").strip().lower()
                label_raw = (row.get("label") or "1").strip()
                if not source or not rewritten:
                    continue
                if target_tone not in self.tones:
                    target_tone = "neutral"
                if audience not in self.audiences:
                    audience = "general"
                label = 1 if label_raw in {"1", "true", "yes", "good"} else 0
                loaded.append((source, source_tone, target_tone, audience, rewritten, label))
        return loaded

    def _build_rewrite_ranker_dataset(self) -> Tuple[np.ndarray, List[str], np.ndarray]:
        rng = random.Random(42)
        feature_rows: List[List[float]] = []
        pair_rows: List[str] = []
        labels: List[int] = []

        for source, source_tone, target_tone, audience, rewritten, label in self._load_rewrite_csv_samples():
            context = self._extract_context_profile(source, audience)
            plan = self._build_rewrite_plan(source_tone, target_tone, context)
            semantic = self._semantic_similarity(source, rewritten)
            feature_rows.append(
                self._rewrite_feature_vector(source, rewritten, plan, context, semantic, None)
            )
            pair_rows.append(self._rewrite_pair_text(source, rewritten, plan))
            labels.append(label)

        samples = self.training_samples
        if len(samples) >= 8:
            prob_cache: Dict[str, Dict[str, float]] = {}
            for text, _ in samples:
                prob_cache[text], _ = self._ensemble_probabilities(text)
            source_vec = self.memory_vectorizer.transform([text for text, _ in samples])
            for _ in range(180):
                source_text, source_tone = rng.choice(samples)
                target_tone = rng.choice(self.tones)
                audience = rng.choice(self.audiences)
                context = self._extract_context_profile(source_text, audience)
                plan = self._build_rewrite_plan(source_tone, target_tone, context)

                same_tone_texts = [text for text, tone in samples if tone == target_tone]
                wrong_tone_texts = [text for text, tone in samples if tone != target_tone]
                if not same_tone_texts or not wrong_tone_texts:
                    continue

                query = self.memory_vectorizer.transform([source_text])
                same_idx = [idx for idx, (_, tone) in enumerate(samples) if tone == target_tone]
                same_sims = cosine_similarity(query, source_vec[same_idx])[0]
                positive_text = same_tone_texts[int(np.argmax(same_sims))]
                negative_text = rng.choice(wrong_tone_texts)
                unchanged = source_text

                for candidate, label in (
                    (positive_text, 1),
                    (negative_text, 0),
                    (unchanged, 1 if source_tone == target_tone else 0),
                ):
                    semantic = self._semantic_similarity(source_text, candidate)
                    feature_rows.append(
                        self._rewrite_feature_vector(
                            source_text,
                            candidate,
                            plan,
                            context,
                            semantic,
                            prob_cache=prob_cache,
                        )
                    )
                    pair_rows.append(self._rewrite_pair_text(source_text, candidate, plan))
                    labels.append(label)

            for _ in range(80):
                source_text, source_tone = rng.choice(samples)
                target_tone = rng.choice(self.tones)
                audience = rng.choice(self.audiences)
                context = self._extract_context_profile(source_text, audience)
                plan = self._build_rewrite_plan(source_tone, target_tone, context)
                wrong_tone_texts = [text for text, tone in samples if tone != target_tone]
                if len(wrong_tone_texts) < 2:
                    continue
                query = self.memory_vectorizer.transform([source_text])
                wrong_sims = []
                for text in wrong_tone_texts:
                    vec = self.memory_vectorizer.transform([text])
                    wrong_sims.append((float(cosine_similarity(query, vec)[0][0]), text))
                wrong_sims.sort(reverse=True)
                confusing_negative = wrong_sims[0][1]
                semantic = self._semantic_similarity(source_text, confusing_negative)
                feature_rows.append(
                    self._rewrite_feature_vector(
                        source_text,
                        confusing_negative,
                        plan,
                        context,
                        semantic,
                        prob_cache=prob_cache,
                    )
                )
                pair_rows.append(self._rewrite_pair_text(source_text, confusing_negative, plan))
                labels.append(0)

        if not feature_rows:
            feature_rows = [[0.5] * 26, [0.2] * 26]
            pair_rows = [
                "hello ||| hi ||| tone:neutral aud:general intent:statement",
                "angry ||| calm ||| tone:friendly aud:boss intent:request",
            ]
            labels = [1, 0]

        return np.array(feature_rows, dtype=float), pair_rows, np.array(labels, dtype=int)

    def _semantic_similarity(self, source_text: str, candidate_text: str) -> float:
        source_vec = self.memory_vectorizer.transform([source_text])
        cand_vec = self.memory_vectorizer.transform([candidate_text])
        return float(cosine_similarity(source_vec, cand_vec)[0][0])

    def _rewrite_pair_text(self, source_text: str, candidate_text: str, plan: RewritePlan) -> str:
        return (
            f"{source_text} ||| {candidate_text} ||| "
            f"tone:{plan.target_tone} aud:{plan.audience} intent:{plan.intent_kind}"
        )

    def _rewrite_feature_vector(
        self,
        source_text: str,
        candidate_text: str,
        plan: RewritePlan,
        context: Dict[str, object],
        semantic: float,
        prob_cache: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> List[float]:
        if prob_cache is not None:
            cand_probs = prob_cache.get(candidate_text) or self._ensemble_probabilities(candidate_text)[0]
            src_probs = prob_cache.get(source_text) or self._ensemble_probabilities(source_text)[0]
            if candidate_text not in prob_cache:
                prob_cache[candidate_text] = cand_probs
            if source_text not in prob_cache:
                prob_cache[source_text] = src_probs
        else:
            cand_probs, _ = self._ensemble_probabilities(candidate_text)
            src_probs, _ = self._ensemble_probabilities(source_text)
        target_prob = cand_probs.get(plan.target_tone, 0.0)
        source_target_prob = src_probs.get(plan.target_tone, 0.0)
        src_words = max(len(source_text.split()), 1)
        cand_words = len(candidate_text.split())
        src_terms = set(self._extract_key_terms(source_text, limit=6))
        cand_terms = set(self._extract_key_terms(candidate_text, limit=8))
        overlap = len(src_terms & cand_terms) / max(len(src_terms), 1) if src_terms else 0.5

        formality_map = {"casual": 0.0, "balanced": 0.5, "formal": 1.0}
        audience_one_hot = [1.0 if plan.audience == aud else 0.0 for aud in self.audiences]
        intent_kinds = ["statement", "request", "complaint", "emotion", "question"]
        intent_one_hot = [1.0 if plan.intent_kind == kind else 0.0 for kind in intent_kinds]

        return [
            semantic,
            target_prob,
            source_target_prob,
            target_prob - source_target_prob,
            self._intent_preservation_score(source_text, candidate_text, context),
            self._audience_fit_score(candidate_text, plan.audience, plan.target_tone),
            self._clarity_score(candidate_text),
            self._redundancy_penalty(candidate_text),
            min(cand_words / src_words, 2.5),
            overlap,
            self._fluency_score(candidate_text, plan),
            1.0 if ("?" in source_text) == ("?" in candidate_text) else 0.0,
            formality_map.get(plan.formality, 0.5),
            1.0 if plan.has_urgency else 0.0,
            1.0 if plan.deescalate else 0.0,
            *audience_one_hot,
            *intent_one_hot,
        ]

    def _ml_rewrite_score(
        self,
        source_text: str,
        candidate_text: str,
        plan: RewritePlan,
        context: Dict[str, object],
        semantic: float,
    ) -> float:
        feature_vector = np.array(
            [self._rewrite_feature_vector(source_text, candidate_text, plan, context, semantic)]
        )
        pair_vector = self.rewrite_pair_vectorizer.transform(
            [self._rewrite_pair_text(source_text, candidate_text, plan)]
        )
        feature_prob = float(self.rewrite_feature_ranker.predict_proba(feature_vector)[0][1])
        pair_prob = float(self.rewrite_pair_ranker.predict_proba(pair_vector)[0][1])
        return max(0.0, min(1.0, 0.45 * feature_prob + 0.55 * pair_prob))

    def _select_best_candidate(
        self,
        source_text: str,
        candidates: List[str],
        plan: RewritePlan,
        context: Dict[str, object],
    ) -> Tuple[str, float]:
        if not candidates:
            polished = self._polish_for_clarity(source_text, plan)
            return self._finalize_punctuation(polished, plan.target_tone), 0.0

        source_vec = self.memory_vectorizer.transform([source_text])
        cand_vec = self.memory_vectorizer.transform(candidates)
        semantic_scores = cosine_similarity(source_vec, cand_vec)[0]

        best_score = -1.0
        best_ml = 0.0
        best_candidate = candidates[0]
        for idx, candidate in enumerate(candidates):
            tone_probs, _ = self._ensemble_probabilities(candidate)
            tone_score = tone_probs.get(plan.target_tone, 0.0)
            semantic = float(semantic_scores[idx])
            fluency = self._fluency_score(candidate, plan)
            intent_score = self._intent_preservation_score(source_text, candidate, context)
            audience_score = self._audience_fit_score(candidate, plan.audience, plan.target_tone)
            clarity = self._clarity_score(candidate)
            redundancy = self._redundancy_penalty(candidate)
            ml_score = self._ml_rewrite_score(source_text, candidate, plan, context, semantic)
            tone_weight = 0.3 if plan.target_tone == "aggressive" else 0.24
            total = (
                0.2 * ml_score
                + tone_weight * tone_score
                + 0.18 * semantic
                + 0.1 * fluency
                + 0.14 * intent_score
                + 0.06 * audience_score
                + 0.06 * clarity
                - 0.04 * redundancy
            )
            if total > best_score:
                best_score = total
                best_ml = ml_score
                best_candidate = candidate

        return self._finalize_punctuation(best_candidate, plan.target_tone), best_ml

    def _polish_for_clarity(self, text: str, plan: RewritePlan) -> str:
        out = " ".join(text.split())
        out = re.sub(r"([!?])\1+", r"\1", out)
        out = re.sub(r"\.{2,}", ".", out)

        if self._uppercase_ratio(out) > 0.45 and len(out) > 12:
            out = out.lower()
            out = out[0].upper() + out[1:] if out else out

        replacements = [
            (r"\basap\b", "as soon as possible"),
            (r"\bpls\b", "please"),
            (r"\bthx\b", "thanks"),
            (r"\bu\b", "you"),
            (r"\bur\b", "your"),
            (r"\bidk\b", "I am not sure"),
            (r"\bim\b", "I am"),
            (r"\bcant\b", "cannot"),
            (r"\bwont\b", "will not"),
            (r"\bdont\b", "do not"),
            (r"\bdidnt\b", "didn't"),
            (r"\bdoesnt\b", "doesn't"),
            (r"\bisnt\b", "isn't"),
        ]
        for pattern, repl in replacements:
            out = re.sub(pattern, repl, out, flags=re.IGNORECASE)

        if plan.formality == "formal":
            out = re.sub(r"\bgonna\b", "going to", out, flags=re.IGNORECASE)
            out = re.sub(r"\bwanna\b", "want to", out, flags=re.IGNORECASE)
            out = re.sub(r"\bkinda\b", "somewhat", out, flags=re.IGNORECASE)

        tokens = out.split()
        trimmed: List[str] = []
        for token in tokens:
            bare = re.sub(r"[^\w']", "", token.lower())
            if bare in self.filler_words and len(tokens) > 6:
                continue
            trimmed.append(token)
        if trimmed:
            out = " ".join(trimmed)

        out = re.sub(r"\b(\w+)( \1)+\b", r"\1", out, flags=re.IGNORECASE)
        out = re.sub(r"\bthis this\b", "this", out, flags=re.IGNORECASE)
        return self._normalize_text(out)

    @staticmethod
    def _extract_core_message(text: str) -> str:
        out = text.strip()
        out = re.sub(
            r"^(hey|hi|hello|dear|yo)[,!.\s]+",
            "",
            out,
            flags=re.IGNORECASE,
        )
        out = re.sub(
            r"\s+(thanks|thank you|thx|appreciate it|cheers)[.!]*$",
            "",
            out,
            flags=re.IGNORECASE,
        )
        out = re.sub(
            r"^(i wanted to (share|tell you|mention) (that )?|i want to address an issue: )",
            "",
            out,
            flags=re.IGNORECASE,
        )
        cleaned = out.strip()
        return cleaned if cleaned else text.strip()

    def _deep_paraphrase(self, text: str, plan: RewritePlan, variant: int = 0) -> str:
        out = text
        shared = [
            (r"\bi need\b", "I would like"),
            (r"\bcan you\b", "could you"),
            (r"\bgotta\b", "need to"),
            (r"\bfix this\b", "resolve this"),
            (r"\bsend me\b", "share"),
            (r"\bright now\b", "soon"),
            (r"\bwhy didn't you\b", "I was expecting"),
            (r"\bthis is\b", "this seems"),
        ]
        formal = [
            (r"\bplease\b", "kindly"),
            (r"\breally\b", "particularly"),
            (r"\bhelp\b", "assist"),
            (r"\bget back to me\b", "follow up"),
        ]
        casual = [
            (r"\bcould you\b", "can you"),
            (r"\bi would like\b", "I need"),
            (r"\bparticularly\b", "really"),
            (r"\bassist\b", "help"),
        ]

        pools = [shared]
        if plan.formality == "formal":
            pools.append(formal)
        elif plan.formality == "casual":
            pools.append(casual)
        else:
            pools.append(formal if variant == 0 else casual)

        for pool in pools:
            for pattern, repl in pool:
                out = re.sub(pattern, repl, out, flags=re.IGNORECASE)
        return " ".join(out.split())

    def _style_transfer_from_example(self, core: str, example: str, plan: RewritePlan) -> str:
        body = core.rstrip(".!?").strip()
        if not body:
            return ""

        lowered = example.lower()
        if plan.intent_kind == "request":
            if "could you please" in lowered:
                stem = body
                if not stem.lower().startswith("could you"):
                    stem = re.sub(r"^please\s+", "", stem, flags=re.IGNORECASE)
                    return f"Could you please {stem}?"
            if "can we" in lowered:
                return f"Can we {body}?"
            if plan.formality == "casual":
                return f"Can you {body} when you get a chance?"

        if plan.intent_kind == "complaint":
            if "issue" in lowered or "concern" in lowered:
                prefix = (
                    "I would like to raise a concern about"
                    if plan.formality == "formal"
                    else "I need to talk about"
                )
                return f"{prefix} {body}."

        if plan.intent_kind == "emotion":
            if plan.audience in {"family", "partner"}:
                return f"I wanted to share something: {body}."
            return f"I wanted to mention that {body}."

        if plan.target_tone == "aggressive":
            if plan.is_question:
                return f"{body}? Explain yourself—I need this handled immediately."
            if any(k in lowered for k in ("unacceptable", "ridiculous", "not asking", "repeating")):
                return f"This is unacceptable. {body}."
            if any(k in lowered for k in ("tired", "annoyed", "fix it", "handle it")):
                return f"{body}. I am not asking again—handle this now."
            return f"I need this addressed now: {body}."

        if plan.is_question and "?" in example:
            if not body.endswith("?"):
                return f"{body}?"
            return body

        if len(example.split()) <= 4 and plan.target_tone == "dry":
            words = body.split()[:4]
            return " ".join(words)

        overlap = set(self._extract_key_terms(body, limit=4)) & set(
            self._extract_key_terms(example, limit=4)
        )
        if overlap and len(body.split()) <= 16:
            if plan.formality == "formal" and not body.lower().startswith("i "):
                return f"I wanted to follow up: {body}."
            return body

        return ""

    def _compose_with_plan(self, core: str, plan: RewritePlan) -> str:
        body = self._extract_core_message(core).rstrip(".!?")
        if not body:
            return core

        if self._has_greeting(body, plan.audience):
            return self._maybe_add_closer(body, plan)

        opener, closer = self._opener_closer_for_plan(plan)

        if plan.intent_kind == "request":
            if plan.formality == "formal" and not body.lower().startswith(("could", "would", "please")):
                body = f"could you please {body}"
            elif plan.formality == "casual" and not body.lower().startswith(("can", "could")):
                body = f"can you {body}"

        if body:
            body = body[0].upper() + body[1:]
        message = body
        if opener:
            message = f"{opener}{message}"
        if closer and closer.lower() not in message.lower():
            if closer.lstrip().startswith("Thank") and message and message[-1] not in ".!?":
                message = message.rstrip() + "."
            message = f"{message}{closer}"

        if plan.is_question and "?" not in message:
            message = message.rstrip(".") + "?"

        return self._normalize_text(message)

    def _minimal_rewrite(self, core: str, plan: RewritePlan) -> str:
        body = self._extract_core_message(core)
        if plan.target_tone == "dry":
            return body.rstrip(".!?") + "."
        return body

    @staticmethod
    def _has_greeting(text: str, audience: str) -> bool:
        lowered = text.lower()
        greetings = ("hi", "hey", "hello", "dear")
        if audience == "partner" and "hey love" in lowered:
            return True
        return lowered.startswith(greetings)

    def _opener_closer_for_plan(self, plan: RewritePlan) -> Tuple[str, str]:
        if plan.audience == "boss":
            openers = {"formal": "Hi, ", "balanced": "Hello, ", "casual": "Hi, "}
            closers = {
                "friendly": " Thank you for your time.",
                "neutral": " Please let me know your thoughts.",
                "aggressive": " I appreciate a prompt response.",
                "dry": "",
                "flirtatious": " Best regards.",
            }
            return openers.get(plan.formality, "Hi, "), closers.get(plan.target_tone, "")

        if plan.audience == "colleague":
            return "Hey, ", {
                "friendly": " Thanks!",
                "neutral": " Thanks in advance.",
                "aggressive": " Please prioritize this.",
                "dry": "",
                "flirtatious": "",
            }.get(plan.target_tone, "")

        if plan.audience == "friend":
            return "Hey! " if plan.target_tone != "dry" else "", ""

        if plan.audience == "family":
            opener = "Hey, " if plan.target_tone != "dry" else ""
            closer = " Love you." if plan.intent_kind == "emotion" and plan.target_tone == "friendly" else ""
            return opener, closer

        if plan.audience == "partner":
            if plan.target_tone == "flirtatious":
                return "Hey you, ", " 😘"
            if plan.target_tone == "friendly":
                return "Hey love, ", " ❤️"
            return "Hey, ", ""

        closers = {
            "aggressive": " I need this handled immediately.",
            "friendly": " Thanks.",
            "neutral": " Please let me know.",
        }
        return ("Hi, " if plan.target_tone == "friendly" else ""), closers.get(plan.target_tone, "")

    def _intensify_bases(self, core: str, plan: RewritePlan) -> List[str]:
        if plan.target_tone != "aggressive":
            return []
        out = core.rstrip(".!?")
        variants = []
        boosted = re.sub(r"\bwhy did you\b", "why on earth did you", out, flags=re.IGNORECASE)
        boosted = re.sub(r"\bwhy do you\b", "why would you", boosted, flags=re.IGNORECASE)
        if boosted.lower() != out.lower():
            variants.append(boosted)
        direct = re.sub(r"\bplease\b", "", out, flags=re.IGNORECASE).strip()
        if direct and direct.lower() != out.lower():
            variants.append(direct)
        return variants

    def _build_tone_variants(self, core: str, plan: RewritePlan) -> List[str]:
        body = core.rstrip(".!?").strip()
        if not body:
            return []

        variants: List[str] = []
        tone = plan.target_tone
        audience = plan.audience

        if tone == "aggressive":
            if plan.is_question or body.lower().startswith(("why", "what", "how")):
                boosted = re.sub(
                    r"^why did you\b",
                    "why on earth did you",
                    body,
                    flags=re.IGNORECASE,
                )
                variants.extend(
                    [
                        f"{boosted}? I need an answer immediately.",
                        f"Explain yourself—{body}? This is not acceptable.",
                        f"Seriously, {body}? Handle this now.",
                        f"{body}? I am not asking again.",
                    ]
                )
            else:
                variants.extend(
                    [
                        f"I need to be direct: {body}. Fix this immediately.",
                        f"This is unacceptable. {body}.",
                        f"{body}. I am not asking again—deal with this now.",
                        f"Handle this now. {body}.",
                    ]
                )
            if audience == "boss":
                variants.append(f"I must raise a serious concern: {body}. Please respond promptly.")
            elif audience == "friend":
                variants.append(f"{body}? Seriously, I need this sorted now.")

        elif tone == "friendly":
            if plan.is_question:
                variants.append(f"Hey, quick question—{body}?")
            variants.append(f"Hi, {body}. Thanks for understanding.")
            if audience in {"family", "partner"}:
                variants.append(f"Hey, {body} — hope you're doing well.")

        elif tone == "neutral":
            variants.append(f"{body}. Please let me know your thoughts.")
            if plan.intent_kind == "complaint":
                variants.append(f"I would like to discuss the following: {body}.")

        elif tone == "dry":
            short = " ".join(body.split()[:8])
            variants.extend([short, f"{short}.", "Noted."])

        elif tone == "flirtatious":
            variants.extend([f"Hey you, {body} :)", f"Thinking about you — {body} 😘"])

        cleaned: List[str] = []
        seen: set = set()
        for item in variants:
            text = " ".join(item.split())
            key = text.lower()
            if key not in seen:
                seen.add(key)
                cleaned.append(text)
        return cleaned

    @staticmethod
    def _graft_from_style_example(core: str, example: str, plan: RewritePlan) -> str:
        body = core.rstrip(".!?").strip()
        if not body or not example:
            return ""
        lead = re.split(r"[.!?]", example)[0].strip()
        if not lead or len(lead) > 70:
            return ""
        if body.lower() in lead.lower():
            return ""
        if plan.target_tone == "aggressive":
            return f"{lead}. {body}."
        if plan.target_tone == "friendly" and "thank" in example.lower():
            return f"{body}. {lead}."
        return ""

    def _maybe_add_closer(self, text: str, plan: RewritePlan) -> str:
        _, closer = self._opener_closer_for_plan(plan)
        if closer and closer.lower() not in text.lower():
            return text.rstrip(".!?") + closer
        return text

    @staticmethod
    def _clarity_score(text: str) -> float:
        words = text.split()
        if not words:
            return 0.0
        score = 0.85
        if 5 <= len(words) <= 35:
            score += 0.1
        if re.search(r"\b(\w+)( \1){1,}\b", text.lower()):
            score -= 0.2
        if text.count("  ") > 0:
            score -= 0.1
        if text[:1].isupper():
            score += 0.05
        return max(0.0, min(1.0, score))

    @staticmethod
    def _redundancy_penalty(text: str) -> float:
        lowered = text.lower()
        penalty = 0.0
        duplicates = (
            "please please",
            "thanks thanks",
            "hi, hi",
            "hey, hey",
            "thank you for your time. thank you",
        )
        for phrase in duplicates:
            if phrase in lowered:
                penalty += 0.35
        if lowered.count("please") > 2:
            penalty += 0.15
        return min(0.5, penalty)

    def _soften_hostile_phrases(self, text: str) -> str:
        out = text
        for pattern in self.toxic_patterns:
            out = re.sub(pattern, "", out, flags=re.IGNORECASE)
        out = re.sub(r"\s+", " ", out).strip(" ,.")
        return out if out else text

    def _deescalate_if_needed(self, text: str, source_tone: str, target_tone: str) -> str:
        out = text
        if target_tone not in {"friendly", "neutral", "dry"}:
            return out
        if source_tone == "aggressive" or self._contains_toxic_language(text.lower()):
            replacements = [
                (r"\bi want you to die\b", "I am extremely upset right now"),
                (r"\bshut up\b", "please stop"),
                (r"\bstupid\b", "unhelpful"),
                (r"\byou idiot\b", "this issue"),
                (r"\byou moron\b", "this issue"),
                (r"\byou unhelpful\b", "this"),
                (r"\bidiot\b", ""),
                (r"\bmoron\b", ""),
                (r"\bdo it now\b", "please handle this soon"),
                (r"\bfix this now\b", "please address this"),
                (r"\bfix this\b", "address this"),
                (r"\byou never\b", "it seems"),
                (r"\bwhy didnt you\b", "I was expecting you to"),
            ]
            for pattern, repl in replacements:
                out = re.sub(pattern, repl, out, flags=re.IGNORECASE)
        return " ".join(out.split())

    def _apply_tone_frame(self, text: str, tone: str, context: Dict[str, object]) -> str:
        audience = str(context.get("audience", "general"))
        intent_kind = str(context.get("intent_kind", "statement"))
        is_question = bool(context.get("is_question", False))
        body = text.rstrip(".!?")

        if audience == "boss":
            if tone == "friendly":
                closer = " Thank you for your time."
                if intent_kind == "request":
                    return f"Hi, {body}. When you have a moment, could you please take a look?{closer}"
                return f"Hi, {body}.{closer}"
            if tone == "aggressive":
                return f"I need to follow up on an important matter: {body}. Please prioritize this."
            if tone == "dry":
                return body + "."
            if tone == "flirtatious":
                return f"Hi, {body}. Please let me know your thoughts."
            if is_question:
                return f"{body}? I would appreciate your guidance."
            return f"{body}. Please let me know if you need any additional details."

        if audience == "colleague":
            if tone == "friendly":
                if intent_kind == "request":
                    return f"Hey, {body}. Could you help with this when you get a chance? Thanks!"
                return f"Hey, {body}. Thanks!"
            if tone == "aggressive":
                return f"{body}. I need this addressed soon, please."
            if tone == "dry":
                return body + "."
            if tone == "flirtatious":
                return f"Hi, {body}. Appreciate your help on this."
            if is_question:
                return f"{body}? Let me know what you think."
            return f"{body}. Thanks in advance."

        if audience == "friend":
            if tone == "friendly":
                if intent_kind == "request":
                    return f"Hey! {body} — could you help me out when you can?"
                return f"Hey! {body}"
            if tone == "aggressive":
                return f"{body}. Seriously, I need this sorted."
            if tone == "dry":
                return body + "."
            if tone == "flirtatious":
                return f"Hey you — {body} :)"
            if is_question:
                return f"{body}? What do you think?"
            return body + "."

        if audience == "family":
            if tone == "friendly":
                if intent_kind == "emotion":
                    return f"Hey, I wanted to tell you: {body}. Love you."
                return f"Hey, {body}. Hope you're doing well!"
            if tone == "aggressive":
                return f"I need to talk about this: {body}. Can we sort it out?"
            if tone == "dry":
                return body + "."
            if tone == "flirtatious":
                return f"Hey, {body} ❤️"
            if is_question:
                return f"{body}? Let me know when you can."
            return f"Hi, {body}. Talk soon."

        if audience == "partner":
            if tone == "friendly":
                return f"Hey love, {body} ❤️"
            if tone == "aggressive":
                return f"Babe, {body}. We need to figure this out."
            if tone == "dry":
                return body + "."
            if tone == "flirtatious":
                return f"Hey you, {body} 😘"
            if is_question:
                return f"{body}? Miss you."
            return f"Hey, {body}. Thinking of you."

        if tone == "friendly":
            if intent_kind == "request":
                return f"Hi, {body}. Could you help with this when possible? Thanks."
            return f"Hi, {body}. Thanks."
        if tone == "aggressive":
            if is_question:
                return f"{body}? Explain yourself—I need this handled immediately."
            return f"{body}. I need this handled immediately."
        if tone == "dry":
            return body + "."
        if tone == "flirtatious":
            return f"Hey, {body} :)"
        if is_question:
            return f"{body}?"
        return body + "."

    def _audience_fit_score(self, candidate: str, audience: str, target_tone: str) -> float:
        lowered = candidate.lower()
        score = 0.75

        formal_markers = ("please", "thank you", "appreciate", "hi,", "regards")
        casual_markers = ("hey!", "hey you", "babe", "love you", "❤", "😘", "miss you")
        stiff_markers = ("sincerely", "dear sir", "to whom it may")

        if audience == "boss":
            score += 0.12 * sum(1 for m in formal_markers if m in lowered)
            score -= 0.25 * sum(1 for m in casual_markers if m in lowered)
            if target_tone == "flirtatious" and any(m in lowered for m in ("😘", "babe", "hey you", ":)")):
                score -= 0.35
        elif audience in {"colleague", "general"}:
            if any(m in lowered for m in stiff_markers):
                score -= 0.15
            if "thank" in lowered or "please" in lowered:
                score += 0.08
        elif audience == "friend":
            if any(m in lowered for m in stiff_markers + ("thank you for your time", "additionally")):
                score -= 0.2
            if "hey" in lowered:
                score += 0.1
        elif audience == "family":
            if "love you" in lowered or "hope you're" in lowered:
                score += 0.1
            if "i need this handled" in lowered:
                score -= 0.15
        elif audience == "partner":
            if any(m in lowered for m in ("❤", "😘", "love", "babe", "hey you")):
                score += 0.12
            if "please let me know if you need any additional" in lowered:
                score -= 0.2

        return max(0.0, min(1.0, score))

    def _extract_context_profile(self, text: str, audience: str = "general") -> Dict[str, object]:
        lowered = text.lower()
        words = lowered.split()
        is_question = "?" in text or lowered.startswith(("why ", "what ", "how ", "when ", "can ", "could "))
        has_request = any(token in lowered for token in ["please", "can you", "could you", "need", "help"])
        has_complaint = any(token in lowered for token in ["wrong", "issue", "problem", "again", "annoy", "frustrat"])
        has_emotion = any(token in lowered for token in ["feel", "stressed", "upset", "overwhelmed", "tired"])
        has_urgency = any(token in lowered for token in ["now", "asap", "immediately", "urgent", "today"])
        toxicity = self._contains_toxic_language(lowered) or self._contains_threatening_language(lowered)

        intent_kind = "statement"
        if has_request:
            intent_kind = "request"
        elif has_complaint:
            intent_kind = "complaint"
        elif has_emotion:
            intent_kind = "emotion"
        elif is_question:
            intent_kind = "question"

        return {
            "intent_kind": intent_kind,
            "is_question": is_question,
            "has_urgency": has_urgency,
            "toxicity": toxicity,
            "length": len(words),
            "audience": audience if audience in self.audiences else "general",
        }

    def _rewrite_by_context(self, text: str, target_tone: str, context: Dict[str, object]) -> str:
        out = text
        intent_kind = str(context.get("intent_kind", "statement"))
        has_urgency = bool(context.get("has_urgency", False))
        toxicity = bool(context.get("toxicity", False))
        audience = str(context.get("audience", "general"))

        if toxicity and target_tone in {"friendly", "neutral", "dry"}:
            if audience in {"boss", "colleague"}:
                out = re.sub(r"\byou\b", "we", out, flags=re.IGNORECASE)
            else:
                out = re.sub(r"\byou\b", "this", out, flags=re.IGNORECASE)
            out = re.sub(r"\b(i hate|hate)\b", "I strongly dislike", out, flags=re.IGNORECASE)

        if intent_kind == "request" and target_tone in {"friendly", "neutral"}:
            if audience in {"boss", "colleague"}:
                out = re.sub(r"^\s*(do|fix|send|give)\b", "Could you please \\1", out, flags=re.IGNORECASE)
            else:
                out = re.sub(r"^\s*(do|fix|send|give)\b", "Please \\1", out, flags=re.IGNORECASE)
        if intent_kind == "complaint" and target_tone == "neutral":
            if audience == "boss":
                out = f"I would like to raise a concern: {out}"
            else:
                out = f"I want to address an issue: {out}"
        if intent_kind == "emotion" and target_tone == "friendly" and audience not in {"family", "partner"}:
            out = f"I wanted to share how I feel: {out}"
        if has_urgency and target_tone != "flirtatious":
            urgency = "at your earliest convenience" if audience == "boss" else "as soon as possible"
            already_urgent = any(
                phrase in out.lower()
                for phrase in (
                    urgency,
                    "as soon as possible",
                    "at your earliest convenience",
                    "asap",
                    "promptly",
                )
            )
            if not already_urgent:
                out = out.rstrip(".!?") + f" {urgency}"

        return " ".join(out.split())

    def _intent_preservation_score(
        self,
        source_text: str,
        candidate: str,
        context: Dict[str, object],
    ) -> float:
        src_terms = set(self._extract_key_terms(source_text, limit=6))
        cand_terms = set(self._extract_key_terms(candidate, limit=8))
        if not src_terms:
            overlap = 0.6
        else:
            overlap = len(src_terms & cand_terms) / max(len(src_terms), 1)

        src_question = bool(context.get("is_question", False))
        cand_question = "?" in candidate
        question_match = 1.0 if src_question == cand_question else 0.6

        return max(0.0, min(1.0, 0.75 * overlap + 0.25 * question_match))

    def _extract_key_terms(self, text: str, limit: int = 5) -> List[str]:
        tokens = re.findall(r"[A-Za-z']+", text.lower())
        filtered = [token for token in tokens if len(token) > 2 and token not in self.stop_words]
        counts: Dict[str, int] = {}
        for token in filtered:
            counts[token] = counts.get(token, 0) + 1
        ranked = sorted(counts.items(), key=lambda item: (-item[1], -len(item[0]), item[0]))
        return [term for term, _ in ranked[:limit]]

    @staticmethod
    def _normalize_text(text: str) -> str:
        clean = " ".join(text.split())
        if not clean:
            return ""
        return clean[0].upper() + clean[1:]

    @staticmethod
    def _fluency_score(text: str, plan: RewritePlan | None = None) -> float:
        words = text.split()
        if not words:
            return 0.0
        ideal = 8 if plan and plan.target_tone == "dry" else 16
        length_penalty = 1.0 - min(abs(len(words) - ideal) / 28.0, 0.55)
        punctuation_bonus = 0.1 if text[-1] in ".!?" else 0.0
        caps_penalty = 0.2 if sum(1 for c in text if c.isupper()) > max(4, len(text) * 0.25) else 0.0
        return max(0.0, min(1.0, length_penalty + punctuation_bonus - caps_penalty))

    @staticmethod
    def _finalize_punctuation(text: str, tone: str) -> str:
        out = " ".join(text.split()).strip(" .")
        if out.endswith(("?", "!", ".", ")", "❤️", "😘")):
            return out
        if tone == "flirtatious" and ":)" not in out:
            return out + " :)"
        return out + "."

    @staticmethod
    def _uppercase_ratio(text: str) -> float:
        letters = [char for char in text if char.isalpha()]
        if not letters:
            return 0.0
        return sum(1 for char in letters if char.isupper()) / len(letters)

    @staticmethod
    def _normalize(probabilities: Dict[str, float]) -> Dict[str, float]:
        total = float(sum(probabilities.values()))
        if total <= 0:
            n = len(probabilities)
            return {k: 1 / n for k in probabilities}
        return {k: v / total for k, v in probabilities.items()}

    @staticmethod
    def _build_explanation(tone: str, confidence: float, reasons: List[str]) -> str:
        pct = round(confidence * 100, 1)
        reason = reasons[0] if reasons else "Ensemble and semantic features align with this tone"
        return f"Detected as {tone} ({pct}% confidence). {reason}."
