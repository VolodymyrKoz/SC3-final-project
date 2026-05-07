from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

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


class ToneEngine:
    """
    Local multi-component AI:
    - Stacked ensemble tone classifier (4 models + style model + rules)
    - Semantic memory retrieval for rewrite planning
    - Candidate rewrite optimizer with scoring
    """

    def __init__(self) -> None:
        self.tones: List[str] = ["friendly", "aggressive", "dry", "flirtatious", "neutral"]
        self.dataset_path = Path(__file__).parent / "data" / "tone_training_data.csv"
        self.stop_words = set(ENGLISH_STOP_WORDS)
        self.stop_words.update({"im", "ive", "youre", "youve", "cant", "dont", "thats", "lets"})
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

    def rewrite(self, text: str, target_tone: str) -> str:
        source_text = text.strip()
        if not source_text:
            return ""

        target = target_tone if target_tone in self.tones else "neutral"
        source_analysis = self.analyze(source_text)
        source_tone = source_analysis.tone
        context = self._extract_context_profile(source_text)
        intent_terms = self._extract_key_terms(source_text, limit=5)
        style_examples = self._retrieve_top_examples(source_text, target, top_k=3)

        candidates = self._generate_rewrite_candidates(
            source_text=source_text,
            source_tone=source_tone,
            target_tone=target,
            style_examples=style_examples,
            intent_terms=intent_terms,
            context=context,
        )
        return self._select_best_candidate(source_text, candidates, target, context)

    def _ensemble_probabilities(self, text: str) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
        model_weights = {
            "word_lr": 0.28,
            "char_lr": 0.2,
            "word_nb": 0.15,
            "svm_cal": 0.2,
            "sgd_cal": 0.1,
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

    def _generate_rewrite_candidates(
        self,
        source_text: str,
        source_tone: str,
        target_tone: str,
        style_examples: List[str],
        intent_terms: List[str],
        context: Dict[str, object],
    ) -> List[str]:
        normalized = self._normalize_text(source_text)
        base = self._deescalate_if_needed(normalized, source_tone, target_tone)
        base = self._rewrite_by_context(base, target_tone, context)

        candidates: List[str] = []
        examples = style_examples or ["I understand your message."]
        for ex in examples:
            ex_clause = self._first_clause(ex)
            candidates.append(self._apply_tone_frame(base, target_tone, ex_clause, context))
            candidates.append(self._apply_tone_frame(self._light_paraphrase(base), target_tone, ex_clause, context))

        if intent_terms:
            hint = ", ".join(intent_terms[:3])
            candidates.append(
                self._apply_tone_frame(
                    f"{base} regarding {hint}",
                    target_tone,
                    self._first_clause(examples[0]),
                    context,
                )
            )

        deduped = []
        seen = set()
        for c in candidates:
            cleaned = " ".join(c.split())
            key = cleaned.lower()
            if key not in seen and cleaned:
                seen.add(key)
                deduped.append(cleaned)
        return deduped[:12]

    def _select_best_candidate(
        self,
        source_text: str,
        candidates: List[str],
        target_tone: str,
        context: Dict[str, object],
    ) -> str:
        if not candidates:
            return self._finalize_punctuation(source_text, target_tone)

        source_vec = self.memory_vectorizer.transform([source_text])
        cand_vec = self.memory_vectorizer.transform(candidates)
        semantic_scores = cosine_similarity(source_vec, cand_vec)[0]

        best_score = -1.0
        best_candidate = candidates[0]
        for idx, candidate in enumerate(candidates):
            tone_probs, _ = self._ensemble_probabilities(candidate)
            tone_score = tone_probs.get(target_tone, 0.0)
            semantic = float(semantic_scores[idx])
            fluency = self._fluency_score(candidate)
            intent_score = self._intent_preservation_score(source_text, candidate, context)
            total = 0.4 * tone_score + 0.27 * semantic + 0.15 * fluency + 0.18 * intent_score
            if total > best_score:
                best_score = total
                best_candidate = candidate

        return self._finalize_punctuation(best_candidate, target_tone)

    def _deescalate_if_needed(self, text: str, source_tone: str, target_tone: str) -> str:
        out = text
        if source_tone == "aggressive" and target_tone in {"friendly", "neutral", "dry"}:
            replacements = [
                (r"\bi want you to die\b", "I am extremely upset right now"),
                (r"\bshut up\b", "please stop"),
                (r"\bstupid\b", "unhelpful"),
                (r"\bdo it now\b", "please handle this soon"),
                (r"\bfix this now\b", "please fix this"),
                (r"\byou never\b", "it seems"),
            ]
            for pattern, repl in replacements:
                out = re.sub(pattern, repl, out, flags=re.IGNORECASE)
        return " ".join(out.split())

    def _apply_tone_frame(self, text: str, tone: str, guide_clause: str, context: Dict[str, object]) -> str:
        intent_kind = str(context.get("intent_kind", "statement"))
        is_question = bool(context.get("is_question", False))

        if tone == "friendly":
            prefix = "Hey, "
            suffix = " Thanks for understanding."
            if intent_kind == "request":
                return f"{prefix}{text}. Could you help with this when possible?{suffix}"
            return f"{prefix}{text}.{suffix}"
        if tone == "aggressive":
            return f"{guide_clause}. {text}. I need this handled immediately."
        if tone == "dry":
            return f"{text}. Noted."
        if tone == "flirtatious":
            return f"Hey you, {text}. {guide_clause} :)"
        if is_question:
            return f"{text} Could you clarify?"
        return f"{text}. {guide_clause}."

    @staticmethod
    def _light_paraphrase(text: str) -> str:
        out = text
        substitutions = [
            (r"\bI need\b", "I would like"),
            (r"\bcan you\b", "could you"),
            (r"\bplease\b", "kindly"),
            (r"\breally\b", "truly"),
        ]
        for pattern, repl in substitutions:
            out = re.sub(pattern, repl, out, flags=re.IGNORECASE)
        return out

    def _extract_context_profile(self, text: str) -> Dict[str, object]:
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
        }

    def _rewrite_by_context(self, text: str, target_tone: str, context: Dict[str, object]) -> str:
        out = text
        intent_kind = str(context.get("intent_kind", "statement"))
        has_urgency = bool(context.get("has_urgency", False))
        toxicity = bool(context.get("toxicity", False))

        if toxicity and target_tone in {"friendly", "neutral", "dry"}:
            out = re.sub(r"\byou\b", "this", out, flags=re.IGNORECASE)
            out = re.sub(r"\b(i hate|hate)\b", "I strongly dislike", out, flags=re.IGNORECASE)

        if intent_kind == "request" and target_tone in {"friendly", "neutral"}:
            out = re.sub(r"^\s*(do|fix|send|give)\b", "Please \\1", out, flags=re.IGNORECASE)
        if intent_kind == "complaint" and target_tone == "neutral":
            out = f"I want to address an issue: {out}"
        if intent_kind == "emotion" and target_tone == "friendly":
            out = f"I wanted to share how I feel: {out}"
        if has_urgency and target_tone != "flirtatious" and "as soon as possible" not in out.lower():
            out = out.rstrip(".!?") + " as soon as possible"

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
    def _first_clause(text: str) -> str:
        parts = re.split(r"[.!?]", text)
        first = parts[0].strip() if parts else text.strip()
        return first or "I understand your point"

    @staticmethod
    def _fluency_score(text: str) -> float:
        words = text.split()
        if not words:
            return 0.0
        length_penalty = 1.0 - min(abs(len(words) - 18) / 30.0, 0.65)
        punctuation_bonus = 0.1 if text[-1] in ".!?" else 0.0
        caps_penalty = 0.2 if sum(1 for c in text if c.isupper()) > max(4, len(text) * 0.25) else 0.0
        return max(0.0, min(1.0, length_penalty + punctuation_bonus - caps_penalty))

    @staticmethod
    def _finalize_punctuation(text: str, tone: str) -> str:
        out = " ".join(text.split()).strip(" .")
        if tone == "flirtatious":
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
