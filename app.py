from __future__ import annotations

from flask import Flask, jsonify, render_template, request

from tone_engine import ToneEngine

app = Flask(__name__)
engine = ToneEngine()


@app.route("/")
def index():
    return render_template("index.html", tones=engine.tones, audiences=engine.audiences)


@app.route("/api/analyze", methods=["POST"])
def analyze_text():
    payload = request.get_json(silent=True) or {}
    text = payload.get("text", "")
    result = engine.analyze(text)
    return jsonify(
        {
            "tone": result.tone,
            "confidence": result.confidence,
            "explanation": result.explanation,
            "probabilities": result.probabilities,
            "ml_breakdown": result.ml_breakdown,
        }
    )


@app.route("/api/rewrite", methods=["POST"])
def rewrite_text():
    payload = request.get_json(silent=True) or {}
    text = payload.get("text", "")
    target_tone = payload.get("target_tone", "neutral")
    audience = payload.get("audience", "general")
    result = engine.rewrite(text, target_tone, audience)
    return jsonify(
        {
            "rewritten_text": result.rewritten_text,
            "target_tone": result.target_tone,
            "audience": result.audience,
            "source_tone": result.source_tone,
            "ml_confidence": result.ml_confidence,
            "candidates_scored": result.candidates_scored,
        }
    )


if __name__ == "__main__":
    app.run(debug=True)
