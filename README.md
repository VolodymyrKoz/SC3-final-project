# Tone Analyzer

Premium-style web application built with Python + Flask that analyzes message tone and provides rewrites.

## Features

- Ensemble ML tone classification (`friendly`, `aggressive`, `dry`, `flirtatious`, `neutral`)
- Rule-based enhancement for punctuation, emojis, and intensity cues
- Confidence scores and per-tone probability breakdown
- Short human explanation of why the tone was selected
- ML rewrite ranker (feature + TF-IDF pair classifiers) with context-aware rewriting
- High-end responsive UI inspired by your mock layout
- CSV spreadsheet training (`data/tone_training_data.csv`) for continuous relearning

## Stack

- Python 3
- Flask
- scikit-learn (`TfidfVectorizer` + `LogisticRegression`)
- Vanilla JS + CSS

## Run Locally

On macOS, use `python3` (the `python` command is often not installed):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python app.py
```

Open: `http://127.0.0.1:5000`

## Project Structure

- `app.py` - Flask routes and API endpoints
- `tone_engine.py` - ensemble ML + rule logic and rewrite engine
- `data/tone_training_data.csv` - training spreadsheet used by the model
- `retrain.py` - 5-fold evaluation script for dataset quality checks
- `templates/index.html` - main UI
- `static/css/styles.css` - visual design
- `static/js/app.js` - frontend behavior

## Relearn with Spreadsheet

1. Edit rows in `data/tone_training_data.csv` (`text,tone` format). Use only: `friendly`, `aggressive`, `dry`, `flirtatious`, `neutral` (legacy labels like `passive_aggressive` are auto-mapped to `aggressive`).
2. Add rewrite examples in `data/rewrite_training_data.csv` (`source_text,source_tone,target_tone,audience,rewritten_text,label` where `label` is `1` good / `0` bad).
3. Run:
   - `python retrain.py` (evaluates tone models and the rewrite ranker; use `python3` if `python` is missing)
4. Restart app:
   - `python app.py` (after activating the venv)

The engine automatically retrains tone + rewrite ML models from CSV data on startup.
