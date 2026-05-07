# Tone Analyzer

Premium-style web application built with Python + Flask that analyzes message tone and provides rewrites.

## Features

- Ensemble ML tone classification (`friendly`, `aggressive`, `dry`, `flirtatious`, `neutral`)
- Rule-based enhancement for punctuation, emojis, and intensity cues
- Confidence scores and per-tone probability breakdown
- Short human explanation of why the tone was selected
- Rewrite generator to transform text into a selected target tone
- High-end responsive UI inspired by your mock layout
- CSV spreadsheet training (`data/tone_training_data.csv`) for continuous relearning

## Stack

- Python 3
- Flask
- scikit-learn (`TfidfVectorizer` + `LogisticRegression`)
- Vanilla JS + CSS

## Run Locally

```bash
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

1. Edit rows in `data/tone_training_data.csv` (`text,tone` format).
2. Run:
   - `python retrain.py` (checks quality and confidence)
3. Restart app:
   - `python app.py`

The engine automatically retrains from the spreadsheet on startup.
