# Netherlands vs Japan — FIFA 2026 Match Predictor

Predicts the outcome of a Netherlands vs Japan clash at FIFA 2026 using 150 years of real international match data.

---

## The problem with H2H-only models

Netherlands and Japan have met just 3 times (2009 friendly, 2010 World Cup, 2013 friendly — all Netherlands wins). Three data points is nowhere near enough to train a classifier. Any model built only on those 3 results would just memorise them, not learn anything useful.

The fix: train on the full international match dataset — 46,000+ real matches across all teams. The model learns what team profiles actually predict match outcomes across football in general. Netherlands and Japan's current stats are then fed into that model at prediction time. The H2H sample size stops mattering entirely.

---

## How it works

1. Loads `data/results.csv` — 49,000+ matches from 1872 to 2026
2. For every match, computes rolling stats for both teams using only their history *before* that match date (no data leakage)
3. Labels each row with the actual result
4. Trains an XGBoost classifier on those 46,000 rows
5. Computes current stats for Netherlands and Japan from their full histories and outputs probabilities

---

## Result

```
Netherlands : 879 matches in history
Japan       : 790 matches in history

Metric                  Netherlands          Japan
win_rate                      0.515          0.494
goals_scored                  2.094          1.827
goal_diff                     0.870          0.675
form_5                        0.600          1.000
form_10                       0.600          0.700

PREDICTION: NETHERLANDS WIN
Confidence: 45.8%

Netherlands Win   45.8%  ████████████████
Draw              26.6%  █████████
Japan Win         27.5%  █████████
```

Netherlands are slight favourites based on their historical profile — better goal difference and more goals scored on average. Japan's recent form (form_5 = 1.0) is notable though, which is why this is genuinely close.

---

## Project structure

```
ned-jpn/
├── data/
│   └── results.csv     # 49k+ international results (1872–2026)
├── models/             # saved model after training (gitignored)
├── features.py         # data loading, rolling stats, training + inference rows
├── model.py            # XGBoost training, calibration, save/load, predict
├── run.py              # entry point
└── requirements.txt
```

---

## Setup and usage

```bash
python -m venv venv
source venv/bin/activate    # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Train and predict (~3 min first run)
python run.py

# After the first run, skip retraining
python run.py --cached
```

---

## Model accuracy

55.7% cross-validated accuracy. Random guessing on a 3-outcome problem gives 33%. The sport's irreducible randomness puts the practical ceiling around 60–65% with aggregate stats alone, so this is a solid result.

---

## Data source

[martj42/international-football-results](https://github.com/martj42/international-football-results)
