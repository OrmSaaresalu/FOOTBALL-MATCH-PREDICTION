# Premier League match result prediction (project D13)

**Author:** Orm Saaresalu, University of Tartu, LTAT.02.002 Introduction to Data Science (autumn 2026)

## Goal
Predict before kick-off whether a Premier League match ends in a home win, draw or away win, and compare this with always guessing a home win.

## Data
6,080 Premier League matches of the seasons 2009/10-2024/25 from [football-data.co.uk](https://www.football-data.co.uk/).

## Method
Elo rating and 5-match form of both teams as features, time-based split (train 2009/10-2022/23, validation 2023/24, test 2024/25), logistic regression compared with random forest and gradient boosting.

## Result
Test season 2024/25: baseline accuracy 0.408, Elo model 0.517. See `D13_poster.pdf`.

## Files
- `analysis.py` - whole analysis: data loading, features, models, figures, results
- `IDS2026_HW07.ipynb` - data description and project understanding
- `IDS2026_HW10.ipynb` - data preparation, modelling and evaluation (first version)
- `D13_poster.pdf` - the poster
- `data/` - season CSV files (downloaded automatically)
- `out/` - figures (SVG) and `results.json`, created by `analysis.py`

## How to repeat
Install `pandas numpy scikit-learn matplotlib` and run `python analysis.py`.
