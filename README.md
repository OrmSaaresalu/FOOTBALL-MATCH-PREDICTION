# Premier League match result prediction

**Author:** Orm Saaresalu (University of Tartu, LTAT.02.002 Introduction to Data Science, project D13)

## Goal
Predict before kick-off whether a Premier League match ends in a home win, draw or away win, and compare this with always guessing a home win.

## Data
Premier League matches of the seasons 2009/10-2024/25 from [football-data.co.uk](https://www.football-data.co.uk/).

## Method
Each team's average form over its previous 5 matches as features; time-based split (train 2009/10-2022/23, validation 2023/24, test 2024/25); baseline "always home win" vs logistic regression, random forest and gradient boosting.

## Result
On the test season 2024/25: baseline accuracy 0.408, logistic regression 0.499.

## Files
- `IDS2026_HW10.ipynb` - the whole analysis
- `IDS2026_HW07.ipynb` - data description
- `data/` - season CSV files, downloaded when the notebook runs

## How to repeat
Install `pandas numpy scikit-learn matplotlib jupyter`, open `IDS2026_HW10.ipynb` and run Kernel > Restart & Run All.
