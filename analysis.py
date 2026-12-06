"""Premier League match result prediction (project D13).
Run: python analysis.py   (downloads the season CSVs into data/ if missing, writes figures and results to out/)"""
import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, log_loss, f1_score, confusion_matrix

os.makedirs("data", exist_ok=True)
os.makedirs("out", exist_ok=True)
BASE = "https://raw.githubusercontent.com/datasets/football-datasets/main/datasets/premier-league/season-{}.csv"
LABELS = ["A", "D", "H"]

# ---------- 1. data ----------
def load():
    frames = []
    for y in range(2009, 2025):
        code = f"{y % 100:02d}{(y + 1) % 100:02d}"
        path = f"data/season-{code}.csv"
        if not os.path.exists(path):
            pd.read_csv(BASE.format(code)).to_csv(path, index=False)
        d = pd.read_csv(path)
        d["Season"] = f"20{code[:2]}/{code[2:]}"
        frames.append(d)
    data = pd.concat(frames, ignore_index=True)
    data["Date"] = pd.to_datetime(data["Date"])
    return data.sort_values(["Date", "HomeTeam"]).reset_index(drop=True)

# ---------- 2. features ----------
def form_features(data, window=5):
    """Average of each team's previous `window` matches (shift(1): the match itself is never included)."""
    def rows(side, other):
        return pd.DataFrame({"mid": data.index, "Date": data["Date"], "Team": data[side + "Team"],
                             "GF": data["FT" + side[0] + "G"], "GA": data["FT" + other[0] + "G"],
                             "Shots": data[side[0] + "S"], "SoT": data[side[0] + "ST"]})
    long = pd.concat([rows("Home", "Away"), rows("Away", "Home")]).sort_values(["Team", "Date", "mid"])
    long["Pts"] = np.where(long["GF"] > long["GA"], 3, np.where(long["GF"] == long["GA"], 1, 0))
    stats = ["Pts", "GF", "GA", "Shots", "SoT"]
    for s in stats:
        long["form_" + s] = long.groupby("Team")[s].transform(lambda x: x.shift(1).rolling(window, min_periods=3).mean())
    cols = ["form_" + s for s in stats]
    home = long.merge(data[["HomeTeam"]].reset_index().rename(columns={"index": "mid"}), left_on=["mid", "Team"], right_on=["mid", "HomeTeam"])[["mid"] + cols]
    away = long.merge(data[["AwayTeam"]].reset_index().rename(columns={"index": "mid"}), left_on=["mid", "Team"], right_on=["mid", "AwayTeam"])[["mid"] + cols]
    out = (home.rename(columns={c: "home_" + c for c in cols}).merge(away.rename(columns={c: "away_" + c for c in cols}), on="mid"))
    for s in stats:
        out["diff_" + s] = out["home_form_" + s] - out["away_form_" + s]
    return out, ["diff_" + s for s in stats]

def elo_ratings(data, k=20, home_adv=60, carry=0.75):
    """Elo rating of both teams BEFORE each match; ratings are pulled 25% back to 1500 between seasons."""
    r, before_h, before_a, history, last = {}, [], [], [], None
    for row in data.itertuples():
        for t in (row.HomeTeam, row.AwayTeam):
            r.setdefault(t, 1500.0)
        if last is not None and row.Season != last:
            for t in r:
                r[t] = 1500 + (r[t] - 1500) * carry
        last = row.Season
        rh, ra = r[row.HomeTeam], r[row.AwayTeam]
        before_h.append(rh); before_a.append(ra)
        expected = 1 / (1 + 10 ** (-(rh + home_adv - ra) / 400))
        score = {"H": 1, "D": 0.5, "A": 0}[row.FTR]
        gd = abs(row.FTHG - row.FTAG)
        mult = 1 if gd <= 1 else (1.5 if gd == 2 else (11 + gd) / 8)
        delta = k * mult * (score - expected)
        r[row.HomeTeam] += delta; r[row.AwayTeam] -= delta
        history.append((row.Date, row.HomeTeam, r[row.HomeTeam])); history.append((row.Date, row.AwayTeam, r[row.AwayTeam]))
    return np.array(before_h), np.array(before_a), pd.DataFrame(history, columns=["Date", "Team", "Elo"])

data = load()
form, diff_cols = form_features(data)
data["elo_home"], data["elo_away"], elo_hist = elo_ratings(data)
data["diff_elo"] = data["elo_home"] - data["elo_away"]
table = (data[["Season", "Date", "HomeTeam", "AwayTeam", "FTR", "diff_elo"]].reset_index().rename(columns={"index": "mid"}).merge(form[["mid"] + diff_cols], on="mid"))
n_all = len(table)
table = table.dropna().reset_index(drop=True)

# ---------- 3. time-based split ----------
train = table[table["Season"] < "2023/24"]; valid = table[table["Season"] == "2023/24"]; test = table[table["Season"] == "2024/25"]
prior = train["FTR"].value_counts(normalize=True).reindex(LABELS)

def scores(pred, proba, df):
    return {"accuracy": accuracy_score(df["FTR"], pred), "log_loss": log_loss(df["FTR"], proba, labels=LABELS), "macro_f1": f1_score(df["FTR"], pred, average="macro")}

def baseline(df):
    return scores(np.full(len(df), "H"), np.tile(prior.values, (len(df), 1)), df)

lr = lambda C=1.0: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
models = {
    "Form (5 matches)": (lr(), diff_cols),
    "Elo rating": (lr(), ["diff_elo"]),
    "Elo + form": (lr(), ["diff_elo"] + diff_cols),
    "Random forest": (RandomForestClassifier(n_estimators=300, min_samples_leaf=10, random_state=1), ["diff_elo"] + diff_cols),
    "Gradient boosting": (GradientBoostingClassifier(n_estimators=100, max_depth=2, learning_rate=0.05, random_state=1), ["diff_elo"] + diff_cols),
}
res = {"n_matches": len(data), "n_used": len(table), "n_train": len(train), "n_valid": len(valid), "n_test": len(test),
       "baseline": {"valid": baseline(valid), "test": baseline(test)}, "models": {}}
fitted = {}
for name, (m, cols) in models.items():
    m.fit(train[cols], train["FTR"]); fitted[name] = (m, cols)
    res["models"][name] = {s: scores(m.predict(df[cols]), m.predict_proba(df[cols]), df) for s, df in [("valid", valid), ("test", test)]}
best = min(res["models"], key=lambda n: res["models"][n]["valid"]["log_loss"])  # chosen on validation only
res["chosen"] = best
m, cols = fitted[best]
pred_test = m.predict(test[cols]); proba_test = m.predict_proba(test[cols])
res["confusion_test"] = confusion_matrix(test["FTR"], pred_test, labels=LABELS).tolist()
rng = np.random.default_rng(1)
def boot(correct): return np.percentile([rng.choice(correct, len(correct)).mean() for _ in range(2000)], [2.5, 97.5]).tolist()
res["ci_test"] = {"Baseline": boot((test["FTR"] == "H").values.astype(int))}
for name in models:
    mm, cc = fitted[name]
    res["ci_test"][name] = boot((mm.predict(test[cc]) == test["FTR"].values).astype(int))
res["coef_home_win"] = dict(zip(cols, m[-1].coef_[2].round(3))) if best.startswith(("Form", "Elo")) else {}
json.dump(res, open("out/results.json", "w"), indent=1, default=float)

# ---------- 4. figures (vector, drawn at poster size: 1 inch = 25.4 mm) ----------
from matplotlib import font_manager as fm
for f in ["Lora-Regular", "Lora-Bold", "NothingYouCouldDo-Regular"]:
    if os.path.exists(f"fonts/{f}.ttf"): fm.fontManager.addfont(f"fonts/{f}.ttf")
INK, GREEN, AMBER, SAGE, GREY, RULE = "#1b1f2a", "#14305c", "#e07a1f", "#a9bcd6", "#9a9ea6", "#dfdcd2"
plt.rcParams.update({"font.family": "Lora", "font.size": 20, "svg.fonttype": "path", "axes.edgecolor": INK, "axes.linewidth": 1.2,
                     "xtick.color": INK, "ytick.color": INK, "text.color": INK, "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False})
HAND = dict(family="Nothing You Could Do", fontsize=25, color=GREEN)
ARROW = dict(arrowstyle="-|>", color=GREEN, lw=1.8, connectionstyle="arc3,rad=-0.3", shrinkA=2, shrinkB=4)
MM = 1 / 25.4
def tidy(ax, grid="y"):
    ax.tick_params(length=6, width=1.2, pad=6)
    ax.grid(axis=grid, color=RULE, lw=1.0); ax.set_axisbelow(True)

# Figure 1: results per season
shares = table.groupby("Season")["FTR"].value_counts(normalize=True).unstack()[["H", "D", "A"]] * 100
fig, ax = plt.subplots(figsize=(244 * MM, 138 * MM))
x = np.arange(len(shares)); i20 = list(shares.index).index("2020/21")
for k, lab, col in [("H", "Home win", GREEN), ("D", "Draw", GREY), ("A", "Away win", AMBER)]:
    ax.plot(x, shares[k], color=col, lw=3, marker="o", ms=7)
    ax.text(x[-1] + 0.4, shares[k].iloc[-1], lab, color=col if k != "A" else "#b25a0a", va="center", fontweight="bold")
ax.annotate("no fans in the\nstadiums!", xy=(i20, shares["H"].iloc[i20] + 1), xytext=(i20 - 8.6, 58.5), arrowprops=dict(ARROW, connectionstyle="arc3,rad=0.3"), **HAND)
ax.set_xticks(x[::3]); ax.set_xticklabels([shares.index[i][:4] for i in x[::3]])
ax.set_xlim(-0.4, len(x) + 3.6); ax.set_ylim(10, 66); ax.set_yticks([10, 20, 30, 40, 50])
ax.set_ylabel("Share of matches, %"); ax.set_xlabel("Season (start year)"); tidy(ax)
fig.tight_layout(pad=0.4); fig.savefig("out/fig_results.svg", transparent=True); plt.close(fig)

# Figure 2: Elo ratings over time
fig, ax = plt.subplots(figsize=(274 * MM, 200 * MM))
ends = []
for team, col in [("Man City", GREEN), ("Liverpool", AMBER), ("Chelsea", GREY)]:
    h = elo_hist[elo_hist["Team"] == team]
    ax.plot(h["Date"], h["Elo"], lw=2.0, color=col)
    ends.append((team, col, h["Elo"].iloc[-1]))
xmax = elo_hist["Date"].max()
ends.sort(key=lambda t: t[2]); last_y = -1e9
for team, col, y in ends:
    y = max(y, last_y + 48); last_y = y
    ax.text(xmax + pd.Timedelta(days=80), y, team, color=col if team != "Liverpool" else "#b25a0a", va="center", fontweight="bold")
hc = elo_hist[elo_hist["Team"] == "Chelsea"]; lo = hc.loc[hc["Elo"].idxmin()]
ax.annotate("Chelsea's\nbad spell", xy=(lo["Date"], lo["Elo"]), xytext=(lo["Date"] - pd.Timedelta(days=1700), 1432), arrowprops=dict(ARROW, connectionstyle="arc3,rad=0.3"), **HAND)
ax.set_xlim(elo_hist["Date"].min(), xmax + pd.Timedelta(days=1000)); ax.set_ylim(1395, 1870)
ax.set_ylabel("Elo rating"); ax.set_xlabel("Date"); tidy(ax)
fig.tight_layout(pad=0.4); fig.savefig("out/fig_elo.svg", transparent=True); plt.close(fig)

# Figure 3: test accuracy, horizontal bars with 95% intervals
order = ["Baseline"] + list(models)
lab = {"Baseline": "Baseline\n(home win)", "Form (5 matches)": "Form\n(5 matches)", "Elo rating": "Elo rating", "Elo + form": "Elo + form",
       "Random forest": "Random\nforest", "Gradient boosting": "Gradient\nboosting"}
acc = {"Baseline": res["baseline"]["test"]["accuracy"], **{n: res["models"][n]["test"]["accuracy"] for n in models}}
fig, ax = plt.subplots(figsize=(244 * MM, 170 * MM))
ypos = np.arange(len(order))[::-1]
for y, n in zip(ypos, order):
    col = GREEN if n == best else (GREY if n == "Baseline" else SAGE)
    lo_, hi_ = res["ci_test"][n]
    ax.barh(y, acc[n], height=0.66, color=col, zorder=2)
    ax.plot([lo_, hi_], [y, y], color=INK, lw=2.4, zorder=3); ax.plot([lo_, lo_], [y - .13, y + .13], color=INK, lw=2.4, zorder=3); ax.plot([hi_, hi_], [y - .13, y + .13], color=INK, lw=2.4, zorder=3)
    ax.text(0.012, y, f"{acc[n]:.3f}", color="#fff" if n == best else INK, va="center", fontweight="bold", fontsize=20, zorder=4)
ax.set_yticks(ypos); ax.set_yticklabels([lab[n] for n in order], fontsize=18)
ax.set_xlim(0, 0.8); ax.set_xticks([0, .1, .2, .3, .4, .5, .6])
ax.set_xlabel("Accuracy on unseen season 2024/25\n(line: 95% interval)"); tidy(ax, "x")
ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
ax.text(0.605, ypos[-2], "complex models:\nno better than\nElo alone", va="center", **HAND)
fig.tight_layout(pad=0.4); fig.savefig("out/fig_accuracy.svg", transparent=True); plt.close(fig)
print(json.dumps({k: res[k] for k in ["n_matches", "n_used", "n_train", "n_valid", "n_test", "chosen"]}))
print(res["ci_test"][best], res["confusion_test"])
