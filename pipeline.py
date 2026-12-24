"""NYC 311 live analytics. `python pipeline.py` uses live data; `--demo` uses fake data to test the code."""
import sys, json, sqlite3, html, datetime as dt
from urllib.parse import urlencode
from urllib.request import urlopen
import numpy as np, pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.compose import make_column_transformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score, mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder

API = "https://data.cityofnewyork.us/resource/erm2-nwe9.json?"
DEMO = "--demo" in sys.argv
TODAY = dt.date.today()
CATS = ["complaint_type", "agency", "borough", "open_data_channel_type"]

def get(**q):
    with urlopen(API + urlencode({"$" + k: v for k, v in q.items()}), timeout=180) as r:
        return pd.DataFrame(json.load(r))

def between(a, b):
    return f"created_date >= '{a}T00:00:00' AND created_date < '{b}T00:00:00'"

def load():
    if DEMO:
        g = np.random.default_rng(0); n = 6000
        d = pd.DataFrame({c: g.choice([f"{c[:5]}_{i}" for i in range(8)], n) for c in CATS})
        t = pd.Timestamp(TODAY - dt.timedelta(44)) + pd.to_timedelta(g.uniform(0, 14 * 24, n), unit="h")
        d["created_date"] = t
        d["closed_date"] = t + pd.to_timedelta(g.exponential(30, n), unit="h")
        days = pd.date_range(end=TODAY - dt.timedelta(1), periods=365)
        return d, pd.DataFrame({"day": days, "n": g.poisson(9000 + 900 * (days.dayofweek < 5), 365)})
    daily = get(select="date_trunc_ymd(created_date) as day, count(*) as n", where=between(TODAY - dt.timedelta(365), TODAY),
                group="day", order="day", limit=400)
    # 14 full days, old enough that we know whether each request closed within 24 hours
    cols = ",".join(["created_date", "closed_date"] + CATS)
    d = pd.concat([get(select=cols, where=between(TODAY - dt.timedelta(i), TODAY - dt.timedelta(i - 1)), limit=50000)
                   for i in range(44, 30, -1)], ignore_index=True)
    return d, daily

d, daily = load()
# Clean
d["created_date"] = pd.to_datetime(d.created_date); d["closed_date"] = pd.to_datetime(d.get("closed_date"))
d[CATS] = d[CATS].fillna("Unknown")
d["hours"] = (d.closed_date - d.created_date).dt.total_seconds() / 3600
d.loc[d.hours < 0, "hours"] = np.nan
d["fast"] = (d.hours <= 24).astype(int)
d["hour"] = d.created_date.dt.hour; d["weekday"] = d.created_date.dt.dayofweek
d = d.sort_values("created_date").reset_index(drop=True)
daily["day"] = pd.to_datetime(daily.day); daily["n"] = daily.n.astype(int)

# SQL
con = sqlite3.connect(":memory:"); d[CATS + ["fast", "hours"]].to_sql("r", con, index=False)
def top(col):
    return pd.read_sql(f"SELECT {col} name, COUNT(*) requests, ROUND(100*AVG(fast),1) closed_24h_pct FROM r GROUP BY 1 ORDER BY 2 DESC LIMIT 10", con)

# Statistics
chi = stats.chi2_contingency(pd.crosstab(d.borough, d.fast))
v = np.sqrt(chi[0] / (len(d) * (min(d.borough.nunique(), 2) - 1)))
kw = stats.kruskal(*[g.hours.dropna() for _, g in d.groupby("borough") if g.hours.notna().sum() > 5])
tests = pd.DataFrame([["Chi-square: borough vs closed in 24h", f"{chi[1]:.2g}", f"Cramer's V {v:.3f}"],
                      ["Kruskal-Wallis: hours to close by borough", f"{kw.pvalue:.2g}", ""]], columns=["test", "p_value", "effect"])

# Forecast daily volume, compared with a same-day-last-week baseline
s = daily.set_index("day").n.asfreq("D").interpolate()
def feats(x, day):
    return [x[-1], x[-7], x[-14], np.mean(x[-7:])] + [int(day.dayofweek == i) for i in range(7)]
def fit(series):
    x = series.tolist()
    return Ridge(1.0).fit([feats(x[:i], series.index[i]) for i in range(14, len(x))], x[14:])
m = fit(s[:-28]); x = s.tolist()
pred = [m.predict([feats(x[:i], s.index[i])])[0] for i in range(len(x) - 28, len(x))]
mae = mean_absolute_error(s[-28:], pred); base = mean_absolute_error(s[-28:], s.shift(7)[-28:])
m = fit(s); future = []
for day in pd.date_range(s.index[-1] + pd.Timedelta("1D"), periods=14):
    x.append(m.predict([feats(x, day)])[0]); future.append((day.strftime("%d %b"), round(x[-1])))

# Anomalies: days far from the usual level for that weekday
med = s.groupby(s.index.dayofweek).transform("median")
res = s - med; z = 0.6745 * (res - res.median()) / (res - res.median()).abs().median()
odd = pd.DataFrame({"day": s.index.strftime("%d %b %Y"), "requests": s.values.astype(int), "score": z.round(1).values})[z.abs().values > 3.5]

# Clustering: complaint types by the hours of day they arrive
prof = pd.crosstab(d.complaint_type, d.hour, normalize="index")
prof = prof.loc[d.complaint_type.value_counts().head(30).index.intersection(prof.index)]
km = KMeans(min(4, len(prof)), n_init=10, random_state=0).fit(prof)
xy = PCA(2).fit_transform(prof)
clusters = pd.DataFrame({"complaint": prof.index, "group": km.labels_ + 1,
                         "peak_hour": prof.idxmax(axis=1).values}).sort_values("group")

# Predict: closed within 24 hours? Train on earlier requests, test on later ones
F = CATS + ["hour", "weekday"]; cut = int(len(d) * .75)
Xtr, Xte, ytr, yte = d[F][:cut], d[F][cut:], d.fast[:cut], d.fast[cut:]
ordinal = make_column_transformer((OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATS), remainder="passthrough")
models = {"Logistic regression": make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown="ignore"), F)), LogisticRegression(max_iter=1000)),
          "Random forest": make_pipeline(ordinal, RandomForestClassifier(100, min_samples_leaf=20, n_jobs=-1, random_state=0)),
          "Gradient boosting": make_pipeline(ordinal, HistGradientBoostingClassifier(random_state=0))}
# Pick the winner on a validation slice of the training period, not on the test set
k = int(cut * .8)
val = {n: roc_auc_score(ytr[k:], mod.fit(Xtr[:k], ytr[:k]).predict_proba(Xtr[k:])[:, 1]) for n, mod in models.items()}
best = max(val, key=val.get)
auc = {n: roc_auc_score(yte, mod.fit(Xtr, ytr).predict_proba(Xte)[:, 1]) for n, mod in models.items()}
scores = pd.DataFrame({"model": list(models), "validation_auc": [round(val[n], 3) for n in models], "test_auc": [round(auc[n], 3) for n in models]})
imp = permutation_importance(models[best], Xte[-5000:], yte[-5000:], scoring="roc_auc", n_repeats=5, random_state=0)
imp = pd.DataFrame({"feature": F, "auc_drop": imp.importances_mean.round(3)}).sort_values("auc_drop", ascending=False)

# Dashboard
def table(t): return '<div class="w">' + t.to_html(index=False, border=0) + "</div>"
def bars(pairs):
    hi = max(v for _, v in pairs)
    return "".join(f'<div class="r"><span>{html.escape(str(a))}</span><i><b style="width:{v/hi*100:.1f}%"></b></i><span>{v:,}</span></div>' for a, v in pairs)
def line(series):
    lo, hi = series.min(), series.max()
    pts = " ".join(f"{i*600/(len(series)-1):.1f},{150-(v-lo)/(hi-lo or 1)*140:.1f}" for i, v in enumerate(series))
    return f'<svg viewBox="0 0 600 160"><polyline points="{pts}" fill="none" stroke="var(--a)" stroke-width="1.5"/></svg><small>{int(lo):,} to {int(hi):,} requests a day</small>'
c, b = top("complaint_type"), top("borough")
sections = [
    ("Daily requests, last year", line(s)), ("Forecast, next 14 days", bars(future) + f"<p>Average error on the last 28 days (one day ahead): {mae:,.0f}. Same day last week: {base:,.0f}.</p>"),
    ("Unusual days", table(odd) if len(odd) else "<p>None found.</p>"), ("Top complaints", table(c)), ("Boroughs", table(b)),
    ("Statistical tests", table(tests)), ("Complaint groups by time of day", table(clusters)),
    ("Will it close within 24 hours?", table(scores) + f"<p>Chosen on validation data: {best}.</p>"), ("What the model uses", table(imp))]
page = f'''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NYC 311 live analytics</title>
<style>:root{{color-scheme:light dark;--a:#1687a7}}body{{font:15px system-ui;max-width:850px;margin:auto;padding:16px}}svg{{width:100%}}.w{{overflow-x:auto}}td,th{{padding:4px 8px;text-align:left}}
.r{{display:grid;grid-template-columns:30% 1fr 5em;gap:8px}}i{{background:#8883}}b{{display:block;height:100%;background:var(--a)}}</style>
<h1>NYC 311 live analytics</h1>{"<p><strong>DEMO: FAKE DATA</strong></p>" if DEMO else ""}<p>Updated {TODAY}. {len(d):,} requests analysed in detail; {int(s.sum()):,} counted over the year.</p>''' + "".join(f"<h2>{h}</h2>{x}" for h, x in sections)
open("docs/index.html", "w").write(page)
pd.DataFrame(future, columns=["day", "forecast"]).to_csv("outputs/forecast.csv", index=False)
with pd.ExcelWriter("outputs/report.xlsx") as w:
    for name, t in dict(complaints=c, boroughs=b, tests=tests, models=scores, anomalies=odd, clusters=clusters).items():
        t.to_excel(w, sheet_name=name, index=False)
print(scores.to_string(index=False)); print("forecast MAE", round(mae), "baseline", round(base), "| rows", len(d))
