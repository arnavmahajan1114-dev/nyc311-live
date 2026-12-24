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
from sklearn.metrics import roc_auc_score, roc_curve, mean_absolute_error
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

# Dashboard: plain SVG/HTML charts, so no extra packages are needed
esc = lambda x: html.escape(str(x))
def table(t): return '<div class="w">' + t.to_html(index=False, border=0) + "</div>"
def card(title, body, wide=False): return f'<section{" class=wide" if wide else ""}><h2>{title}</h2>{body}</section>'
def svg(w, h, body): return f'<svg viewBox="0 0 {w} {h}">{body}</svg>'
def text(x, y, t, anchor="start"): return f'<text x="{x:.0f}" y="{y:.0f}" text-anchor="{anchor}">{esc(t)}</text>'
def bars(pairs, unit=""):
    hi = max([v for _, v in pairs] + [1e-9])
    return "".join(f'<div class="r"><span>{esc(a)}</span><i><b style="width:{max(v,0)/hi*100:.1f}%"></b></i><span>{v:,}{unit}</span></div>' for a, v in pairs)
COL = ["#1687a7", "#e0663f", "#7a5cc2", "#3a9d5d", "#c99a12", "#8a8a8a"]
def lines(sets, labels, lo=None, hi=None, dots=(), xs=()):
    lo = min(min(v) for v in sets) if lo is None else lo; hi = max(max(v) for v in sets) if hi is None else hi
    n = max(map(len, sets)); X = lambda i: 50 + i * 540 / (n - 1); Y = lambda v: 180 - (v - lo) / ((hi - lo) or 1) * 165
    out = "".join(f'<line x1="50" x2="590" y1="{Y(v)}" y2="{Y(v)}" stroke="#8884"/>' + text(44, Y(v) + 4, f"{v:,.0f}" if hi > 2 else f"{v:.1f}", "end") for v in np.linspace(lo, hi, 4))
    for k, vals in enumerate(sets):
        out += f'<polyline fill="none" stroke="{COL[k]}" stroke-width="2" points="' + " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(vals)) + '"/>'
    out += "".join(f'<circle cx="{X(i)}" cy="{Y(sets[0][i])}" r="4" fill="{COL[1]}"/>' for i in dots)
    out += "".join(text(X(i), 198, t, "middle") for i, t in xs)
    key = "".join(f'<span style="color:{COL[k]}">■ {esc(l)}</span> ' for k, l in enumerate(labels))
    return svg(610, 205, out) + f"<p>{key}</p>"
def donut(pairs):
    total = sum(v for _, v in pairs); at = 0; out = ""; key = ""
    for k, (name, v) in enumerate(pairs):
        p = v / total * 100
        out += f'<circle cx="21" cy="21" r="15.9" fill="none" stroke="{COL[k % 6]}" stroke-width="8" pathLength="100" stroke-dasharray="{p} {100-p}" stroke-dashoffset="{25-at}"/>'
        key += f'<div><span style="color:{COL[k % 6]}">■</span> {esc(name)}: {p:.1f}%</div>'; at += p
    return f'<div class="d">{svg(42, 42, out)}<div>{key}</div></div>'

flow = ["NYC Open Data API", "Cleaning", "SQL and statistics", "Forecast and anomalies", "Clustering", "ML models", "Dashboard and Excel"]
diagram = '<div class="flow">' + "<em>→</em>".join(f"<div>{f}</div>" for f in flow) + "</div><p>GitHub Actions is scheduled to run this every day.</p>"

heat = pd.crosstab(d.weekday, d.hour).reindex(index=range(7), columns=range(24), fill_value=0); top_cell = heat.values.max()
cells = "".join(text(30, 22 + r * 20, day, "end") + "".join(f'<rect x="{36+h*23}" y="{8+r*20}" width="21" height="18" fill="{COL[0]}" fill-opacity="{.08+.92*heat.loc[r,h]/top_cell:.2f}"><title>{day} {h}:00: {heat.loc[r,h]:,}</title></rect>' for h in range(24)) for r, day in enumerate("Mon Tue Wed Thu Fri Sat Sun".split()))
cells += "".join(text(46 + h * 23, 162, h, "middle") for h in range(0, 24, 3))

closed = d.hours.dropna()
bins = pd.cut(closed, [-1, 1, 6, 24, 72, 168, np.inf], labels=["under 1h", "1-6h", "6-24h", "1-3 days", "3-7 days", "over 7 days"]).value_counts(sort=False)
dow = daily.groupby(daily.day.dt.dayofweek).n.mean().round().astype(int)
month = daily.groupby(daily.day.dt.to_period("M")).n.mean().round().astype(int)
channel = d.open_data_channel_type.value_counts().head(6)

marks = [i for i, day in enumerate(s.index.strftime("%d %b %Y")) if day in set(odd.day)]
ticks = [(i, s.index[i].strftime("%b %y")) for i in range(15, len(s) - 15, 60)]
actual = s[-28:].tolist()

lo, hi = xy.min(0), xy.max(0); pos = (xy - lo) / np.where(hi - lo == 0, 1, hi - lo)
scatter = "".join(f'<circle cx="{20+px*560:.0f}" cy="{220-py*200:.0f}" r="6" fill="{COL[g]}"><title>{esc(n)} (group {g+1})</title></circle>' for (px, py), g, n in zip(pos, km.labels_, prof.index))
shape = [prof[km.labels_ == g].mean().reindex(range(24), fill_value=0).mul(100).tolist() for g in range(km.n_clusters)]

rocs = []
grid = np.linspace(0, 1, 101)
for mod in models.values():
    fpr, tpr, _ = roc_curve(yte, mod.predict_proba(Xte)[:, 1]); rocs.append(np.interp(grid, fpr, tpr).tolist())
pred_yes = models[best].predict(Xte)
cm = pd.crosstab(yte, pred_yes).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
matrix = pd.DataFrame({"": ["Actually slower", "Actually within 24h"], "Predicted slower": cm[0].values, "Predicted within 24h": cm[1].values})

c, b = top("complaint_type"), top("borough")
kpis = [("Requests, last year", f"{int(s.sum()):,}"), ("Average per day", f"{s.mean():,.0f}"), ("Closed within 24h", f"{d.fast.mean():.0%}"), ("Median hours to close", f"{closed.median():.1f}")]
pairs = lambda t, col: list(zip(t.name, t[col]))
sections = [
    card("Project workflow", diagram, True),
    card("Daily requests (dots mark unusual days)", lines([s.tolist()], ["Requests"], dots=marks, xs=ticks), True),
    card("Average daily requests by month", bars([(str(k), int(v)) for k, v in month.items()])),
    card("Average by weekday", bars([(n, int(dow[i])) for i, n in enumerate("Mon Tue Wed Thu Fri Sat Sun".split())])),
    card("When requests arrive (darker = more)", svg(590, 170, cells), True),
    card("Top complaints", bars(pairs(c, "requests"))), card("Share closed within 24h, by complaint", bars(pairs(c, "closed_24h_pct"), "%")),
    card("Boroughs", bars(pairs(b, "requests"))), card("How requests are made", donut(list(channel.items()))),
    card("Time taken to close", bars([(k, int(v)) for k, v in bins.items()])), card("Statistical tests", table(tests)),
    card("Forecast check: last 28 days", lines([actual, pred], ["Actual", "Forecast"]) + f"<p>Average error {mae:,.0f}; same day last week {base:,.0f}.</p>"),
    card("Forecast: next 14 days", bars(future)),
    card("Complaint map (PCA of hourly pattern)", svg(600, 240, scatter) + "<p>Each dot is a complaint type; colour is its K-Means group.</p>"),
    card("Hourly pattern of each group (% of requests)", lines(shape, [f"Group {g+1}" for g in range(len(shape))], lo=0, xs=[(h, h) for h in range(0, 24, 4)])),
    card("Members of each group", table(clusters)), card("Unusual days", table(odd) if len(odd) else "<p>None found.</p>"),
    card("ROC curves (false positive rate across, true positive rate up)", lines(rocs + [grid.tolist()], list(models) + ["Guessing"], lo=0, hi=1)),
    card("Model scores", table(scores) + f"<p>Chosen on validation data: {best}.</p>"),
    card("Confusion matrix", table(matrix)), card("What the model uses (drop in AUC)", bars(list(zip(imp.feature, imp.auc_drop))))]
page = f'''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NYC 311 live analytics</title>
<style>:root{{color-scheme:light dark}}*{{box-sizing:border-box}}body{{font:14px system-ui;max-width:1100px;margin:auto;padding:16px}}
main,.kpi{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:14px}}.kpi{{grid-template-columns:repeat(auto-fit,minmax(200px,1fr));margin-bottom:14px}}
section,.kpi div{{border:1px solid #8884;border-radius:12px;padding:14px;min-width:0}}.wide{{grid-column:1/-1}}h2{{font-size:15px;margin:0 0 10px}}.kpi b{{display:block;font-size:28px;color:#1687a7}}
svg{{width:100%}}text{{fill:currentColor;font-size:11px}}.w{{overflow:auto;max-height:320px}}td,th{{padding:4px 8px;text-align:left}}
.r{{display:grid;grid-template-columns:34% 1fr 5em;gap:8px;margin:3px 0}}.r i{{background:#8882}}.r b{{display:block;height:100%;background:#1687a7}}
.d{{display:flex;gap:20px;align-items:center}}.d svg{{width:160px}}.flow{{display:flex;flex-wrap:wrap;gap:8px;align-items:center}}.flow div{{border:2px solid #1687a7;border-radius:8px;padding:8px 12px}}.flow em{{font-style:normal}}</style>
<h1>NYC 311 live analytics</h1>{"<p><strong>DEMO: FAKE DATA</strong></p>" if DEMO else ""}<p>Updated {TODAY}. {len(d):,} requests analysed in detail.</p>
<div class="kpi">''' + "".join(f"<div>{k}<b>{v}</b></div>" for k, v in kpis) + "</div><main>" + "".join(sections) + "</main>"
open("docs/index.html", "w").write(page)
pd.DataFrame(future, columns=["day", "forecast"]).to_csv("outputs/forecast.csv", index=False)
with pd.ExcelWriter("outputs/report.xlsx") as w:
    for name, t in dict(complaints=c, boroughs=b, tests=tests, models=scores, anomalies=odd, clusters=clusters).items():
        t.to_excel(w, sheet_name=name, index=False)
print(scores.to_string(index=False)); print("forecast MAE", round(mae), "baseline", round(base), "| rows", len(d))
