"""A small marketing mix model, and a test of whether it finds an answer it was given.

Data: Meta's open Robyn sample (data/dt_simulated_weekly.csv, MIT licence), 208 weeks.
Model: geometric adstock + Hill saturation per paid channel, ridge regression with media
coefficients kept non-negative, yearly Fourier terms, trend, competitor sales, newsletter
and event dummies. Hyperparameters picked by rolling-origin CV on the first 156 weeks;
the last 52 weeks are held out.

Known-answer check: keep the real spend, replace revenue with a series built from chosen
adstock, saturation and ROI values (one channel has no effect), add noise the size of the
real residuals, and run the same pipeline on 20 noise draws.

Run: python mmm.py   (numpy, pandas, matplotlib; writes results.json and two figures)
"""
import json
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "data", "dt_simulated_weekly.csv"), parse_dates=["DATE"])
MEDIA = ["tv_S", "ooh_S", "print_S", "facebook_S", "search_S"]
NAMES = ["TV", "OOH", "Print", "Facebook", "Search"]
n = len(df)
t = np.arange(n)
P = 52.1775

ev = pd.get_dummies(df["events"].astype(str)).drop(columns=["na"], errors="ignore")
B = np.column_stack([df["competitor_sales_B"].to_numpy(float), df["newsletter"].to_numpy(float)]
                    + [f(2 * np.pi * k * t / P) for k in (1, 2) for f in (np.sin, np.cos)]
                    + [t / n] + [ev[c].to_numpy(float) for c in ev.columns])
S = df[MEDIA].to_numpy(float)
y_real = df["revenue"].to_numpy(float)

THETAS = tuple(np.round(np.arange(0, 0.81, 0.1), 2))
QS = (0.3, 0.5, 0.7)
ALPHAS = (1.0, 2.0)
LAMS = (1.0, 10.0, 100.0)
GRID = [(th, q, al) for th in THETAS for q in QS for al in ALPHAS]
FOLDS = [(104, 117), (117, 130), (130, 143), (143, 156)]
TRAIN = 156
M = len(MEDIA)


def adstock(x, th):
    out, c = np.empty_like(x), 0.0
    for i, v in enumerate(x):
        c = v + th * c
        out[i] = c
    return out


AD = {(j, th): adstock(S[:, j], th) for j in range(M) for th in THETAS}
KQ = {}
for (j, th), a in AD.items():
    pos = a[a > 0]
    for q in QS:
        KQ[(j, th, q)] = float(np.quantile(pos, q)) if len(pos) else 1.0
HILL = {(j, th, q, al): AD[(j, th)] ** al / (AD[(j, th)] ** al + KQ[(j, th, q)] ** al)
        for j in range(M) for th in THETAS for q in QS for al in ALPHAS}


def media_x(params):
    return np.column_stack([HILL[(j,) + tuple(p)] for j, p in enumerate(params)])


def fit(X, y, lam):
    keep = list(range(X.shape[1]))
    while True:
        Xk = X[:, keep]
        mu, sd = Xk.mean(0), Xk.std(0)
        sd[sd == 0] = 1.0
        Z = (Xk - mu) / sd
        w = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
        coef = w / sd
        neg = [keep[i] for i, c in enumerate(coef) if keep[i] < M and c < 0]
        if not neg:
            break
        keep = [k for k in keep if k not in neg]
    full = np.zeros(X.shape[1])
    full[keep] = coef
    return y.mean() - mu @ coef, full


def cv_rmse(params, lam, y):
    X = np.column_stack([media_x(params), B])
    errs = []
    for a, b in FOLDS:
        b0, c = fit(X[:a], y[:a], lam)
        errs.append(np.sqrt(np.mean((y[a:b] - (b0 + X[a:b] @ c)) ** 2)))
    return float(np.mean(errs))


def search(y):
    params, lam = [(0.3, 0.5, 1.0)] * M, 10.0
    best = cv_rmse(params, lam, y)
    for _ in range(3):
        changed = False
        for j in range(M):
            for g in GRID:
                trial = params.copy()
                trial[j] = g
                e = cv_rmse(trial, lam, y)
                if e < best - 1e-9:
                    best, params, changed = e, trial, True
        for l in LAMS:
            e = cv_rmse(params, l, y)
            if e < best - 1e-9:
                best, lam, changed = e, l, True
        if not changed:
            break
    return params, lam


def roi(coef, params):
    H = media_x(params)
    return np.array([coef[j] * H[:, j].sum() / S[:, j].sum() for j in range(M)])


def run(y, boots=200, full_boots=100, seed=0):
    params, lam = search(y)
    X = np.column_stack([media_x(params), B])
    b0, c = fit(X[:TRAIN], y[:TRAIN], lam)
    pred = b0 + X[TRAIN:] @ c
    mape = float(np.mean(np.abs(y[TRAIN:] - pred) / y[TRAIN:]) * 100)
    r2 = float(1 - np.sum((y[TRAIN:] - pred) ** 2) / np.sum((y[TRAIN:] - y[TRAIN:].mean()) ** 2))
    b0, c = fit(X, y, lam)
    fitted = b0 + X @ c
    res = y - fitted
    rng = np.random.default_rng(seed)
    blk = 13
    rois = []
    for _ in range(boots):
        starts = rng.integers(0, n - blk + 1, size=n // blk + 1)
        r = np.concatenate([res[s:s + blk] for s in starts])[:n]
        b0b, cb = fit(X, fitted + r, lam)
        rois.append(roi(cb, params))
    rois = np.array(rois)
    full = []  # same bootstrap, but the adstock/saturation search is repeated on every resample
    for _ in range(full_boots):
        starts = rng.integers(0, n - blk + 1, size=n // blk + 1)
        yb = fitted + np.concatenate([res[s:s + blk] for s in starts])[:n]
        pb, lb = search(yb)
        Xb = np.column_stack([media_x(pb), B])
        full.append(roi(fit(Xb, yb, lb)[1], pb))
    full = np.array(full)
    return {"roi_lo_full": np.percentile(full, 5, axis=0).tolist(), "roi_hi_full": np.percentile(full, 95, axis=0).tolist(),
            "params": [list(p) for p in params], "lam": lam, "holdout_mape": mape, "holdout_r2": r2,
            "roi": roi(c, params).tolist(), "roi_lo": np.percentile(rois, 5, axis=0).tolist(),
            "roi_hi": np.percentile(rois, 95, axis=0).tolist(), "fitted": fitted.tolist(), "resid_sd": float(res.std()),
            "baseline": (b0 + B @ c[M:]).tolist()}


real = run(y_real)
print("real data: holdout MAPE %.1f%%, R2 %.3f, lambda %s" % (real["holdout_mape"], real["holdout_r2"], real["lam"]))
for k, nm in enumerate(NAMES):
    print("  %-9s ROI %.2f  fixed [%.2f, %.2f]  full [%.2f, %.2f]  params %s" % (nm, real["roi"][k], real["roi_lo"][k], real["roi_hi"][k], real["roi_lo_full"][k], real["roi_hi_full"][k], real["params"][k]))

# known answer: same spend, chosen truth
TRUE_PARAMS = [(0.3, 0.5, 1.0), (0.6, 0.5, 2.0), (0.3, 0.5, 1.0), (0.2, 0.3, 1.0), (0.0, 0.5, 1.0)]
TRUE_ROI = np.array([10.0, 2.0, 0.0, 20.0, 18.0])  # near the real-data estimates; print has no effect
Ht = media_x(TRUE_PARAMS)
beta = TRUE_ROI * S.sum(0) / Ht.sum(0)
signal = np.array(real["baseline"]) + Ht @ beta
draws = []
for seed in range(20):
    rng = np.random.default_rng(1000 + seed)
    out = run(signal + rng.normal(0, real["resid_sd"], n), boots=200, seed=seed)
    draws.append({k: out[k] for k in ("roi", "roi_lo", "roi_hi", "roi_lo_full", "roi_hi_full", "holdout_mape", "params")})
    print("draw %2d  MAPE %.1f%%  ROI %s" % (seed, out["holdout_mape"], np.round(out["roi"], 2)))
R = np.array([d["roi"] for d in draws])
LO = np.array([d["roi_lo"] for d in draws])
HI = np.array([d["roi_hi"] for d in draws])
cover = ((LO <= TRUE_ROI) & (TRUE_ROI <= HI)).mean(0)
LOF = np.array([d["roi_lo_full"] for d in draws])
HIF = np.array([d["roi_hi_full"] for d in draws])
cover_full = ((LOF <= TRUE_ROI) & (TRUE_ROI <= HIF)).mean(0)
summary = {"true_roi": TRUE_ROI.tolist(), "mean_roi": R.mean(0).tolist(), "sd_roi": R.std(0).tolist(),
           "mean_abs_err": np.abs(R - TRUE_ROI).mean(0).tolist(), "coverage_90": cover.tolist(), "coverage_90_full": cover_full.tolist(),
           "null_lo_above_zero_full": int((LOF[:, 2] > 0).sum()), "width_fixed": (HI - LO).mean(0).tolist(), "width_full": (HIF - LOF).mean(0).tolist(),
           "null_channel_lo_above_zero": int((LO[:, 2] > 0).sum()), "decay_hits": [int(sum(d["params"][j][0] == TRUE_PARAMS[j][0] for d in draws)) for j in range(M)],
           "mean_holdout_mape": float(np.mean([d["holdout_mape"] for d in draws]))}
print("known answer:", json.dumps({k: np.round(v, 3).tolist() if isinstance(v, list) else v for k, v in summary.items()}))
json.dump({"real": {k: v for k, v in real.items() if k not in ("fitted", "baseline")}, "known_answer": summary, "draws": draws},
          open(os.path.join(HERE, "results.json"), "w"), indent=1)

fig, ax = plt.subplots(figsize=(10, 3.6))
ax.plot(df["DATE"], y_real / 1e6, color="#222222", lw=1.2, label="revenue")
ax.plot(df["DATE"], np.array(real["fitted"]) / 1e6, color="#d9534f", lw=1.2, label="model (refit on all weeks)")
ax.axvspan(df["DATE"].iloc[TRAIN], df["DATE"].iloc[-1], color="#cccccc", alpha=0.35, label="holdout weeks")
ax.set_ylabel("revenue (millions)")
ax.legend(frameon=False, ncol=3, loc="upper left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig_fit.png"), dpi=160)

fig, ax = plt.subplots(figsize=(7.5, 3.6))
for j in range(M):
    ax.scatter(np.full(20, j) + np.linspace(-0.18, 0.18, 20), R[:, j], s=14, color="#5b8bd0", alpha=0.8)
    ax.hlines(TRUE_ROI[j], j - 0.3, j + 0.3, color="#d9534f", lw=2)
ax.set_xticks(range(M), NAMES)
ax.set_ylabel("ROI (revenue per unit spend)")
ax.set_title("Red: ROI built into the data. Blue: what the model recovered, 20 noise draws", fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig_recovery.png"), dpi=160)
