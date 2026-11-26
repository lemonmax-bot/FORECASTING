"""
forecast_models.py - kumpulan model peramalan MURNI (tanpa Streamlit).

Setiap model punya signature yang sama:

    fn(train: np.ndarray, h: int, ctx: dict) -> np.ndarray   # panjang h

sehingga bisa dipanggil berulang di walk-forward backtest (forecast_eval.py)
dan di UI (model_comparison.py).

ctx (semua opsional, ada default):
    m                         periode musiman (12 bulanan, 4 kuartalan, 7 harian)
    window                    window moving average
    freq, start_date          untuk Prophet (tanggal dibangun dari start_date)
    prophet_mode              "additive" | "multiplicative"
    prophet_changepoint       fleksibilitas trend Prophet
    prophet_holidays          kode negara hari libur, mis. "ID", atau None
    ann_hidden1/2, ann_lr, ann_epochs, ann_seeds
    intermittent_alpha/beta   smoothing Croston/TSB
"""
import logging
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
for _name in ("cmdstanpy", "prophet", "stan", "fbprophet"):
    logging.getLogger(_name).setLevel(logging.ERROR)


# ────────────────────────────────────────────────
# BASELINE
# ────────────────────────────────────────────────
def naive(train, h, ctx):
    """Nilai terakhir diulang."""
    return np.repeat(float(train[-1]), h)


def seasonal_naive(train, h, ctx):
    """Nilai pada posisi musiman yang sama di siklus terakhir (fallback ke naive)."""
    m = int(ctx.get("m", 12))
    if m <= 1 or len(train) < m:
        return naive(train, h, ctx)
    last_cycle = np.asarray(train[-m:], float)
    return np.array([last_cycle[i % m] for i in range(h)])


def moving_average(train, h, ctx):
    w = max(1, min(int(ctx.get("window", 3)), len(train)))
    return np.repeat(float(np.mean(train[-w:])), h)


# ────────────────────────────────────────────────
# STATISTIK KLASIK
# ────────────────────────────────────────────────
def ets(train, h, ctx):
    """
    ETS / Holt-Winters otomatis: memilih antara SES, Holt (damped), dan
    Holt-Winters aditif (jika data >= 2 siklus musiman) berdasarkan AICc.
    Aditif dipakai agar aman terhadap nilai 0 (umum di data demand).
    """
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    y = np.asarray(train, float)
    n, m = len(y), int(ctx.get("m", 12))
    cands = [dict(trend=None, seasonal=None),
             dict(trend="add", damped_trend=True, seasonal=None)]
    if m > 1 and n >= 2 * m:
        cands += [dict(trend=None, seasonal="add", seasonal_periods=m),
                  dict(trend="add", damped_trend=True, seasonal="add", seasonal_periods=m)]

    best, best_score = None, np.inf
    for c in cands:
        try:
            res = ExponentialSmoothing(y, initialization_method="estimated", **c).fit()
            score = res.aicc if np.isfinite(res.aicc) else res.aic
            if np.isfinite(score) and score < best_score:
                best, best_score = res, score
            elif best is None:
                best = res
        except Exception:
            continue
    if best is None:
        raise ValueError("ETS gagal di semua konfigurasi")
    return np.asarray(best.forecast(h), float)


def theta(train, h, ctx):
    """Metode Theta (SES + drift setengah slope). Juara klasik M3, sangat kuat untuk data pendek."""
    from statsmodels.tsa.forecasting.theta import ThetaModel

    y = np.asarray(train, float)
    m = int(ctx.get("m", 12))
    deseason = m > 1 and len(y) >= 2 * m
    res = ThetaModel(y, period=m if deseason else None, deseasonalize=deseason,
                     use_test=False, method="additive").fit()
    return np.asarray(res.forecast(h), float)


def sarima(train, h, ctx):
    """
    SARIMA dengan himpunan kandidat kecil (cepat untuk backtest), dipilih via AIC.
    Komponen musiman hanya dicoba jika data >= 2 siklus.
    """
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    y = np.asarray(train, float)
    n, m = len(y), int(ctx.get("m", 12))
    cands = [((1, 0, 0), (0, 0, 0, 0)), ((0, 1, 1), (0, 0, 0, 0)),
             ((1, 1, 1), (0, 0, 0, 0)), ((2, 1, 0), (0, 0, 0, 0))]
    if m > 1 and n >= 2 * m:
        cands += [((1, 0, 0), (1, 0, 0, m)), ((0, 1, 1), (0, 1, 1, m)),
                  ((1, 1, 1), (0, 1, 1, m))]

    best, best_aic = None, np.inf
    for order, sorder in cands:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = SARIMAX(y, order=order, seasonal_order=sorder,
                              enforce_stationarity=False,
                              enforce_invertibility=False).fit(disp=False)
            if np.isfinite(res.aic) and res.aic < best_aic:
                best, best_aic = res, res.aic
        except Exception:
            continue
    if best is None:
        raise ValueError("SARIMA gagal di semua kandidat")
    return np.asarray(best.forecast(h), float)


def prophet_model(train, h, ctx):
    """Prophet. Tanggal dibangun dari ctx['start_date'] agar efek hari libur selaras."""
    from prophet import Prophet
    logging.getLogger("cmdstanpy").setLevel(logging.ERROR)

    y = np.asarray(train, float)
    freq = ctx.get("freq", "MS")
    start = ctx.get("start_date")
    if start:
        dates = pd.date_range(start=start, periods=len(y), freq=freq)
    else:
        dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=len(y), freq=freq)
    df = pd.DataFrame({"ds": dates, "y": y})

    mdl = Prophet(
        daily_seasonality=False,
        seasonality_mode=ctx.get("prophet_mode", "additive"),
        changepoint_prior_scale=float(ctx.get("prophet_changepoint", 0.05)),
    )
    if ctx.get("prophet_holidays"):
        try:
            mdl.add_country_holidays(country_name=ctx["prophet_holidays"])
        except Exception:
            pass
    mdl.fit(df)
    fut = mdl.make_future_dataframe(periods=h, freq=freq)
    return mdl.predict(fut)["yhat"].values[-h:]


# ────────────────────────────────────────────────
# DEMAND INTERMITEN (banyak bulan 0: SKU slow-moving, ukuran/warna, SKU baru)
# ────────────────────────────────────────────────
def croston_sba(train, h, ctx):
    """Croston dengan koreksi Syntetos-Boylan (SBA). Memisahkan ukuran & interval permintaan."""
    alpha = float(ctx.get("intermittent_alpha", 0.2))
    y = np.asarray(train, float)
    nz = np.flatnonzero(y > 0)
    if len(nz) == 0:
        return np.zeros(h)
    z, p, q = y[nz[0]], float(nz[0] + 1), 1
    for t in range(nz[0] + 1, len(y)):
        if y[t] > 0:
            z += alpha * (y[t] - z)
            p += alpha * (q - p)
            q = 1
        else:
            q += 1
    return np.repeat(z / p * (1 - alpha / 2), h)


def tsb(train, h, ctx):
    """
    TSB (Teunter-Syntetos-Babai): memperbarui probabilitas permintaan tiap periode,
    jadi forecast ikut turun bila SKU lama tidak terjual (cocok untuk SKU yang mati/obsolete).
    """
    alpha = float(ctx.get("intermittent_alpha", 0.2))
    beta = float(ctx.get("intermittent_beta", 0.2))
    y = np.asarray(train, float)
    occ = (y > 0).astype(float)
    if occ.sum() == 0:
        return np.zeros(h)
    p, z = occ.mean(), y[y > 0].mean()
    for t in range(len(y)):
        p += beta * (occ[t] - p)
        if y[t] > 0:
            z += alpha * (y[t] - z)
    return np.repeat(p * z, h)


# ────────────────────────────────────────────────
# ANN multi-lag (perbaikan dari ANN 1-input)
# ────────────────────────────────────────────────
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


class _MLP:
    """MLP 2 hidden layer (sigmoid), arsitektur sama dengan NeuralNetwork di app.py."""

    def __init__(self, n_in, h1, h2, lr, rng):
        u = lambda *s: rng.uniform(-1, 1, s)
        self.lr = lr
        self.w1, self.b1 = u(n_in, h1), u(1, h1)
        self.w2, self.b2 = u(h1, h2), u(1, h2)
        self.w3, self.b3 = u(h2, 1), u(1, 1)

    def forward(self, X):
        self.a1 = _sigmoid(X @ self.w1 + self.b1)
        self.a2 = _sigmoid(self.a1 @ self.w2 + self.b2)
        self.out = _sigmoid(self.a2 @ self.w3 + self.b3)
        return self.out

    def step(self, X, y):
        o = self.forward(X)
        d3 = (y - o) * o * (1 - o)
        d2 = (d3 @ self.w3.T) * self.a2 * (1 - self.a2)
        d1 = (d2 @ self.w2.T) * self.a1 * (1 - self.a1)
        k = self.lr
        self.w3 += self.a2.T @ d3 * k
        self.b3 += d3.sum(0, keepdims=True) * k
        self.w2 += self.a1.T @ d2 * k
        self.b2 += d2.sum(0, keepdims=True) * k
        self.w1 += X.T @ d1 * k
        self.b1 += d1.sum(0, keepdims=True) * k


def ann_multilag(train, h, ctx):
    """
    ANN dengan beberapa lag (+ lag musiman bila data >= 2 siklus), data TIDAK di-smoothing,
    dan skala dengan headroom 30% di atas maksimum sehingga forecast bisa melampaui
    puncak historis (ANN lama dibatasi oleh min-max). Rata-rata beberapa seed agar stabil.
    """
    y = np.asarray(train, float)
    n, m = len(y), int(ctx.get("m", 12))
    n_lag = min(6, max(2, n // 3))
    lags = set(range(1, n_lag + 1))
    if m > 1 and n >= 2 * m:
        lags.add(m)
    lags = sorted(lags)
    start = max(lags)
    if n - start < 4:
        raise ValueError("Data terlalu pendek untuk ANN multi-lag")

    scale = float(y.max()) * 1.3
    if scale <= 0:
        return np.zeros(h)
    yn = y / scale

    X = np.array([[yn[t - l] for l in lags] for t in range(start, n)])
    T = yn[start:].reshape(-1, 1)

    h1, h2 = int(ctx.get("ann_hidden1", 6)), int(ctx.get("ann_hidden2", 4))
    lr = float(ctx.get("ann_lr", 0.05))
    epochs = int(ctx.get("ann_epochs", 3000))
    seeds = int(ctx.get("ann_seeds", 3))

    forecasts = []
    for s in range(seeds):
        net = _MLP(len(lags), h1, h2, lr, np.random.default_rng(1234 + s))
        for _ in range(epochs):
            net.step(X, T)
        hist = list(yn)
        out = []
        for _ in range(h):
            x = np.array([[hist[-l] for l in lags]])
            nxt = float(net.forward(x)[0, 0])
            out.append(nxt)
            hist.append(nxt)
        forecasts.append(out)
    return np.mean(forecasts, axis=0) * scale


# ────────────────────────────────────────────────
# REGISTRY & PRESET BISNIS
# ────────────────────────────────────────────────
MODEL_FUNCS = {
    "Naive": naive,
    "Seasonal Naive": seasonal_naive,
    "Moving Average": moving_average,
    "ETS": ets,
    "Theta": theta,
    "SARIMA": sarima,
    "Prophet": prophet_model,
    "Croston-SBA": croston_sba,
    "TSB": tsb,
    "ANN": ann_multilag,
}

# Baseline selalu ikut dihitung sebagai pembanding & tidak dimasukkan ke ensemble.
BASELINES = ("Naive", "Seasonal Naive", "Moving Average")

ENSEMBLE_MEAN = "Ensemble (rata-rata)"
ENSEMBLE_MEDIAN = "Ensemble (median)"

# Preset = titik awal yang masuk akal, BUKAN kesimpulan. Pemenang akhir selalu ditentukan backtest.
PRESETS = {
    "FMCG": {
        "models": ["ETS", "Theta", "SARIMA", "Prophet", "TSB", "ANN"],
        "prophet_mode": "additive",
        "holidays": True,
        "catatan": (
            "Volume besar & musiman terkait Ramadan/Lebaran/Natal. Kombinasi awal: ETS + Theta + "
            "SARIMA + Prophet (hari libur ID aktif), TSB untuk SKU slow-moving. Ensemble "
            "rata-rata biasanya lebih stabil daripada model tunggal."
        ),
    },
    "Pakaian & Sepatu": {
        "models": ["ETS", "SARIMA", "Prophet", "Theta", "Croston-SBA", "TSB"],
        "prophet_mode": "multiplicative",
        "holidays": True,
        "catatan": (
            "Musiman kuat, siklus hidup produk pendek, banyak bulan nol pada level ukuran/warna. "
            "Seasonal Naive sering sulit dikalahkan; Prophet mode multiplicative cocok bila "
            "puncak makin tinggi seiring tren. Untuk level ukuran/warna pakai Croston-SBA/TSB; "
            "untuk koleksi baru tanpa riwayat model ini tidak cukup (perlu analogi produk lama)."
        ),
    },
    "Skincare & Kosmetik": {
        "models": ["ETS", "Theta", "Prophet", "TSB", "ANN"],
        "prophet_mode": "multiplicative",
        "holidays": True,
        "catatan": (
            "Permintaan banyak dipicu promo (tanggal kembar, gajian) dan tren viral, bukan musim "
            "alami. ETS/Theta menangkap level terbaru dengan cepat; Prophet menangkap event "
            "kalender; TSB untuk SKU baru/slow. Model ini belum memakai kalender promo sebagai "
            "variabel, jadi lonjakan promo akan muncul sebagai error (lihat Bias)."
        ),
    },
    "Umum / Lainnya": {
        "models": ["ETS", "Theta", "SARIMA", "Prophet", "TSB", "ANN"],
        "prophet_mode": "additive",
        "holidays": False,
        "catatan": "Semua model utama dijalankan; biarkan backtest yang memilih.",
    },
}
