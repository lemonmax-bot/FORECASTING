"""
forecast_eval.py - metrik & validasi untuk Forecastly (ANN).

Taruh di folder yang sama dengan app.py (sejajar dengan sarima_forecaster.py).
Semua metrik dihitung pada SKALA ASLI demand, bukan skala ternormalisasi.
"""
import numpy as np


# ---------------------------------------------------------------
# METRIK (aman untuk data FMCG yang banyak bulan bernilai 0)
# ---------------------------------------------------------------
def mae(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean(np.abs(y_true - y_pred)))


def wape(y_true, y_pred):
    """Weighted APE (%) = sum|error| / sum|actual|. Tidak meledak saat actual = 0."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    denom = np.sum(np.abs(y_true))
    if denom < 1e-8:
        return float("nan")
    return float(np.sum(np.abs(y_true - y_pred)) / denom * 100)


def smape(y_true, y_pred):
    """Symmetric MAPE (%). Titik dengan actual & prediksi sama-sama 0 diabaikan."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    denom = np.abs(y_true) + np.abs(y_pred)
    mask = denom > 1e-8
    if not mask.any():
        return float("nan")
    return float(np.mean(2 * np.abs(y_true - y_pred)[mask] / denom[mask]) * 100)


# ---------------------------------------------------------------
# WALK-FORWARD VALIDATION
# ---------------------------------------------------------------
def _fit(series_train, nn_factory, epochs):
    """Latih ANN hanya dari series_train. Normalisasi min-max dari data train saja."""
    lo = float(series_train.min())
    rng = float(series_train.max() - lo)
    if rng < 1e-8:
        rng = 1.0
    norm = (series_train - lo) / rng
    X = norm[:-1].reshape(-1, 1)
    y = norm[1:].reshape(-1, 1)

    nn = nn_factory()
    for _ in range(epochs):
        out = nn.forward(X)
        nn.backward(X, y, out)
    return nn, lo, rng


def walk_forward_ann(series, nn_factory, epochs=5000, n_folds=4, min_train=4, seed=42):
    """
    One-step-ahead walk-forward validation.

    Untuk tiap titik uji t: latih dari series[:t], prediksi series[t],
    lalu geser satu langkah. Tidak ada kebocoran data (min/max dari train saja).
    Pembanding: naive forecast (nilai terakhir) -> apakah ANN lebih baik dari itu?

    Return None jika data terlalu pendek, selain itu dict berisi metrik & array.
    """
    series = np.asarray(series, dtype=float)
    n = len(series)
    first = max(min_train, n - n_folds)
    if first >= n:
        return None

    actual, pred, naive = [], [], []
    for t in range(first, n):
        np.random.seed(seed + t)  # reproducible, tiap fold beda inisialisasi
        nn, lo, rng = _fit(series[:t], nn_factory, epochs)
        x = np.array([[(series[t - 1] - lo) / rng]])
        p = float(nn.forward(x)[0, 0] * rng + lo)
        actual.append(series[t])
        pred.append(p)
        naive.append(series[t - 1])

    actual, pred, naive = map(np.array, (actual, pred, naive))
    return {
        "n_folds": len(actual),
        "actual": actual,
        "pred": pred,
        "naive": naive,
        "ann": {"MAE": mae(actual, pred), "WAPE": wape(actual, pred), "sMAPE": smape(actual, pred)},
        "naive_metrics": {"MAE": mae(actual, naive), "WAPE": wape(actual, naive), "sMAPE": smape(actual, naive)},
    }


# =====================================================================
# VALIDASI MULTI-MODEL (walk-forward) - dipakai model_comparison.py
# Semua model dinilai dengan protokol & metrik yang SAMA, pada skala asli demand,
# hanya pada data yang tidak dipakai melatih model tersebut.
# =====================================================================
import pandas as pd

from forecast_models import (
    MODEL_FUNCS, BASELINES, ENSEMBLE_MEAN, ENSEMBLE_MEDIAN,
)


def rmse(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def bias_pct(y_true, y_pred):
    """Bias (%) = sum(forecast - actual) / sum(|actual|). Positif = over-forecast (stok berlebih)."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    denom = np.sum(np.abs(y_true))
    if denom < 1e-8:
        return float("nan")
    return float(np.sum(y_pred - y_true) / denom * 100)


def profile_series(y, m=12):
    """Profil data: proporsi nol, ADI, CV^2 (klasifikasi Syntetos-Boylan), tren, dan kekuatan musiman."""
    y = np.asarray(y, float)
    n = len(y)
    nz = y[y > 0]
    adi = n / len(nz) if len(nz) else float("inf")
    cv2 = float((nz.std() / nz.mean()) ** 2) if len(nz) > 1 and nz.mean() > 0 else 0.0
    if adi < 1.32 and cv2 < 0.49:
        kelas, saran = "Smooth", "Model statistik standar (ETS, Theta, SARIMA, Prophet) cocok."
    elif adi >= 1.32 and cv2 < 0.49:
        kelas, saran = "Intermittent", "Utamakan Croston-SBA / TSB; hindari MAPE biasa."
    elif adi < 1.32:
        kelas, saran = "Erratic", "Fluktuasi besar: pakai ensemble (median) dan beri safety stock lebih tinggi."
    else:
        kelas, saran = "Lumpy", "Sangat sulit diramal: pakai TSB/ensemble dan evaluasi dengan bias, bukan hanya akurasi."

    t = np.arange(n)
    slope = float(np.polyfit(t, y, 1)[0]) if n >= 3 else 0.0
    trend_pct = slope / y.mean() * 100 if y.mean() > 0 else 0.0

    seasonal_strength = None
    if m > 1 and n >= 2 * m:
        resid = y - np.polyval(np.polyfit(t, y, 1), t)
        a, b = resid[m:], resid[:-m]
        if a.std() > 0 and b.std() > 0:
            seasonal_strength = float(np.corrcoef(a, b)[0, 1])

    return {
        "n": n, "zero_pct": float((y == 0).mean() * 100), "adi": float(adi), "cv2": cv2,
        "kelas": kelas, "saran": saran, "trend_pct_per_periode": float(trend_pct),
        "seasonal_strength": seasonal_strength,
    }


def _safe_forecast(fn, train, h, ctx):
    f = np.asarray(fn(train, h, ctx), float).ravel()[:h]
    if len(f) != h or not np.all(np.isfinite(f)):
        raise ValueError("hasil forecast tidak valid")
    return np.maximum(f, 0.0)


def _pooled_metrics(actual, pred, scales):
    a, p = actual.ravel(), pred.ravel()
    abs_err = np.abs(actual - pred)
    with np.errstate(divide="ignore", invalid="ignore"):
        mase_v = float(np.nanmean(abs_err / scales[:, None])) if np.any(scales > 0) else float("nan")
    return {
        "WAPE (%)": wape(a, p), "sMAPE (%)": smape(a, p), "MAE": mae(a, p),
        "RMSE": rmse(a, p), "Bias (%)": bias_pct(a, p), "MASE": mase_v,
    }


def compare_models(series, model_names, ctx, h_forecast, h_bt=3, max_origins=6, min_train=6):
    """
    Walk-forward (rolling origin) untuk semua model + ensemble, lalu fit penuh & forecast ke depan.

    - Tiap origin t: latih dari series[:t], ramal h_bt langkah, bandingkan dengan series[t:t+h_bt].
    - Normalisasi/penyetelan hanya memakai data train (tidak ada kebocoran).
    - Naive & Seasonal Naive SELALU ikut sebagai pembanding.
    - Ensemble (rata-rata/median) = gabungan tanpa seleksi (bebas bias seleksi model).
    - Model terpilih = WAPE backtest terendah; bila ensemble rata-rata selisihnya <= 3%
      dari yang terbaik, ensemble dipilih (lebih stabil).

    Return dict (lihat kunci di bagian akhir fungsi).
    """
    y = np.asarray(series, float)
    n = len(y)
    names = [x for x in dict.fromkeys(["Naive", "Seasonal Naive"] + list(model_names)) if x in MODEL_FUNCS]

    min_train = max(4, min(int(min_train), n - 1))
    h_bt = int(max(1, min(h_bt, n - min_train)))
    last = n - h_bt
    first = max(min_train, last - int(max_origins) + 1)
    origins = list(range(first, last + 1))

    fc = {nm: np.full((len(origins), h_bt), np.nan) for nm in names}
    errors = {}
    for i, t in enumerate(origins):
        train = y[:t]
        for nm in names:
            if nm in errors:
                continue
            try:
                fc[nm][i] = _safe_forecast(MODEL_FUNCS[nm], train, h_bt, ctx)
            except Exception as e:
                errors[nm] = f"{type(e).__name__}: {str(e)[:80]}"
    valid = [nm for nm in names if nm not in errors]

    actual = np.array([y[t:t + h_bt] for t in origins])
    scales = np.array([np.mean(np.abs(np.diff(y[:t]))) if t > 1 else np.nan for t in origins])

    comps = [nm for nm in valid if nm not in BASELINES]
    if len(comps) >= 2:
        fc[ENSEMBLE_MEAN] = np.mean([fc[c] for c in comps], axis=0)
    if len(comps) >= 3:
        fc[ENSEMBLE_MEDIAN] = np.median([fc[c] for c in comps], axis=0)

    rows = []
    for nm, arr in fc.items():
        if nm in errors:
            continue
        tipe = "Baseline" if nm in BASELINES else ("Ensemble" if nm.startswith("Ensemble") else "Model")
        rows.append({"Model": nm, "Tipe": tipe, **_pooled_metrics(actual, arr, scales)})
    lb = pd.DataFrame(rows)
    if lb.empty:
        raise ValueError("Tidak ada model yang berhasil dijalankan")

    # Metrik peringkat: pada data intermiten (>30% nol) MAE/WAPE justru menguntungkan forecast ~0
    # (median = 0) yang tidak berguna untuk stok, jadi peringkat memakai RMSE (mengikuti rata-rata).
    rank_col = "RMSE" if (y == 0).mean() > 0.30 else "WAPE (%)"
    naive_rank = float(lb.loc[lb["Model"] == "Naive", rank_col].iloc[0]) if "Naive" in set(lb["Model"]) else float("nan")
    lb["Skill vs Naive (%)"] = (1 - lb[rank_col] / naive_rank) * 100 if naive_rank and np.isfinite(naive_rank) else float("nan")
    lb = lb.sort_values([rank_col, "MAE"], na_position="last").reset_index(drop=True)

    # ── Fit penuh pada seluruh data & forecast ke depan ──
    all_fc, full_err = {}, {}
    for nm in valid:
        try:
            all_fc[nm] = _safe_forecast(MODEL_FUNCS[nm], y, h_forecast, ctx)
        except Exception as e:
            full_err[nm] = f"{type(e).__name__}: {str(e)[:80]}"
    comps_full = [c for c in comps if c in all_fc]
    if len(comps_full) >= 2 and ENSEMBLE_MEAN in set(lb["Model"]):
        all_fc[ENSEMBLE_MEAN] = np.mean([all_fc[c] for c in comps_full], axis=0)
    if len(comps_full) >= 3 and ENSEMBLE_MEDIAN in set(lb["Model"]):
        all_fc[ENSEMBLE_MEDIAN] = np.median([all_fc[c] for c in comps_full], axis=0)
    lb = lb[lb["Model"].isin(all_fc)].reset_index(drop=True)
    errors.update({k: f"{v} (fit penuh)" for k, v in full_err.items()})

    # ── Pilih model ──
    best = lb.iloc[0]
    best_name, best_score = best["Model"], float(best[rank_col])
    if (best["Tipe"] != "Ensemble" and ENSEMBLE_MEAN in set(lb["Model"])):
        ens_score = float(lb.loc[lb["Model"] == ENSEMBLE_MEAN, rank_col].iloc[0])
        if np.isfinite(best_score) and np.isfinite(ens_score) and ens_score <= best_score * 1.03:
            best_name, best_score = ENSEMBLE_MEAN, ens_score
    best_row = lb[lb["Model"] == best_name].iloc[0]
    best_wape = float(best_row["WAPE (%)"])
    beats_baseline = best_row["Tipe"] != "Baseline"

    warns = []
    if n < 12:
        warns.append(f"Data hanya {n} titik: hasil backtest hanya indikatif (disarankan ≥ 24 titik untuk model musiman).")
    elif n < 24:
        warns.append(f"Data {n} titik (< 2 siklus tahunan): komponen musiman tahunan tidak dapat diestimasi andal.")
    if len(origins) < 4:
        warns.append(f"Hanya {len(origins)} titik uji (origin): skor tidak stabil, jangan dibaca terlalu presisi.")
    if not beats_baseline:
        warns.append("Tidak ada model yang mengalahkan baseline sederhana (Naive/Seasonal Naive/Moving Average). "
                     "Gunakan baseline tersebut dan kumpulkan lebih banyak data sebelum memakai model kompleks.")
    if np.isfinite(best_row["Bias (%)"]) and abs(best_row["Bias (%)"]) > 10:
        arah = "over-forecast (risiko stok berlebih)" if best_row["Bias (%)"] > 0 else "under-forecast (risiko stockout)"
        warns.append(f"Model terpilih bias {best_row['Bias (%)']:+.1f}% → cenderung {arah}.")
    if rank_col == "RMSE":
        warns.append(f"{(y == 0).mean() * 100:.0f}% periode bernilai 0 (demand intermiten): MAPE biasa tidak valid dan "
                     "WAPE/MAE menguntungkan forecast ≈ 0, jadi peringkat memakai RMSE. Perhatikan juga kolom Bias.")

    return {
        "leaderboard": lb, "errors": errors, "warnings": warns,
        "h_bt": h_bt, "n_origins": len(origins), "origins": origins,
        "best_model": best_name, "best_wape": best_wape, "rank_metric": rank_col,
        "beats_baseline": bool(beats_baseline),
        "all_forecasts": all_fc, "components": comps_full,
    }


# =====================================================================
# VALIDASI INPUT
# =====================================================================
def validate_demand(demand, window_size, min_points=6):
    """
    Periksa data demand sebelum dipakai model. Return (errors, warnings).
    errors  -> data tidak boleh diproses; warnings -> boleh lanjut tapi hasil perlu hati-hati.
    """
    errors, warns = [], []
    d = np.asarray(demand, float)
    n = len(d)
    if n == 0:
        return ["Data kosong."], warns

    n_nan = int(np.isnan(d).sum())
    if n_nan:
        errors.append(f"{n_nan} nilai kosong/bukan angka. Perbaiki data (isi 0 bila memang tidak ada permintaan).")
    if np.isinf(d).any():
        errors.append("Ada nilai tak hingga (inf).")
    d_ok = d[np.isfinite(d)]
    if (d_ok < 0).any():
        errors.append(f"{int((d_ok < 0).sum())} nilai negatif. Demand tidak boleh negatif "
                      "(retur sebaiknya dikurangkan lebih dulu).")
    if n < min_points:
        errors.append(f"Data hanya {n} titik; minimal {min_points}.")
    if len(d_ok) and d_ok.max() == d_ok.min():
        errors.append("Semua nilai sama (konstan); model tidak bisa dilatih.")
    if n - int(window_size) + 1 < 5:
        errors.append(f"Window Size {int(window_size)} terlalu besar untuk {n} data; "
                      f"maksimal {max(2, n - 4)}.")
    if not errors:
        if n < 12:
            warns.append(f"Data {n} titik: hasil validasi hanya indikatif.")
        if (d == 0).mean() > 0.3:
            warns.append(f"{(d == 0).mean() * 100:.0f}% nilai bernilai 0 (demand intermiten).")
    return errors, warns
