# ============================================================
# forecast_comparison.py
# Modul Perbandingan 3-Arah untuk ForecastIQ: ANN vs SARIMA vs Prophet
# Drop-in module — menggantikan pemanggilan terpisah
# run_sarima_comparison() + run_prophet_comparison()
# Cara pakai: import file ini, panggil run_forecast_comparison()
# Requirement tambahan: pip install prophet
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import warnings
warnings.filterwarnings("ignore")

from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
from itertools import product

try:
    from prophet import Prophet
except ImportError:
    from fbprophet import Prophet

# Palet warna konsisten per model — dipakai di chart & scorecard
COLOR = {
    "ANN": "#00c8a8",
    "SARIMA": "#e63950",
    "Prophet": "#f0a202",
    "hist": "#e2e2ee",
}

# ────────────────────────────────────────────────
# 1. HELPERS UMUM
# ────────────────────────────────────────────────
def _mape(actual, predicted) -> float:
    a = np.array(actual, dtype=float)
    p = np.array(predicted, dtype=float)
    mask = a != 0
    if mask.sum() == 0:
        return 0.0
    return float(np.mean(np.abs((a[mask] - p[mask]) / a[mask])) * 100)


def _adf_test(data: list) -> tuple:
    if len(data) < 5:
        return True, 0.0
    try:
        res = adfuller(data, autolag='AIC')
        p_val = res[1]
        return p_val < 0.05, round(p_val, 4)
    except Exception:
        return True, 0.0


def _detect_seasonal_period(n_points: int, default_m: int = 12) -> int:
    if n_points >= 2 * default_m:
        return default_m
    if n_points >= 14:
        return 7
    return 1


# ────────────────────────────────────────────────
# 2. SARIMA — fit & forecast
# ────────────────────────────────────────────────
def _best_sarima_order(data, m=12, max_p=2, max_d=1, max_q=2, max_P=1, max_D=1, max_Q=1):
    best_aic = np.inf
    best_order = (1, 1, 1)
    best_seasonal = (0, 0, 0, m)
    use_seasonal = len(data) >= 2 * m

    p_range = range(max_p + 1)
    d_range = range(max_d + 1)
    q_range = range(max_q + 1)
    P_range = range(max_P + 1) if use_seasonal else [0]
    D_range = range(max_D + 1) if use_seasonal else [0]
    Q_range = range(max_Q + 1) if use_seasonal else [0]

    for p, d, q in product(p_range, d_range, q_range):
        if p == 0 and q == 0:
            continue
        for P, D, Q in product(P_range, D_range, Q_range):
            if use_seasonal and P == 0 and Q == 0 and D == 0:
                continue
            try:
                res = SARIMAX(
                    data, order=(p, d, q),
                    seasonal_order=(P, D, Q, m) if use_seasonal else (0, 0, 0, 0),
                    enforce_stationarity=False, enforce_invertibility=False,
                ).fit(disp=False)
                if res.aic < best_aic:
                    best_aic = res.aic
                    best_order = (p, d, q)
                    best_seasonal = (P, D, Q, m) if use_seasonal else (0, 0, 0, 0)
            except Exception:
                continue
    return best_order, best_seasonal, best_aic


def _run_sarima(data: list, n_forecast: int, seasonal_period=None, cache_prefix=""):
    m = seasonal_period or _detect_seasonal_period(len(data))

    cache_key = f"{cache_prefix}sarima_order_{hash(str(data))}_{m}"
    if cache_key not in st.session_state:
        with st.spinner("🔍 Mencari order SARIMA terbaik via AIC..."):
            st.session_state[cache_key] = _best_sarima_order(data, m=m)
    order, seasonal_order, aic = st.session_state[cache_key]
    p, d, q = order
    P, D, Q, m = seasonal_order

    result = SARIMAX(
        data, order=order, seasonal_order=seasonal_order,
        enforce_stationarity=False, enforce_invertibility=False,
    ).fit(disp=False)

    fitted = list(result.fittedvalues)
    trim = max(d, D * m)
    actual_trim = data[trim:] if trim > 0 else data
    fitted_trim = fitted[trim:] if trim > 0 else fitted
    min_len = min(len(actual_trim), len(fitted_trim))
    mape = _mape(actual_trim[:min_len], fitted_trim[:min_len])

    fc_obj = result.get_forecast(steps=n_forecast)
    fc = list(fc_obj.predicted_mean)
    conf = np.asarray(fc_obj.conf_int())
    lower, upper = list(conf[:, 0]), list(conf[:, 1])

    label = f"({p},{d},{q})({P},{D},{Q},{m})" if m > 1 else f"({p},{d},{q})"
    return {
        "name": "SARIMA", "label": label, "forecast": fc, "mape": mape,
        "lower": lower, "upper": upper, "aic": aic, "order": order,
        "seasonal_order": seasonal_order, "result": result,
    }


# ────────────────────────────────────────────────
# 3. PROPHET — fit & forecast
# ────────────────────────────────────────────────
def _build_history_df(demand_data: list, start_date=None, freq: str = "MS") -> pd.DataFrame:
    n = len(demand_data)
    if start_date is None:
        end = pd.Timestamp.today().normalize().replace(day=1)
        dates = pd.date_range(end=end, periods=n, freq=freq)
    else:
        dates = pd.date_range(start=start_date, periods=n, freq=freq)
    return pd.DataFrame({"ds": dates, "y": [float(x) for x in demand_data]})


def _run_prophet(demand_data: list, n_forecast: int, start_date=None, freq="MS",
                  changepoint_prior_scale=0.05, yearly_seasonality="auto",
                  weekly_seasonality=False, cache_prefix=""):
    df_hist = _build_history_df(demand_data, start_date=start_date, freq=freq)

    cache_key = f"{cache_prefix}prophet_model_{hash(str(demand_data))}_{freq}_{changepoint_prior_scale}"
    if cache_key not in st.session_state:
        with st.spinner("🔮 Melatih model Prophet..."):
            model = Prophet(
                yearly_seasonality=yearly_seasonality,
                weekly_seasonality=weekly_seasonality,
                daily_seasonality=False,
                changepoint_prior_scale=changepoint_prior_scale,
            )
            model.fit(df_hist)
            st.session_state[cache_key] = model
    model = st.session_state[cache_key]

    future = model.make_future_dataframe(periods=n_forecast, freq=freq)
    forecast = model.predict(future)

    fitted = forecast["yhat"].values[: len(df_hist)]
    mape = _mape(df_hist["y"].values, fitted)

    future_part = forecast.tail(n_forecast)
    fc = list(future_part["yhat"].values)
    lower = list(future_part["yhat_lower"].values)
    upper = list(future_part["yhat_upper"].values)
    dates = list(future_part["ds"].dt.strftime("%b %Y"))

    return {
        "name": "Prophet", "label": "", "forecast": fc, "mape": mape,
        "lower": lower, "upper": upper, "dates": dates,
        "model": model, "full_forecast": forecast, "df_hist": df_hist,
    }


# ────────────────────────────────────────────────
# 4. MAIN — panggil dari halaman "Hasil Forecasting"
# ────────────────────────────────────────────────
def run_forecast_comparison(
    demand_data: list,
    ann_forecast: list,
    ann_mape: float,
    n_forecast: int = 8,
    seasonal_period: int = None,
    start_date=None,
    freq: str = "MS",
    changepoint_prior_scale: float = 0.05,
):
    """
    Tampilkan perbandingan 3-arah ANN vs SARIMA vs Prophet dalam satu
    scorecard, dengan satu pemenang keseluruhan.

    Cara integrasi
    --------------
    Pada file halaman "Hasil Forecasting" Anda, setelah blok hasil ANN,
    ganti dua panggilan terpisah (run_sarima_comparison + run_prophet_comparison)
    dengan satu panggilan ini:

        from forecast_comparison import run_forecast_comparison
        run_forecast_comparison(
            demand_data = st.session_state["demand_list"],
            ann_forecast = st.session_state["ann_predictions"],
            ann_mape = st.session_state["ann_mape"],
            n_forecast = st.session_state["n_forecast"],
        )

    Kalau data historis Anda punya tanggal asli, isi start_date agar
    komponen musiman Prophet/SARIMA selaras dengan kalender riil.
    """
    st.markdown("---")
    st.markdown("## 🏁 Pembanding Otomatis 3-Arah: ANN vs SARIMA vs Prophet")
    st.caption(
        "Ketiga model dijalankan otomatis dengan data yang sama, "
        "lalu diadu berdasarkan MAPE in-sample."
    )

    # ── Validasi ──
    if len(demand_data) < 6:
        st.warning(
            "⚠️ Data terlalu sedikit (minimal 6 titik data). "
            "Tambahkan lebih banyak data historis."
        )
        return

    data = [float(x) for x in demand_data]

    # ── Fit SARIMA & Prophet ──
    try:
        sarima = _run_sarima(data, n_forecast, seasonal_period=seasonal_period)
    except Exception as e:
        st.error(f"❌ SARIMA gagal: {e}")
        sarima = None

    try:
        prophet = _run_prophet(
            data, n_forecast, start_date=start_date, freq=freq,
            changepoint_prior_scale=changepoint_prior_scale,
        )
    except Exception as e:
        st.error(f"❌ Prophet gagal: {e}")
        prophet = None

    # ── Susun kandidat model untuk dibandingkan ──
    models = [{"name": "ANN", "forecast": ann_forecast[:n_forecast], "mape": ann_mape, "label": ""}]
    if sarima:
        models.append(sarima)
    if prophet:
        models.append(prophet)

    if len(models) < 2:
        st.info("Tidak cukup model yang berhasil dilatih untuk dibandingkan.")
        return

    stationary, p_val = _adf_test(data)

    # ════════════════════════════════════════
    # TAMPILAN
    # ════════════════════════════════════════

    # ── Info ringkas ──
    cols = st.columns(4)
    cols[0].metric("Data Stasioner", "Ya ✅" if stationary else "Tidak")
    cols[1].metric("ADF p-value", str(p_val))
    if sarima:
        cols[2].metric("Order SARIMA", sarima["label"])
    if prophet:
        cols[3].metric("Titik Data", f"{len(data)}")

    st.markdown("---")

    # ── Tabel gabungan ──
    st.markdown("#### 📋 Prediksi Semua Model")
    periods = prophet["dates"] if prophet else [f"+{i+1}" for i in range(n_forecast)]
    df_table = pd.DataFrame({"Periode": periods})
    for m_ in models:
        df_table[m_["name"]] = [round(v) for v in m_["forecast"]]
    st.dataframe(df_table, hide_index=True, use_container_width=True)

    csv = df_table.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download CSV Semua Model",
        data=csv, file_name="forecast_comparison.csv", mime="text/csv",
    )

    st.markdown("---")

    # ── Chart gabungan ──
    st.markdown("#### 📈 Grafik Perbandingan")
    n_hist = len(data)
    x_hist = list(range(n_hist))
    x_fore = list(range(n_hist, n_hist + n_forecast))

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor("#111118")
    ax.set_facecolor("#111118")

    ax.plot(x_hist, data, color=COLOR["hist"], linewidth=2, marker="o",
            markersize=4, label="Data Historis", zorder=3)

    markers = {"ANN": "s", "SARIMA": "^", "Prophet": "D"}
    for m_ in models:
        c = COLOR[m_["name"]]
        lbl = f'{m_["name"]}{m_["label"]} — MAPE {m_["mape"]:.2f}%'
        ax.plot(x_fore, m_["forecast"], color=c, linewidth=2, linestyle="--",
                marker=markers.get(m_["name"], "o"), markersize=4, label=lbl, zorder=3)
        if "lower" in m_ and "upper" in m_:
            ax.fill_between(x_fore, m_["lower"], m_["upper"], color=c, alpha=0.08)

    ax.axvline(x=n_hist - 0.5, color="#444466", linestyle=":", linewidth=1.5)
    ylim = ax.get_ylim()
    ax.text(n_hist - 0.3, ylim[1] * 0.98, "Batas Historis", color="#6a6a88", fontsize=7, va="top")

    ax.set_xlabel("Periode", color="#9898b8", fontsize=9)
    ax.set_ylabel("Demand", color="#9898b8", fontsize=9)
    ax.tick_params(colors="#9898b8", labelsize=8)
    for sp in ax.spines.values():
        sp.set_edgecolor("#2a2a3e")
    ax.grid(color="#1e1e2e", linestyle="--", linewidth=0.7, alpha=0.8)
    ax.legend(facecolor="#17171f", edgecolor="#2a2a3e", labelcolor="#e2e2ee", fontsize=8)
    ax.set_title("ForecastIQ — ANN vs SARIMA vs Prophet", color="#e2e2ee", fontsize=10, pad=10)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("---")

    # ── Scorecard 3-arah ──
    st.markdown("#### 🏆 Scorecard Model")
    ranked = sorted(models, key=lambda m_: m_["mape"])
    winner = ranked[0]
    runner_up_diff = ranked[1]["mape"] - ranked[0]["mape"] if len(ranked) > 1 else 0.0
    w_clr = COLOR[winner["name"]]

    score_cols = st.columns(len(models))
    for col, m_ in zip(score_cols, models):
        is_winner = m_["name"] == winner["name"]
        c = COLOR[m_["name"]]
        border = f"2px solid {c}" if is_winner else "1px solid #2a2a3e"
        crown = f"<div style='font-size:.72rem;color:{c};margin-top:.5rem'>👑 Juara Keseluruhan</div>" if is_winner else ""
        label_suffix = m_["label"] if m_["name"] == "SARIMA" else ""
        with col:
            st.markdown(f"""
            <div style="border:{border};padding:1.25rem;text-align:center;background:#17171f;border-radius:4px;">
                <div style="font-family:monospace;font-size:.62rem;color:#6a6a88;letter-spacing:.12em;text-transform:uppercase;margin-bottom:.4rem">{m_['name']}{label_suffix}</div>
                <div style="font-family:monospace;font-size:2rem;font-weight:700;color:{c}">{m_['mape']:.2f}%</div>
                <div style="font-size:.72rem;color:#9898b8;margin-top:.25rem">MAPE</div>
                {crown}
            </div>""", unsafe_allow_html=True)

    # Kesimpulan
    kesimpulan_map = {
        "ANN": "ANN menangkap pola non-linear lebih baik — data demand memiliki fluktuasi kompleks yang lebih cocok untuk neural network.",
        "SARIMA": "SARIMA bekerja lebih baik — data memiliki pola musiman/trend yang jelas sehingga model statistik dengan komponen musiman lebih cocok.",
        "Prophet": "Prophet bekerja lebih baik — data memiliki trend dan/atau musiman yang bisa dijelaskan lewat perubahan arah (changepoint) yang terdeteksi otomatis.",
    }

    st.markdown(f"""
    <div style="margin-top:1rem;padding:.85rem 1rem;background:#17171f;
                border-left:3px solid {w_clr};font-size:.85rem;color:#9898b8;border-radius:0 4px 4px 0">
        <strong style="color:#e2e2ee">Kesimpulan:</strong>
        Model <strong style="color:{w_clr}">{winner['name']}</strong> paling akurat
        dengan MAPE <strong style="color:{w_clr}">{winner['mape']:.2f}%</strong>,
        unggul <strong style="color:{w_clr}">{runner_up_diff:.2f}%</strong> dari model terbaik kedua.
        {kesimpulan_map.get(winner['name'], '')}
    </div>""", unsafe_allow_html=True)

    # ── Ranking lengkap ──
    st.markdown("")
    rank_lines = "  ".join(
        [f"**#{i+1} {m_['name']}** ({m_['mape']:.2f}%)" for i, m_ in enumerate(ranked)]
    )
    st.caption(f"Ranking lengkap: {rank_lines}")

    # ── Detail statistik (collapsible) ──
    st.markdown("---")
    with st.expander("🔬 Detail Statistik Tiap Model"):
        tabs = st.tabs([m_["name"] for m_ in models])
        for tab, m_ in zip(tabs, models):
            with tab:
                d1, d2, d3 = st.columns(3)
                d1.metric("Rata-rata Forecast", f"{np.mean(m_['forecast']):,.0f}")
                d2.metric("Maks Forecast", f"{max(m_['forecast']):,.0f}")
                d3.metric("Min Forecast", f"{min(m_['forecast']):,.0f}")

                if m_["name"] == "SARIMA" and sarima:
                    st.markdown("**Model Summary (ringkas):**")
                    summary_lines = str(sarima["result"].summary()).split("\n")
                    st.code("\n".join(summary_lines[:28]), language="text")
                elif m_["name"] == "Prophet" and prophet:
                    st.markdown("**Komponen Trend & Musiman:**")
                    try:
                        fig2 = prophet["model"].plot_components(prophet["full_forecast"])
                        for ax_ in fig2.get_axes():
                            ax_.set_facecolor("#111118")
                            ax_.tick_params(colors="#9898b8")
                            for sp in ax_.spines.values():
                                sp.set_edgecolor("#2a2a3e")
                        fig2.patch.set_facecolor("#111118")
                        st.pyplot(fig2)
                        plt.close(fig2)
                    except Exception:
                        st.info("Komponen tidak bisa ditampilkan untuk data ini.")
                else:
                    st.info("Model ANN dikelola di luar modul ini (lihat halaman utama Hasil Forecasting).")
