# ============================================================
# sarima_forecaster.py
# Modul SARIMA untuk ForecastIQ — drop-in module (pengganti arima_forecaster.py)
# Cara pakai: import file ini, panggil run_sarima_comparison()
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


# ────────────────────────────────────────────────
# 1. AUTO ORDER SELECTION (grid search AIC)
#    Mencari (p,d,q) x (P,D,Q,m) terbaik
# ────────────────────────────────────────────────
def _best_sarima_order(
    data: list,
    m: int = 12,
    trend: str = None,
    max_p=2, max_d=1, max_q=2,
    max_P=1, max_D=1, max_Q=1,
) -> tuple:
    """
    Cari (p,d,q) dan (P,D,Q,m) terbaik berdasarkan AIC.
    Range dibatasi kecil karena kombinasi seasonal x non-seasonal
    tumbuh cepat — cukup untuk kebutuhan bulanan (m=12) / kuartalan (m=4).

    trend : None | 'c' | 't' | 'ct'
        Komponen trend deterministik tambahan di luar differencing (d,D):
        None = tanpa trend eksplisit, 'c' = konstanta, 't' = linear,
        'ct' = konstanta + linear.
    """
    best_aic    = np.inf
    best_order  = (1, 1, 1)
    best_sorder = (0, 0, 0, m)

    # Kalau data terlalu pendek untuk menangkap 1 siklus musiman penuh,
    # nonaktifkan komponen musiman (fallback ke SARIMA(p,d,q)(0,0,0,0) = ARIMA biasa)
    if len(data) < 2 * m:
        seasonal_candidates = [(0, 0, 0)]
        m_eff = 0
    else:
        seasonal_candidates = list(product(range(max_P + 1), range(max_D + 1), range(max_Q + 1)))
        m_eff = m

    for p, d, q in product(range(max_p + 1), range(max_d + 1), range(max_q + 1)):
        if p == 0 and q == 0:
            continue
        for P, D, Q in seasonal_candidates:
            if m_eff == 0 and (P or D or Q):
                continue
            try:
                res = SARIMAX(
                    data,
                    order=(p, d, q),
                    seasonal_order=(P, D, Q, m_eff),
                    trend=trend,
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                ).fit(disp=False)
                if res.aic < best_aic:
                    best_aic    = res.aic
                    best_order  = (p, d, q)
                    best_sorder = (P, D, Q, m_eff)
            except Exception:
                continue

    return best_order, best_sorder, best_aic


# ────────────────────────────────────────────────
# 2. HELPERS
# ────────────────────────────────────────────────
def _mape(actual, predicted) -> float:
    a = np.array(actual, dtype=float)
    p = np.array(predicted, dtype=float)
    mask = a != 0
    if mask.sum() == 0:
        return 0.0
    return float(np.mean(np.abs((a[mask] - p[mask]) / a[mask])) * 100)


def _adf_test(data: list) -> tuple:
    """Return (stationary: bool, p_value: float)"""
    if len(data) < 5:
        return True, 0.0
    try:
        res   = adfuller(data, autolag='AIC')
        p_val = res[1]
        return p_val < 0.05, round(p_val, 4)
    except Exception:
        return True, 0.0


# ────────────────────────────────────────────────
# 3. MAIN — panggil dari halaman "Hasil Forecasting"
# ────────────────────────────────────────────────
def run_sarima_comparison(
    demand_data: list,
    ann_forecast: list,
    ann_mape: float,
    n_forecast: int = 8,
    seasonal_period: int = 12,
    trend: str = None,
    ci_width: float = 0.95,
    ref_label: str = "ANN",
    show_scorecard: bool = True,
):
    """
    Tampilkan perbandingan SARIMA vs ANN di bawah hasil ANN.

    Parameter
    ---------
    demand_data     : list  — data historis demand dari input user
    ann_forecast    : list  — hasil prediksi ANN (sudah ada di sistem)
    ann_mape        : float — nilai MAPE ANN (sudah ada di sistem)
    n_forecast      : int   — jumlah bulan ke depan (default 8)
    seasonal_period : int   — panjang siklus musiman, m
                              (12 = bulanan/tahunan, 4 = kuartalan, 7 = harian/mingguan)
    trend           : None | 'c' | 't' | 'ct'
                              Komponen trend deterministik: None=tanpa trend eksplisit,
                              'c'=konstanta, 't'=linear, 'ct'=konstanta+linear.
    ci_width        : float — lebar confidence interval, mis. 0.95 = 95%

    Cara integrasi
    --------------
        from sarima_forecaster import run_sarima_comparison

        run_sarima_comparison(
            demand_data     = st.session_state["demand_list"],
            ann_forecast    = st.session_state["ann_predictions"],
            ann_mape        = st.session_state["ann_mape"],
            n_forecast      = st.session_state["n_forecast"],
            seasonal_period = 12,
            trend           = None,
            ci_width        = 0.95,
        )
    """

    st.markdown("---")
    st.markdown("## 🔁 Pembanding Otomatis: SARIMA vs ANN")
    st.caption(
        "SARIMA dijalankan otomatis dengan data yang sama. "
        "Order (p,d,q)(P,D,Q,m) dipilih secara otomatis via grid search AIC."
    )

    # ── Validasi ──
    if len(demand_data) < 6:
        st.warning(
            "⚠️ Data terlalu sedikit untuk SARIMA (minimal 6 titik data). "
            "Tambahkan lebih banyak data historis."
        )
        return

    data = [float(x) for x in demand_data]

    if len(data) < 2 * seasonal_period:
        st.info(
            f"ℹ️ Data ({len(data)} titik) belum cukup untuk 2 siklus musiman penuh "
            f"(m={seasonal_period}). Komponen musiman dinonaktifkan otomatis — "
            f"model berjalan setara ARIMA biasa sampai data historis lebih panjang."
        )

    # ── Cache order agar tidak re-run setiap render ──
    cache_key = f"sarima_order_{hash(str(data))}_{seasonal_period}_{trend}"
    if cache_key not in st.session_state:
        with st.spinner("🔍 Mencari order SARIMA terbaik (p,d,q)(P,D,Q,m) via AIC..."):
            order, sorder, aic = _best_sarima_order(data, m=seasonal_period, trend=trend)
        st.session_state[cache_key] = (order, sorder, aic)
    else:
        order, sorder, aic = st.session_state[cache_key]

    p, d, q = order
    P, D, Q, m = sorder
    alpha = 1 - ci_width

    # ── Fit model ──
    try:
        model  = SARIMAX(
            data, order=order, seasonal_order=sorder, trend=trend,
            enforce_stationarity=False, enforce_invertibility=False,
        )
        result = model.fit(disp=False)
    except Exception as e:
        st.error(f"❌ SARIMA gagal: {e}")
        st.info("💡 Coba tambah data historis atau kurangi seasonal_period.")
        return

    # ── MAPE in-sample ──
    fitted       = list(result.fittedvalues)
    actual_trim  = data[d:] if d > 0 else data
    fitted_trim  = fitted[d:] if d > 0 else fitted
    min_len      = min(len(actual_trim), len(fitted_trim))
    sarima_mape  = _mape(actual_trim[:min_len], fitted_trim[:min_len])

    # ── Forecast ──
    fc_obj       = result.get_forecast(steps=n_forecast)
    sarima_fc    = list(fc_obj.predicted_mean)
    conf         = fc_obj.conf_int(alpha=alpha)
    conf_arr     = np.asarray(conf)
    lower_ci     = list(conf_arr[:, 0])
    upper_ci     = list(conf_arr[:, 1])

    # ── ADF test ──
    stationary, p_val = _adf_test(data)

    # ════════════════════════════════════════
    # TAMPILAN
    # ════════════════════════════════════════

    # ── Info model ──
    trend_label = {None: "Tanpa trend", "c": "Konstan", "t": "Linear", "ct": "Konstan+Linear"}.get(trend, str(trend))
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Order SARIMA",    f"({p},{d},{q})({P},{D},{Q}){m}")
    c2.metric("Trend",           trend_label)
    c3.metric("AIC Score",       f"{aic:.2f}")
    c4.metric("Data Stasioner",  "Ya ✅" if stationary else f"Tidak → d={d}")
    c5.metric("ADF p-value",     str(p_val))

    st.markdown("---")

    # ── Tabel + Chart ──
    col_tbl, col_chart = st.columns([1, 2])

    with col_tbl:
        st.markdown("#### 📋 Prediksi SARIMA")
        df = pd.DataFrame({
            "Bulan"    : [f"+{i+1}" for i in range(n_forecast)],
            "Prediksi" : [round(v) for v in sarima_fc],
            "Lower CI" : [round(l) for l in lower_ci],
            "Upper CI" : [round(u) for u in upper_ci],
        })
        st.dataframe(df, hide_index=True, use_container_width=True)

        st.markdown(f"**Rata-rata:** {np.mean(sarima_fc):,.0f}")
        st.markdown(f"**Maks:** {max(sarima_fc):,.0f}")
        st.markdown(f"**Min:** {min(sarima_fc):,.0f}")

        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download CSV SARIMA",
            data=csv,
            file_name="forecast_sarima.csv",
            mime="text/csv",
        )

    with col_chart:
        st.markdown("#### 📈 Grafik Perbandingan")

        n_hist = len(data)
        x_hist = list(range(n_hist))
        x_fore = list(range(n_hist, n_hist + n_forecast))

        fig, ax = plt.subplots(figsize=(9, 4.5))
        fig.patch.set_facecolor("#111118")
        ax.set_facecolor("#111118")

        # Historis
        ax.plot(
            x_hist, data,
            color="#e2e2ee", linewidth=2,
            marker="o", markersize=4,
            label="Data Historis", zorder=3
        )

        # ANN forecast
        if len(ann_forecast) >= n_forecast:
            ax.plot(
                x_fore, ann_forecast[:n_forecast],
                color="#00c8a8", linewidth=2, linestyle="--",
                marker="s", markersize=4,
                label=f"{ref_label}", zorder=3
            )

        # SARIMA forecast
        ax.plot(
            x_fore, sarima_fc,
            color="#e63950", linewidth=2, linestyle="--",
            marker="^", markersize=4,
            label=f"SARIMA{order}{sorder} (MAPE in-sample {sarima_mape:.1f}%)", zorder=3
        )

        # Confidence interval
        ax.fill_between(
            x_fore, lower_ci, upper_ci,
            color="#e63950", alpha=0.12,
            label="95% CI SARIMA"
        )

        # Batas historis
        ax.axvline(x=n_hist - 0.5, color="#444466", linestyle=":", linewidth=1.5)
        ylim = ax.get_ylim()
        ax.text(
            n_hist - 0.3, ylim[1] * 0.98,
            "Batas Historis", color="#6a6a88",
            fontsize=7, va="top"
        )

        ax.set_xlabel("Periode", color="#9898b8", fontsize=9)
        ax.set_ylabel("Demand",  color="#9898b8", fontsize=9)
        ax.tick_params(colors="#9898b8", labelsize=8)
        for sp in ax.spines.values():
            sp.set_edgecolor("#2a2a3e")
        ax.grid(color="#1e1e2e", linestyle="--", linewidth=0.7, alpha=0.8)
        ax.legend(
            facecolor="#17171f", edgecolor="#2a2a3e",
            labelcolor="#e2e2ee", fontsize=8
        )
        ax.set_title(
            f"{ref_label} vs SARIMA",
            color="#e2e2ee", fontsize=10, pad=10
        )

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("---")

    if show_scorecard:
        # ── Scorecard ──
        st.markdown("#### 🏆 Scorecard Model")

        winner = "SARIMA" if sarima_mape < ann_mape else "ANN"
        diff   = abs(ann_mape - sarima_mape)
        w_clr  = "#e63950" if winner == "SARIMA" else "#00c8a8"

        ca, cv, cb = st.columns([2, 1, 2])

        with ca:
            border = f"2px solid #00c8a8" if winner == "ANN" else "1px solid #2a2a3e"
            crown  = "<div style='font-size:.72rem;color:#00c8a8;margin-top:.5rem'>👑 Lebih Akurat</div>" if winner == "ANN" else ""
            st.markdown(f"""
            <div style="border:{border};padding:1.25rem;text-align:center;background:#17171f;border-radius:4px;">
              <div style="font-family:monospace;font-size:.62rem;color:#6a6a88;letter-spacing:.12em;text-transform:uppercase;margin-bottom:.4rem">ANN</div>
              <div style="font-family:monospace;font-size:2rem;font-weight:700;color:#00c8a8">{ann_mape:.2f}%</div>
              <div style="font-size:.72rem;color:#9898b8;margin-top:.25rem">MAPE</div>
              {crown}
            </div>""", unsafe_allow_html=True)

        with cv:
            st.markdown("""
            <div style="display:flex;align-items:center;justify-content:center;
                        height:100%;padding-top:.8rem;
                        font-family:monospace;font-size:1.1rem;color:#6a6a88">
              VS
            </div>""", unsafe_allow_html=True)

        with cb:
            border = f"2px solid #e63950" if winner == "SARIMA" else "1px solid #2a2a3e"
            crown  = "<div style='font-size:.72rem;color:#e63950;margin-top:.5rem'>👑 Lebih Akurat</div>" if winner == "SARIMA" else ""
            st.markdown(f"""
            <div style="border:{border};padding:1.25rem;text-align:center;background:#17171f;border-radius:4px;">
              <div style="font-family:monospace;font-size:.62rem;color:#6a6a88;letter-spacing:.12em;text-transform:uppercase;margin-bottom:.4rem">SARIMA {order}{sorder}</div>
              <div style="font-family:monospace;font-size:2rem;font-weight:700;color:#e63950">{sarima_mape:.2f}%</div>
              <div style="font-size:.72rem;color:#9898b8;margin-top:.25rem">MAPE</div>
              {crown}
            </div>""", unsafe_allow_html=True)

        # Kesimpulan
        if winner == "SARIMA":
            kesimpulan = "SARIMA bekerja lebih baik — pola data punya tren dan/atau musiman yang tertangkap baik oleh model statistik klasik."
        else:
            kesimpulan = "ANN menangkap pola non-linear lebih baik — data demand memiliki fluktuasi kompleks yang lebih cocok untuk neural network."

        st.markdown(f"""
        <div style="margin-top:1rem;padding:.85rem 1rem;background:#17171f;
                    border-left:3px solid {w_clr};font-size:.85rem;color:#9898b8;border-radius:0 4px 4px 0">
          <strong style="color:#e2e2ee">Kesimpulan:</strong>
          Model <strong style="color:{w_clr}">{winner}</strong> lebih akurat
          dengan selisih MAPE <strong style="color:{w_clr}">{diff:.2f}%</strong>. {kesimpulan}
        </div>""", unsafe_allow_html=True)

    # ── Detail statistik (collapsible) ──
    st.markdown("---")
    with st.expander("🔬 Detail Statistik SARIMA"):
        d1, d2, d3 = st.columns(3)
        d1.metric("Rata-rata Forecast", f"{np.mean(sarima_fc):,.0f}")
        d2.metric("Maks Forecast",      f"{max(sarima_fc):,.0f}")
        d3.metric("Min Forecast",       f"{min(sarima_fc):,.0f}")

        st.markdown("**Model Summary (ringkas):**")
        summary_lines = str(result.summary()).split("\n")
        st.code("\n".join(summary_lines[:28]), language="text")
