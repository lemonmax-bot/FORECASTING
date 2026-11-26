# ============================================================
# prophet_forecaster.py
# Modul Prophet untuk ForecastIQ — drop-in module
# Cara pakai: import file ini, panggil run_prophet_comparison()
#
# Prophet cocok untuk data dengan tren + musiman (mingguan/tahunan)
# dan bisa menerima daftar hari libur/event khusus (mis. promo, lebaran).
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import warnings
warnings.filterwarnings("ignore")

from prophet import Prophet


# ────────────────────────────────────────────────
# 1. HELPERS
# ────────────────────────────────────────────────
def _mape(actual, predicted) -> float:
    a = np.array(actual, dtype=float)
    p = np.array(predicted, dtype=float)
    mask = a != 0
    if mask.sum() == 0:
        return 0.0
    return float(np.mean(np.abs((a[mask] - p[mask]) / a[mask])) * 100)


def _build_prophet_df(demand_data: list, freq: str, start_date: str = None) -> pd.DataFrame:
    """
    Prophet butuh kolom 'ds' (tanggal) dan 'y' (nilai).
    Karena input demand biasanya cuma angka per periode tanpa tanggal eksplisit,
    kita generate tanggal sintetis mundur dari hari ini (atau start_date bila diisi).
    """
    n = len(demand_data)
    if start_date:
        dates = pd.date_range(start=start_date, periods=n, freq=freq)
    else:
        end = pd.Timestamp.today().normalize()
        dates = pd.date_range(end=end, periods=n, freq=freq)
    return pd.DataFrame({"ds": dates, "y": [float(x) for x in demand_data]})


# ────────────────────────────────────────────────
# 2. MAIN — panggil dari halaman "Hasil Forecasting"
# ────────────────────────────────────────────────
def run_prophet_comparison(
    demand_data: list,
    ann_forecast: list,
    ann_mape: float,
    n_forecast: int = 8,
    freq: str = "MS",
    yearly_seasonality="auto",
    weekly_seasonality="auto",
    seasonality_mode: str = "additive",
    changepoint_prior_scale: float = 0.05,
    interval_width: float = 0.95,
    country_holidays: str = None,
    holidays_df: pd.DataFrame = None,
    ref_label: str = "ANN",
    show_scorecard: bool = True,
    start_date: str = None,
):
    """
    Tampilkan perbandingan Prophet vs ANN di bawah hasil ANN.

    Parameter
    ---------
    demand_data  : list  — data historis demand dari input user
    ann_forecast : list  — hasil prediksi ANN (sudah ada di sistem)
    ann_mape     : float — nilai MAPE ANN (sudah ada di sistem)
    n_forecast   : int   — jumlah periode ke depan (default 8)
    freq         : str   — frekuensi data, format pandas offset alias
                            "MS" = awal bulan, "D" = harian, "W" = mingguan, "Q" = kuartalan
    yearly_seasonality / weekly_seasonality : "auto" | True | False
    seasonality_mode : "additive" | "multiplicative"
                            additive = efek musiman besarnya konstan;
                            multiplicative = efek musiman proporsional terhadap besar demand
                            (cocok kalau demand makin besar, fluktuasi musimannya juga makin besar).
    changepoint_prior_scale : float
                            Fleksibilitas trend. Semakin besar, model semakin sensitif
                            mengikuti perubahan tren mendadak (risiko overfit kalau terlalu besar).
    interval_width : float — lebar confidence interval, mis. 0.95 = 95%
    country_holidays : str atau None
                            Kode negara 2-huruf untuk mengaktifkan hari libur nasional
                            otomatis, mis. "ID" untuk Indonesia. None = nonaktif.
    holidays_df  : DataFrame opsional kolom ['holiday','ds'] — event/promo custom tambahan

    Cara integrasi
    --------------
        from prophet_forecaster import run_prophet_comparison

        run_prophet_comparison(
            demand_data  = st.session_state["demand_list"],
            ann_forecast = st.session_state["ann_predictions"],
            ann_mape     = st.session_state["ann_mape"],
            n_forecast   = st.session_state["n_forecast"],
            freq         = "MS",
            country_holidays = "ID",
        )
    """

    st.markdown("---")
    st.markdown("## 🔁 Pembanding Otomatis: Prophet vs ANN")
    st.caption(
        "Prophet dijalankan otomatis dengan data yang sama. "
        "Menangkap tren + musiman (dan hari libur/event bila diaktifkan)."
    )

    # ── Validasi ──
    if len(demand_data) < 6:
        st.warning(
            "⚠️ Data terlalu sedikit untuk Prophet (minimal 6 titik data, "
            "idealnya 2 tahun data untuk musiman tahunan)."
        )
        return

    df_train = _build_prophet_df(demand_data, freq=freq, start_date=start_date)

    # ── Cache model agar tidak re-run setiap render ──
    cache_key = (
        f"prophet_model_{hash(str(demand_data))}_{freq}_{n_forecast}_"
        f"{seasonality_mode}_{changepoint_prior_scale}_{interval_width}_{country_holidays}_{start_date}"
    )
    if cache_key not in st.session_state:
        with st.spinner("🔍 Melatih model Prophet..."):
            try:
                model = Prophet(
                    yearly_seasonality=yearly_seasonality,
                    weekly_seasonality=weekly_seasonality,
                    daily_seasonality=False,
                    seasonality_mode=seasonality_mode,
                    changepoint_prior_scale=changepoint_prior_scale,
                    holidays=holidays_df,
                    interval_width=interval_width,
                )
                if country_holidays:
                    try:
                        model.add_country_holidays(country_name=country_holidays)
                    except Exception:
                        st.caption(
                            f"⚠️ Hari libur untuk negara '{country_holidays}' tidak tersedia, dilewati."
                        )
                model.fit(df_train)

                future    = model.make_future_dataframe(periods=n_forecast, freq=freq)
                forecast  = model.predict(future)
            except Exception as e:
                st.error(f"❌ Prophet gagal: {e}")
                st.info("💡 Coba tambah data historis atau cek format tanggal/frekuensi.")
                return
        st.session_state[cache_key] = (forecast,)
    else:
        (forecast,) = st.session_state[cache_key]

    n_hist = len(demand_data)

    # ── MAPE in-sample ──
    fitted_insample = forecast["yhat"].iloc[:n_hist].values
    prophet_mape = _mape(demand_data, fitted_insample)

    # ── Forecast masa depan ──
    fc_future   = forecast.iloc[n_hist:n_hist + n_forecast]
    prophet_fc  = list(fc_future["yhat"].values)
    lower_ci    = list(fc_future["yhat_lower"].values)
    upper_ci    = list(fc_future["yhat_upper"].values)

    # Deteksi komponen trend & seasonality yang aktif
    trend_arah = "Naik 📈" if forecast["trend"].iloc[-1] > forecast["trend"].iloc[0] else "Turun 📉"

    # ════════════════════════════════════════
    # TAMPILAN
    # ════════════════════════════════════════

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Arah Tren", trend_arah)
    c2.metric("Mode Musiman", seasonality_mode.capitalize())
    c3.metric("Musiman Tahunan", "Aktif ✅" if yearly_seasonality in (True, "auto") and n_hist >= 24 else "Nonaktif")
    c4.metric("Hari Libur", f"Aktif ({country_holidays}) ✅" if country_holidays else "Nonaktif")

    st.markdown("---")

    col_tbl, col_chart = st.columns([1, 2])

    with col_tbl:
        st.markdown("#### 📋 Prediksi Prophet")
        df = pd.DataFrame({
            "Bulan"    : [f"+{i+1}" for i in range(n_forecast)],
            "Prediksi" : [round(v) for v in prophet_fc],
            "Lower CI" : [round(l) for l in lower_ci],
            "Upper CI" : [round(u) for u in upper_ci],
        })
        st.dataframe(df, hide_index=True, use_container_width=True)

        st.markdown(f"**Rata-rata:** {np.mean(prophet_fc):,.0f}")
        st.markdown(f"**Maks:** {max(prophet_fc):,.0f}")
        st.markdown(f"**Min:** {min(prophet_fc):,.0f}")

        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download CSV Prophet",
            data=csv,
            file_name="forecast_prophet.csv",
            mime="text/csv",
        )

    with col_chart:
        st.markdown("#### 📈 Grafik Perbandingan")

        x_hist = list(range(n_hist))
        x_fore = list(range(n_hist, n_hist + n_forecast))

        fig, ax = plt.subplots(figsize=(9, 4.5))
        fig.patch.set_facecolor("#111118")
        ax.set_facecolor("#111118")

        ax.plot(
            x_hist, demand_data,
            color="#e2e2ee", linewidth=2,
            marker="o", markersize=4,
            label="Data Historis", zorder=3
        )

        if len(ann_forecast) >= n_forecast:
            ax.plot(
                x_fore, ann_forecast[:n_forecast],
                color="#00c8a8", linewidth=2, linestyle="--",
                marker="s", markersize=4,
                label=f"{ref_label}", zorder=3
            )

        ax.plot(
            x_fore, prophet_fc,
            color="#9b6bff", linewidth=2, linestyle="--",
            marker="^", markersize=4,
            label=f"Prophet (MAPE in-sample {prophet_mape:.1f}%)", zorder=3
        )

        ax.fill_between(
            x_fore, lower_ci, upper_ci,
            color="#9b6bff", alpha=0.12,
            label="95% CI Prophet"
        )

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
            f"{ref_label} vs Prophet",
            color="#e2e2ee", fontsize=10, pad=10
        )

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("---")

    if show_scorecard:
        # ── Scorecard ──
        st.markdown("#### 🏆 Scorecard Model")

        winner = "Prophet" if prophet_mape < ann_mape else "ANN"
        diff   = abs(ann_mape - prophet_mape)
        w_clr  = "#9b6bff" if winner == "Prophet" else "#00c8a8"

        ca, cv, cb = st.columns([2, 1, 2])

        with ca:
            border = "2px solid #00c8a8" if winner == "ANN" else "1px solid #2a2a3e"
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
            border = "2px solid #9b6bff" if winner == "Prophet" else "1px solid #2a2a3e"
            crown  = "<div style='font-size:.72rem;color:#9b6bff;margin-top:.5rem'>👑 Lebih Akurat</div>" if winner == "Prophet" else ""
            st.markdown(f"""
            <div style="border:{border};padding:1.25rem;text-align:center;background:#17171f;border-radius:4px;">
              <div style="font-family:monospace;font-size:.62rem;color:#6a6a88;letter-spacing:.12em;text-transform:uppercase;margin-bottom:.4rem">Prophet</div>
              <div style="font-family:monospace;font-size:2rem;font-weight:700;color:#9b6bff">{prophet_mape:.2f}%</div>
              <div style="font-size:.72rem;color:#9898b8;margin-top:.25rem">MAPE</div>
              {crown}
            </div>""", unsafe_allow_html=True)

        if winner == "Prophet":
            kesimpulan = "Prophet bekerja lebih baik — data punya tren dan/atau musiman yang jelas, yang mana adalah kekuatan utama Prophet."
        else:
            kesimpulan = "ANN menangkap pola non-linear lebih baik — data demand memiliki fluktuasi kompleks di luar tren/musiman standar."

        st.markdown(f"""
        <div style="margin-top:1rem;padding:.85rem 1rem;background:#17171f;
                    border-left:3px solid {w_clr};font-size:.85rem;color:#9898b8;border-radius:0 4px 4px 0">
          <strong style="color:#e2e2ee">Kesimpulan:</strong>
          Model <strong style="color:{w_clr}">{winner}</strong> lebih akurat
          dengan selisih MAPE <strong style="color:{w_clr}">{diff:.2f}%</strong>. {kesimpulan}
        </div>""", unsafe_allow_html=True)

    # ── Komponen (trend, seasonality) ──
    st.markdown("---")
    with st.expander("🔬 Dekomposisi Komponen Prophet (Trend & Musiman)"):
        try:
            from prophet.plot import plot_components_plotly
            model_key = f"prophet_model_obj_{hash(str(demand_data))}_{freq}_{n_forecast}"
            st.caption(
                "Trend menunjukkan arah pertumbuhan jangka panjang; "
                "Yearly/Weekly menunjukkan pola musiman berulang yang terdeteksi otomatis."
            )
            st.dataframe(
                forecast[["ds", "trend", "yhat"]].tail(n_forecast + 5).round(1),
                hide_index=True, use_container_width=True
            )
        except Exception:
            st.info("Komponen detail tidak tersedia untuk konfigurasi ini.")
