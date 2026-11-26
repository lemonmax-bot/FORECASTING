"""
model_comparison.py - tampilan Streamlit untuk perbandingan multi-model.

Dipanggil dari app.py (tab "Hasil Forecasting"). Semua perhitungan ada di
forecast_eval.compare_models (murni, tanpa Streamlit); file ini hanya menampilkan
profil data, leaderboard, grafik, dan mengembalikan forecast model terpilih.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from forecast_eval import compare_models, profile_series

AUTO_LABEL = "Otomatis (terbaik di backtest)"
_COLORS = {"Baseline": "#9aa0a6", "Model": "#3b82f6", "Ensemble": "#10b981"}


@st.cache_data(show_spinner=False, max_entries=16)
def _cached_compare(y_tuple, model_names, ctx_json, h_forecast, h_bt, max_origins):
    return compare_models(np.array(y_tuple, dtype=float), list(model_names),
                          json.loads(ctx_json), h_forecast, h_bt, max_origins)


def run_model_comparison(demand, h_forecast, model_names, ctx,
                         h_bt=3, max_origins=6, final_choice=AUTO_LABEL):
    """
    Jalankan & tampilkan perbandingan. Return dict:
      final_model, final_forecast (np.ndarray), final_wape, rank_metric, leaderboard, result
    """
    demand = np.asarray(demand, float)
    m = int(ctx.get("m", 12))

    st.markdown("## 🏆 Perbandingan Model (Walk-Forward Validation)")
    st.caption(
        "Semua model dilatih ulang di tiap titik uji hanya dengan data sebelum titik itu, lalu dinilai pada "
        "data yang belum dilihat, dengan metrik yang sama pada skala asli demand."
    )

    # ── Profil data ──
    prof = profile_series(demand, m)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Titik data", prof["n"])
    c2.metric("Periode nol", f"{prof['zero_pct']:.0f}%")
    c3.metric("ADI / CV²", f"{prof['adi']:.2f} / {prof['cv2']:.2f}")
    c4.metric("Tren / periode", f"{prof['trend_pct_per_periode']:+.1f}%")
    c5.metric("Pola", prof["kelas"])
    seas = prof["seasonal_strength"]
    st.caption(
        f"💡 {prof['saran']} "
        + (f"Korelasi musiman (lag {m}): {seas:.2f}." if seas is not None
           else f"Data < 2 siklus (m={m}); musiman tidak diuji.")
    )

    # ── Backtest ──
    with st.spinner("⏳ Menjalankan walk-forward validation (±10–40 detik, hasil di-cache)..."):
        res = _cached_compare(tuple(float(v) for v in demand), tuple(model_names),
                              json.dumps(ctx, sort_keys=True, default=str),
                              int(h_forecast), int(h_bt), int(max_origins))

    lb = res["leaderboard"].copy()
    rank_col = res["rank_metric"]
    all_fc = res["all_forecasts"]

    # ── Model hasil akhir ──
    if final_choice != AUTO_LABEL and final_choice in all_fc:
        final_model = final_choice
    else:
        if final_choice != AUTO_LABEL:
            st.warning(f"Model '{final_choice}' tidak tersedia/gagal; memakai pilihan otomatis.")
        final_model = res["best_model"]
    final_forecast = np.asarray(all_fc[final_model], float)
    final_row = lb[lb["Model"] == final_model].iloc[0]

    for w in res["warnings"]:
        st.warning(w)

    # ── Ringkasan ──
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Model terpilih", final_model)
    k2.metric("WAPE backtest", f"{final_row['WAPE (%)']:.1f}%")
    k3.metric("Bias", f"{final_row['Bias (%)']:+.1f}%")
    k4.metric("Titik uji", f"{res['n_origins']} × {res['h_bt']} langkah")
    if final_choice == AUTO_LABEL and final_model != res["leaderboard"].iloc[0]["Model"]:
        st.caption("Ensemble dipilih karena selisihnya ≤ 3% dari model terbaik tunggal (lebih stabil, "
                   "menghindari bias seleksi).")

    # ── Leaderboard ──
    show = lb.copy()
    show.insert(0, "", ["🏆" if r == final_model else "" for r in show["Model"]])
    for col in ["WAPE (%)", "sMAPE (%)", "Bias (%)", "Skill vs Naive (%)"]:
        show[col] = show[col].round(1)
    show["MAE"] = show["MAE"].round(0)
    show["RMSE"] = show["RMSE"].round(0)
    show["MASE"] = show["MASE"].round(2)
    st.markdown(f"#### 📋 Leaderboard (diurutkan menurut **{rank_col}**)")
    st.dataframe(show, hide_index=True, use_container_width=True)

    if res["errors"]:
        with st.expander("⚠️ Model yang gagal dijalankan"):
            for k, v in res["errors"].items():
                st.write(f"**{k}**: {v}")

    # ── Grafik ──
    g1, g2 = st.columns([1, 2])
    with g1:
        fig, ax = plt.subplots(figsize=(5, 4.5))
        d = lb.sort_values(rank_col, ascending=False)
        ax.barh(d["Model"], d[rank_col], color=[_COLORS[t] for t in d["Tipe"]])
        naive_val = lb.loc[lb["Model"] == "Naive", rank_col]
        if len(naive_val):
            ax.axvline(float(naive_val.iloc[0]), color="#ef4444", linestyle="--", linewidth=1, label="Naive")
            ax.legend(fontsize=8)
        ax.set_xlabel(rank_col)
        ax.set_title("Error backtest (lebih kecil = lebih baik)", fontsize=10)
        ax.grid(True, axis="x", alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with g2:
        n = len(demand)
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.plot(range(n), demand, "o-", color="#374151", linewidth=2, markersize=4, label="Data historis")
        xf = range(n, n + h_forecast)
        others = [r for r in lb["Model"] if r != final_model][:3]
        for nm in others:
            ax.plot(xf, all_fc[nm], "--", linewidth=1, alpha=0.7, label=nm)
        ax.plot(xf, final_forecast, "s-", color="#ef4444", linewidth=2.5, markersize=5,
                label=f"{final_model} (terpilih)")
        ax.axvline(n - 0.5, color="gray", linestyle=":", linewidth=1.5)
        ax.set_xlabel("Periode")
        ax.set_ylabel("Demand")
        ax.set_title("Forecast model terpilih vs 3 model teratas lainnya", fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with st.expander("🔎 Forecast semua model"):
        tbl = pd.DataFrame({k: np.round(v).astype(int) for k, v in all_fc.items()})
        tbl.insert(0, "Periode", [f"+{i + 1}" for i in range(h_forecast)])
        st.dataframe(tbl, hide_index=True, use_container_width=True)

    with st.expander("📖 Cara membaca metrik & batasannya"):
        st.markdown(
            "- **WAPE** = total |error| ÷ total aktual. Aman untuk bulan bernilai 0 (tidak seperti MAPE).\n"
            "- **sMAPE** = error relatif simetris; **MAE/RMSE** = error dalam satuan unit (RMSE menghukum error besar).\n"
            "- **Bias** = (forecast − aktual) ÷ aktual. Positif = over-forecast (stok berlebih), "
            "negatif = under-forecast (risiko stockout). Bias konsisten lebih berbahaya daripada error acak.\n"
            "- **MASE** < 1 berarti lebih baik daripada naive; **Skill vs Naive** = persentase perbaikan atas naive.\n"
            "- Model terpilih adalah pemenang dari beberapa titik uji, sehingga skornya cenderung **optimistis**. "
            "Semakin sedikit titik uji / data, semakin besar efeknya.\n"
            "- Peringkat memakai RMSE (bukan WAPE) bila > 30% periode bernilai 0, karena WAPE/MAE "
            "menguntungkan forecast mendekati 0."
        )

    return {
        "final_model": final_model,
        "final_forecast": final_forecast,
        "final_wape": float(final_row["WAPE (%)"]),
        "rank_metric": rank_col,
        "leaderboard": lb,
        "result": res,
    }
