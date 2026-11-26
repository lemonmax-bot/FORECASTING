# AGENTS.md — Forecastly (PPIC Demand Forecasting)

Panduan untuk AI agent dan kontributor. Baca seluruhnya sebelum mengubah kode.

## 1. Ringkasan proyek

Forecastly adalah aplikasi **Streamlit** untuk peramalan demand (konteks PPIC; preset FMCG, Pakaian & Sepatu, Skincare & Kosmetik). Alur:

1. Pengguna memasukkan data demand historis per periode (manual / CSV) → **divalidasi** (`validate_demand`).
2. Beberapa model dibandingkan lewat **walk-forward validation** dengan metrik yang sama pada skala asli demand; model terbaik (atau ensemble) dipilih.
3. Hasil disimpan per user di **PostgreSQL (Supabase)** dan, opsional, dikirim ke tabel `forecast_results` untuk dibaca **Inventory Dashboard** (membaca `annual_demand` → EOQ/ROP).

Bahasa UI dan komentar: **Bahasa Indonesia**. Pertahankan.

## 2. Struktur repo

| File | Fungsi |
|---|---|
| `app.py` | Entry point Streamlit: login/register, halaman Forecasting / History / Profile, ANN dasar (tab training), akses DB (psycopg2). |
| `forecast_models.py` | **Murni (tanpa Streamlit).** Semua model dengan signature sama `fn(train, h, ctx) -> np.ndarray`: Naive, Seasonal Naive, Moving Average, ETS, Theta, SARIMA, Prophet, Croston-SBA, TSB, ANN multi-lag. Juga `MODEL_FUNCS`, `BASELINES`, `PRESETS` (default model per jenis bisnis). |
| `forecast_eval.py` | **Murni.** Metrik (WAPE, sMAPE, MAE, RMSE, Bias, MASE), `profile_series`, `compare_models` (backtest + ensemble + pemilihan model), `validate_demand`. Berisi juga `walk_forward_ann` versi lama. |
| `model_comparison.py` | UI Streamlit untuk profil data, leaderboard, grafik; memanggil `compare_models` (di-cache `st.cache_data`) dan mengembalikan forecast model terpilih. |
| `sarima_forecaster.py`, `prophet_forecaster.py` | Tampilan detail SARIMA/Prophet (interval kepercayaan, ringkasan). Scorecard lama dimatikan (`show_scorecard=False`) karena tidak setara. |
| `ppic_forecast_bridge.py` | Helper sinkronisasi (SQLAlchemy). **Tidak dipakai `app.py`**; fungsinya terduplikasi di `app.py`. |
| `tests/test_forecast_eval.py` | Tes cepat untuk metrik, validasi, kontrak backtest, dan kebocoran data. |
| `requirements.txt`, `.devcontainer/` | Dependensi (belum di-pin) dan Codespaces (Python 3.11, port 8501). |

Pisahkan **perhitungan** (modul murni) dari **tampilan** (Streamlit). Logika baru masuk ke `forecast_models.py` / `forecast_eval.py` agar bisa dites tanpa Streamlit/DB.

## 3. Menjalankan & menguji

```bash
pip install -r requirements.txt
streamlit run app.py
python -m pytest -q          # tes cepat, tanpa DB/Prophet
```

Butuh `.streamlit/secrets.toml` (di `.gitignore`, **jangan di-commit**):

```toml
[database]
url = "postgresql://USER:PASSWORD@HOST:PORT/DBNAME"
```

Aplikasi berhenti (`st.stop()`) bila koneksi DB gagal. Satu kali "Mulai Forecasting" dengan 3–5 model + Prophet memakan ±10–60 detik; hasil backtest di-cache.

## 4. Database

Dibuat otomatis oleh `create_tables()` di `app.py`:

- `users(username PK, password, email, created_at)`
- `forecast_history(id, username FK, forecast_data JSONB, parameters JSONB, created_at)`
- `forecast_results(id, product_sku, product_name, bulan_ke, prediksi_demand, model_mape, window_size, forecast_date)`

Dibaca dari app lain: `products(sku, name, is_active)` milik Inventory Dashboard. Skemanya **bukan** milik repo ini.

Aturan:
- Selalu query berparameter (`%s` / `:param`); jangan f-string SQL.
- Koneksi psycopg2 di-cache dengan `autocommit = True` (kompatibel Supabase pooler).
- `forecast_results` dibaca pihak lain. Perubahan arti nilai dikoordinasikan dengan Inventory Dashboard.
- **Arti `model_mape` sudah berubah**: kini berisi **WAPE backtest model terpilih** (bukan MAPE), dan `prediksi_demand` berisi forecast **model terpilih** (bukan lagi ANN lama). `forecast_history.parameters` menyimpan `metric_name` dan `best_model`; baris lama tanpa kunci itu tetap harus bisa ditampilkan.

## 5. Konvensi kode

- Python 3.11, gaya mengikuti kode yang ada (`snake_case`, komentar Indonesia).
- Setiap interaksi widget menjalankan ulang seluruh `app.py`; state lintas-rerun di `st.session_state`.
- Tutup figure matplotlib setelah `st.pyplot(fig)` dengan `plt.close(fig)`.
- Jangan `except:` kosong; tangkap exception spesifik dan tampilkan pesan berguna.
- Jangan menaruh kredensial, URL DB, atau data pengguna di kode, log, atau commit.
- Model baru: tambahkan fungsi `fn(train, h, ctx)` di `forecast_models.py` (return array panjang `h`, boleh raise untuk gagal), daftarkan di `MODEL_FUNCS`, masukkan ke `PRESETS` yang relevan, tambah tes. Jangan menambah model ke `BASELINES` kecuali memang pembanding sederhana.

## 6. Aturan metrik & validasi (jangan dilanggar)

1. Semua model dinilai dengan **protokol dan metrik yang sama**, pada **skala asli demand**, pada data yang **tidak dipakai melatih** model itu (walk-forward). Jangan membandingkan error in-sample dengan out-of-sample.
2. **Jangan memakai MAPE biasa** (banyak bulan bernilai 0). Pakai WAPE, sMAPE, MAE, RMSE, Bias, MASE.
3. Selalu sertakan **baseline** (Naive, Seasonal Naive). Bila tidak ada model yang mengalahkannya, UI harus memperingatkan dan tidak menyebutnya "pemenang".
4. Bila > 30% periode bernilai 0, peringkat memakai **RMSE** (WAPE/MAE menguntungkan forecast ≈ 0 yang tidak berguna untuk stok). Selalu tampilkan **Bias**.
5. Normalisasi dan semua penyetelan memakai **data train saja** (tes `test_no_leakage_...` menjaga ini).
6. **Ensemble tanpa seleksi** (rata-rata/median semua model non-baseline) lebih aman daripada memilih pemenang dari sedikit titik uji; ensemble rata-rata dipilih bila selisihnya ≤ 3% dari model terbaik.
7. Skor model terpilih cenderung optimistis (winner's curse). Jangan mengklaim akurasi absolut, terutama dengan data < 24 titik atau < 4 titik uji.
8. ANN multi-lag memakai output sigmoid dengan headroom 30% di atas maksimum; forecast rekursif bisa konvergen ke nilai datar. Hormati ini saat menafsirkan.
9. Alur `validate_demand` harus tetap menolak: NaN, inf, negatif, konstan, < 6 titik, dan `window_size` yang terlalu besar.

## 7. Status perbaikan & masalah yang masih terbuka

Sudah diperbaiki: metrik tidak setara antar model, ANN 1-input yang datar, validasi input, tanggal Prophet sintetis (kini ada input bulan awal data), kebocoran normalisasi di backtest, figure matplotlib tidak ditutup.

Masih terbuka (kerjakan bila diminta):
- Hasil forecast hanya dirender di dalam `if start_button:` → hilang saat widget lain berubah atau tombol download ditekan. Simpan di `st.session_state`.
- Sinkron ke `forecast_results` hanya `INSERT` (menjalankan SKU yang sama dua kali menggandakan baris).
- Password di-hash SHA-256 tanpa salt; pesan login membedakan "username tidak ditemukan" vs "password salah"; belum ada pembatasan percobaan login.
- Koneksi DB di-cache global tanpa reconnect; `create_tables()` berjalan di setiap rerun.
- `requirements.txt` belum di-pin; `use_container_width` sudah deprecated di Streamlit terbaru (ganti `width="stretch"` bila versi dipin); alias pandas `"Q"` deprecated (`"QE"`).
- Model belum memakai variabel eksogen (kalender promo, harga, stok-out). Lonjakan promo terbaca sebagai error/bias.
- Asumsi data **bulanan** dipakai UI, kolom `bulan_ke`, dan sinkron inventory.
- `ppic_forecast_bridge.py` dan `save_forecast_to_inventory` di `app.py` duplikat.

## 8. Checklist sebelum commit / PR

- [ ] `python -m pytest -q` lulus.
- [ ] `python -m py_compile app.py forecast_models.py forecast_eval.py model_comparison.py sarima_forecaster.py prophet_forecaster.py`
- [ ] Jalankan `streamlit run app.py`: register → login → forecast data contoh → leaderboard tampil → History → Logout.
- [ ] Uji kasus tepi: data < 6 titik, konstan, banyak nol, ada NaN/negatif, `window_size` besar.
- [ ] Tidak ada secret/data pengguna ikut ter-commit.
- [ ] Bila menyentuh `forecast_results` atau arti metrik, catat dampaknya untuk Inventory Dashboard di deskripsi PR.
- [ ] Dependensi baru di-pin versinya (Prophet/cmdstanpy berat dan sensitif versi).

## 9. Jangan dilakukan

- Jangan mengganti library inti (Streamlit, psycopg2, statsmodels, Prophet) tanpa diminta.
- Jangan mengubah skema tabel milik app lain.
- Jangan menampilkan "model terbaik" tanpa validasi walk-forward dan pembanding baseline.
- Jangan menulis ulang file besar sekaligus; lakukan perubahan kecil yang bisa diuji per langkah.
