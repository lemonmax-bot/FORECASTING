import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import io
import hashlib
from datetime import datetime
import psycopg2
from psycopg2.extras import Json
import json
from forecast_models import PRESETS, MODEL_FUNCS, BASELINES, ENSEMBLE_MEAN, ENSEMBLE_MEDIAN
from forecast_eval import wape, validate_demand
from model_comparison import run_model_comparison, AUTO_LABEL

# ===========================
# KONFIGURASI HALAMAN
# ===========================
st.set_page_config(
    page_title="Forecastly",
    page_icon="📊",
    layout="wide"
)

# ===========================
# DATABASE CONFIGURATION
# ===========================

@st.cache_resource
def init_connection():
    """Initialize PostgreSQL connection"""
    try:
        # Ambil connection string dari Streamlit Secrets
        conn = psycopg2.connect(st.secrets["database"]["url"])
        # Autocommit: tiap statement langsung commit sendiri.
        # Penting untuk Supabase Transaction Pooler (PgBouncer) & mencegah
        # koneksi yang di-cache "macet" (aborted transaction) kalau ada 1
        # statement gagal di tengah jalan.
        conn.autocommit = True
        return conn
    except Exception as e:
        st.error(f"❌ Database connection failed: {e}")
        st.stop()

def create_tables():
    """Create tables if not exists"""
    conn = init_connection()
    cur = conn.cursor()
    
    # Table untuk users
    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            username VARCHAR(50) PRIMARY KEY,
            password VARCHAR(64) NOT NULL,
            email VARCHAR(100) NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    # Table untuk forecast history
    cur.execute("""
        CREATE TABLE IF NOT EXISTS forecast_history (
            id SERIAL PRIMARY KEY,
            username VARCHAR(50) REFERENCES users(username) ON DELETE CASCADE,
            forecast_data JSONB NOT NULL,
            parameters JSONB NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # Table untuk hasil forecast yang disync ke Inventory Dashboard
    # (dibaca oleh app Inventory Dashboard, dan oleh ppic_forecast_bridge.py)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS forecast_results (
            id SERIAL PRIMARY KEY,
            product_sku VARCHAR(50) NOT NULL,
            product_name VARCHAR(200) NOT NULL,
            bulan_ke INTEGER NOT NULL,
            prediksi_demand DOUBLE PRECISION NOT NULL,
            model_mape DOUBLE PRECISION,
            window_size INTEGER,
            forecast_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    conn.commit()
    cur.close()

# Initialize database
create_tables()

# ===========================
# DATABASE FUNCTIONS
# ===========================

def hash_password(password):
    """Hash password menggunakan SHA256"""
    return hashlib.sha256(password.encode()).hexdigest()

def register_user_db(username, password, email):
    """Register user baru ke database"""
    conn = init_connection()
    cur = conn.cursor()
    
    try:
        # Cek apakah username sudah ada
        cur.execute("SELECT username FROM users WHERE username = %s", (username,))
        if cur.fetchone():
            return False, "Username sudah digunakan!"
        
        # Insert user baru
        cur.execute(
            "INSERT INTO users (username, password, email) VALUES (%s, %s, %s)",
            (username, hash_password(password), email)
        )
        conn.commit()
        cur.close()
        return True, "Registrasi berhasil! Silakan login."
    except Exception as e:
        conn.rollback()
        cur.close()
        return False, f"Error: {str(e)}"

def login_user_db(username, password):
    """Login user dari database"""
    conn = init_connection()
    cur = conn.cursor()
    
    cur.execute("SELECT password FROM users WHERE username = %s", (username,))
    result = cur.fetchone()
    cur.close()
    
    if not result:
        return False, "Username tidak ditemukan!"
    
    if result[0] == hash_password(password):
        return True, "Login berhasil!"
    else:
        return False, "Password salah!"

def save_forecast_to_db(username, forecast_data, params):
    """Simpan hasil forecast ke database"""
    conn = init_connection()
    cur = conn.cursor()
    
    try:
        cur.execute(
            "INSERT INTO forecast_history (username, forecast_data, parameters) VALUES (%s, %s, %s)",
            (username, Json(forecast_data), Json(params))
        )
        conn.commit()
        cur.close()
        return True
    except Exception as e:
        conn.rollback()
        cur.close()
        st.error(f"Error saving forecast: {e}")
        return False

def get_user_history_db(username):
    """Ambil history forecast user dari database"""
    conn = init_connection()
    cur = conn.cursor()
    
    cur.execute(
        "SELECT id, forecast_data, parameters, created_at FROM forecast_history WHERE username = %s ORDER BY created_at DESC",
        (username,)
    )
    results = cur.fetchall()
    cur.close()
    
    history = []
    for row in results:
        history.append({
            'id': row[0],
            'forecast_data': row[1],
            'params': row[2],
            'timestamp': row[3].strftime("%Y-%m-%d %H:%M:%S")
        })
    
    return history

def get_user_info_db(username):
    """Ambil info user dari database"""
    conn = init_connection()
    cur = conn.cursor()
    
    cur.execute(
        "SELECT email, created_at FROM users WHERE username = %s",
        (username,)
    )
    result = cur.fetchone()
    cur.close()
    
    if result:
        return {
            'email': result[0],
            'created_at': result[1].strftime("%Y-%m-%d %H:%M:%S")
        }
    return None

def delete_user_history_db(username):
    """Hapus semua history user"""
    conn = init_connection()
    cur = conn.cursor()
    
    try:
        cur.execute("DELETE FROM forecast_history WHERE username = %s", (username,))
        conn.commit()
        cur.close()
        return True
    except Exception as e:
        conn.rollback()
        cur.close()
        return False

# ===========================
# INTEGRASI INVENTORY DASHBOARD
# ===========================

def get_inventory_products():
    """Ambil daftar SKU & nama barang dari tabel products di inventory."""
    try:
        conn = init_connection()
        cur  = conn.cursor()
        cur.execute("""
            SELECT sku, name FROM products
            WHERE is_active = TRUE
            ORDER BY name
        """)
        rows = cur.fetchall()
        cur.close()
        # Return dict: {"Nama (SKU)": "SKU"}
        return {f"{name} ({sku})": sku for sku, name in rows}
    except Exception:
        return {}  # Jika tabel belum ada, kembalikan kosong


def save_forecast_to_inventory(sku, product_name, predictions, mape, window_size):
    """
    Simpan hasil forecast ke tabel forecast_results
    supaya Inventory Dashboard bisa membaca & sync annual_demand.
    """
    try:
        conn = init_connection()
        cur  = conn.cursor()
        for i, pred in enumerate(predictions):
            cur.execute("""
                INSERT INTO forecast_results
                    (product_sku, product_name, bulan_ke,
                     prediksi_demand, model_mape, window_size)
                VALUES (%s, %s, %s, %s, %s, %s)
            """, (sku, product_name, i + 1, float(pred), float(mape), int(window_size)))
        conn.commit()
        cur.close()
        return True
    except Exception as e:
        st.warning(f"Tidak bisa sync ke inventory: {e}")
        return False


def get_user_stats_db(username):
    """Ambil statistik user"""
    conn = init_connection()
    cur = conn.cursor()
    
    cur.execute(
        "SELECT COUNT(*) FROM forecast_history WHERE username = %s",
        (username,)
    )
    total = cur.fetchone()[0]
    
    cur.execute(
        "SELECT created_at FROM forecast_history WHERE username = %s ORDER BY created_at DESC LIMIT 1",
        (username,)
    )
    last = cur.fetchone()
    last_activity = last[0].strftime("%Y-%m-%d %H:%M:%S") if last else "Belum ada"
    
    cur.close()
    
    return {
        'total_forecasts': total,
        'last_activity': last_activity
    }

# ===========================
# SESSION STATE MANAGEMENT
# ===========================

def init_session_state():
    """Initialize session state"""
    if 'logged_in' not in st.session_state:
        st.session_state.logged_in = False
    if 'current_user' not in st.session_state:
        st.session_state.current_user = None

init_session_state()

# ===========================
# NEURAL NETWORK FUNCTIONS
# ===========================

def sigmoid(x): 
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x): 
    return x * (1 - x)

class NeuralNetwork:
    def __init__(self, input_size, hidden1_size, hidden2_size, output_size, learning_rate):
        self.learning_rate = learning_rate
        self.hidden1_weights = np.random.uniform(-1, 1, (input_size, hidden1_size))
        self.hidden1_bias = np.random.uniform(-1, 1, (1, hidden1_size))
        self.hidden2_weights = np.random.uniform(-1, 1, (hidden1_size, hidden2_size))
        self.hidden2_bias = np.random.uniform(-1, 1, (1, hidden2_size))
        self.output_weights = np.random.uniform(-1, 1, (hidden2_size, output_size))
        self.output_bias = np.random.uniform(-1, 1, (1, output_size))
    
    def forward(self, X):
        self.hidden1_input = np.dot(X, self.hidden1_weights) + self.hidden1_bias
        self.hidden1_output = sigmoid(self.hidden1_input)
        self.hidden2_input = np.dot(self.hidden1_output, self.hidden2_weights) + self.hidden2_bias
        self.hidden2_output = sigmoid(self.hidden2_input)
        self.final_input = np.dot(self.hidden2_output, self.output_weights) + self.output_bias
        self.final_output = sigmoid(self.final_input)
        return self.final_output
    
    def backward(self, X, y, output):
        self.output_error = y - output
        self.output_delta = self.output_error * sigmoid_derivative(output)
        self.hidden2_error = np.dot(self.output_delta, self.output_weights.T)
        self.hidden2_delta = self.hidden2_error * sigmoid_derivative(self.hidden2_output)
        self.hidden1_error = np.dot(self.hidden2_delta, self.hidden2_weights.T)
        self.hidden1_delta = self.hidden1_error * sigmoid_derivative(self.hidden1_output)
        self.output_weights += np.dot(self.hidden2_output.T, self.output_delta) * self.learning_rate
        self.output_bias += np.sum(self.output_delta, axis=0, keepdims=True) * self.learning_rate
        self.hidden2_weights += np.dot(self.hidden1_output.T, self.hidden2_delta) * self.learning_rate
        self.hidden2_bias += np.sum(self.hidden2_delta, axis=0, keepdims=True) * self.learning_rate
        self.hidden1_weights += np.dot(X.T, self.hidden1_delta) * self.learning_rate
        self.hidden1_bias += np.sum(self.hidden1_delta, axis=0, keepdims=True) * self.learning_rate
        return np.mean(self.output_error ** 2)

def forecast_future(model, last_known_input, steps, data_min, data_max):
    forecast_results_norm = []
    current_input = last_known_input
    
    for _ in range(steps):
        next_pred_norm = model.forward(current_input)
        forecast_results_norm.append(next_pred_norm[0][0])
        current_input = next_pred_norm
    
    forecast_results_denorm = np.array(forecast_results_norm) * (data_max - data_min) + data_min
    return forecast_results_denorm

# ===========================
# LOGIN/REGISTER PAGE
# ===========================

if not st.session_state.logged_in:
    st.title("🔐 Forecastly - Login")
    st.markdown("### Sistem Forecasting dengan Machine Learning")
    
    tab1, tab2 = st.tabs(["🔑 Login", "📝 Register"])
    
    with tab1:
        st.subheader("Login ke Akun Anda")
        login_username = st.text_input("Username", key="login_user")
        login_password = st.text_input("Password", type="password", key="login_pass")
        
        if st.button("🚀 Login", type="primary", use_container_width=True):
            if login_username and login_password:
                success, message = login_user_db(login_username, login_password)
                if success:
                    st.session_state.logged_in = True
                    st.session_state.current_user = login_username
                    st.success(message)
                    st.rerun()
                else:
                    st.error(message)
            else:
                st.warning("Mohon isi username dan password!")
    
    with tab2:
        st.subheader("Buat Akun Baru")
        reg_username = st.text_input("Username", key="reg_user")
        reg_email = st.text_input("Email", key="reg_email")
        reg_password = st.text_input("Password", type="password", key="reg_pass")
        reg_password2 = st.text_input("Konfirmasi Password", type="password", key="reg_pass2")
        
        if st.button("📝 Register", type="primary", use_container_width=True):
            if reg_username and reg_email and reg_password and reg_password2:
                if reg_password != reg_password2:
                    st.error("Password tidak cocok!")
                elif len(reg_password) < 6:
                    st.error("Password minimal 6 karakter!")
                else:
                    success, message = register_user_db(reg_username, reg_password, reg_email)
                    if success:
                        st.success(message)
                    else:
                        st.error(message)
            else:
                st.warning("Mohon isi semua field!")
    
    st.markdown("---")
    st.success("✅ **Database:** PostgreSQL (Production Ready)")
    st.info("💡 Data tersimpan permanen di cloud database")

else:
    # ===========================
    # MAIN APP (SETELAH LOGIN)
    # ===========================

    import os
    if os.path.exists("assets/logo.png"):
        st.image("assets/logo.png", width=180)

    col1, col2, col3 = st.columns([3, 1, 1])
    with col1:
        st.title("📊 Forecastly")
    with col2:
        st.metric("👤 User", st.session_state.current_user)
    with col3:
        if st.button("🚪 Logout", use_container_width=True):
            st.session_state.logged_in = False
            st.session_state.current_user = None
            st.rerun()
    
    st.markdown("---")
    
    page = st.sidebar.radio(
        "📑 Menu Navigasi:",
        ["🏠 Forecasting", "📜 History", "👤 Profile"]
    )
    
    if page == "🏠 Forecasting":
        st.sidebar.markdown("---")
        st.sidebar.header("⚙️ Pengaturan")
        
        input_method = st.sidebar.radio(
            "Metode Input Data:",
            ["Input Manual", "Upload CSV"]
        )
        
        demand = None
        
        if input_method == "Input Manual":
            st.sidebar.subheader("Input Data Demand")
            demand_input = st.sidebar.text_area(
                "Masukkan data demand (pisahkan dengan koma):",
                value="3000, 0, 5000, 3500, 0, 6000, 3000, 0, 0, 2000, 8000, 3000",
                height=100
            )
            _tokens = [x.strip() for x in demand_input.replace("\n", ",").split(",") if x.strip() != ""]
            demand = pd.to_numeric(pd.Series(_tokens, dtype="object"), errors="coerce").to_numpy(dtype=float)
        else:
            uploaded_file = st.sidebar.file_uploader("Upload file CSV", type=['csv'])
            if uploaded_file is not None:
                try:
                    df = pd.read_csv(uploaded_file)
                    _col = 'demand' if 'demand' in df.columns else df.columns[0]
                    demand = pd.to_numeric(df[_col], errors='coerce').to_numpy(dtype=float)
                    st.sidebar.success(f"✅ Data berhasil diupload ({len(demand)} data, kolom '{_col}')")
                except Exception as e:
                    st.sidebar.error(f"❌ Gagal membaca file CSV: {e}")
        
        st.sidebar.markdown("---")
        st.sidebar.subheader("🎯 Parameter Model")
        
        window_size = st.sidebar.slider("Window Size (Smoothing):", 2, 10, 6)
        jumlah_bulan_forecast = st.sidebar.slider("Jumlah Bulan Forecast:", 1, 24, 12)

        # ── Validasi input data ──────────────────────────────
        if demand is not None:
            _errs, _warns = validate_demand(demand, window_size)
            for _e in _errs:
                st.sidebar.error(f"❌ {_e}")
            for _w in _warns:
                st.sidebar.warning(f"⚠️ {_w}")
            if _errs:
                demand = None

        # ── Jenis bisnis & pemilihan model ───────────────────
        st.sidebar.markdown("---")
        st.sidebar.subheader("🧭 Jenis Bisnis & Model")
        business_type = st.sidebar.selectbox("Jenis bisnis:", list(PRESETS.keys()))
        preset = PRESETS[business_type]
        st.sidebar.caption(preset["catatan"])
        selected_models = st.sidebar.multiselect(
            "Model yang dibandingkan:",
            [m for m in MODEL_FUNCS if m not in BASELINES],
            default=preset["models"],
            key=f"models_{business_type}",
            help="Naive & Seasonal Naive selalu ikut sebagai pembanding. Ensemble dibuat otomatis."
        )
        if not selected_models:
            st.sidebar.warning("Pilih minimal 1 model; saat ini hanya baseline yang dijalankan.")
        final_model_choice = st.sidebar.selectbox(
            "Model hasil akhir:",
            [AUTO_LABEL] + selected_models + [ENSEMBLE_MEAN, ENSEMBLE_MEDIAN],
        )

        # ── Link ke Inventory Dashboard ──────────────────────
        st.sidebar.markdown("---")
        st.sidebar.subheader("🔗 Link ke Inventory")
        inventory_products = get_inventory_products()
        if inventory_products:
            selected_product_label = st.sidebar.selectbox(
                "Pilih barang yang di-forecast:",
                ["(Tidak disync)"] + list(inventory_products.keys()),
                help="Pilih barang agar hasil forecast otomatis tersimpan ke Inventory Dashboard"
            )
        else:
            selected_product_label = "(Tidak disync)"
            st.sidebar.caption("Tabel inventory belum tersedia.")
        
        with st.sidebar.expander("⚡ Advanced Settings"):
            st.markdown("**🧠 ANN**")
            hidden1_size = st.selectbox("Hidden Layer 1:", [4, 6, 8], index=1)
            hidden2_size = st.selectbox("Hidden Layer 2:", [4, 6], index=0)
            learning_rate = st.selectbox("Learning Rate:", [0.01, 0.05], index=1)
            epochs = st.selectbox("Epochs:", [5000, 10000], index=1)

            st.markdown("---")
            st.markdown("**📉 SARIMA**")
            sarima_seasonal_period = st.selectbox(
                "Periode Musiman (m):", [12, 4, 7], index=0,
                help="12=bulanan/tahunan, 4=kuartalan, 7=mingguan/harian"
            )
            sarima_trend_label = st.selectbox(
                "Komponen Trend:",
                ["Otomatis (tanpa trend eksplisit)", "Konstan (c)", "Linear (t)", "Konstan + Linear (ct)"],
                index=0,
                help="Trend deterministik tambahan di luar differencing (p,d,q)."
            )
            sarima_trend_map = {
                "Otomatis (tanpa trend eksplisit)": None,
                "Konstan (c)": "c",
                "Linear (t)": "t",
                "Konstan + Linear (ct)": "ct",
            }
            sarima_trend = sarima_trend_map[sarima_trend_label]
            sarima_ci = st.slider("Confidence Interval SARIMA (%):", 80, 99, 95) / 100

            st.markdown("---")
            st.markdown("**🔮 Prophet**")
            prophet_freq_label = st.selectbox(
                "Frekuensi Data:", ["Bulanan (MS)", "Mingguan (W)", "Harian (D)", "Kuartalan (Q)"], index=0
            )
            prophet_freq_map = {
                "Bulanan (MS)": "MS", "Mingguan (W)": "W", "Harian (D)": "D", "Kuartalan (Q)": "Q",
            }
            prophet_freq = prophet_freq_map[prophet_freq_label]
            prophet_seasonality_mode = st.selectbox(
                "Mode Musiman:", ["additive", "multiplicative"],
                index=0 if preset["prophet_mode"] == "additive" else 1,
                help="Additive: efek musiman besarnya konstan. Multiplicative: efek musiman "
                     "proporsional terhadap besar demand (cocok kalau makin besar demand, "
                     "makin besar juga fluktuasi musimannya)."
            )
            prophet_changepoint_scale = st.slider(
                "Fleksibilitas Trend:", 0.01, 0.50, 0.05, step=0.01,
                help="Semakin besar, model semakin sensitif mengikuti perubahan tren mendadak "
                     "(risiko overfit kalau terlalu besar)."
            )
            prophet_ci = st.slider("Confidence Interval Prophet (%):", 80, 99, 95) / 100
            prophet_use_holidays = st.checkbox(
                "Aktifkan Hari Libur Nasional Indonesia", value=preset["holidays"],
                help="Menambahkan efek hari libur nasional Indonesia (lebaran, natal, dll) ke model Prophet."
            )
            prophet_country_holidays = "ID" if prophet_use_holidays else None

            st.markdown("---")
            st.markdown("**🧪 Validasi (Walk-Forward)**")
            bt_h = st.slider(
                "Horizon uji (langkah ke depan):", 1, 6, 3,
                help="Samakan dengan lead time pengadaan. Contoh: lead time 2 bulan → 2-3."
            )
            bt_origins = st.slider(
                "Jumlah titik uji:", 3, 12, 6,
                help="Makin banyak makin stabil, tetapi makin lama dan memakai data latih lebih pendek."
            )
            _n_for_start = len(demand) if demand is not None else 12
            _default_start = (pd.Timestamp.today().to_period("M").to_timestamp()
                              - pd.DateOffset(months=_n_for_start)).date()
            data_start = st.date_input(
                "Bulan pertama data (untuk Prophet & hari libur):", value=_default_start,
                help="Dipakai agar efek hari libur nasional jatuh pada bulan yang benar."
            )

        model_ctx = {
            "m": sarima_seasonal_period, "window": window_size,
            "freq": prophet_freq, "start_date": str(data_start),
            "prophet_mode": prophet_seasonality_mode,
            "prophet_changepoint": prophet_changepoint_scale,
            "prophet_holidays": prophet_country_holidays,
            "ann_hidden1": hidden1_size, "ann_hidden2": hidden2_size,
            "ann_lr": learning_rate, "ann_epochs": min(int(epochs), 5000), "ann_seeds": 3,
        }
        
        start_button = st.sidebar.button("🚀 Mulai Forecasting", type="primary", use_container_width=True)
        
        if demand is not None and len(demand) > 0:
            tab1, tab2, tab3, tab4 = st.tabs(["📈 Data & Visualisasi", "🤖 Model Training", "🔮 Hasil Forecasting", "📥 Download"])
            
            with tab1:
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("📊 Data Demand Historis")
                    df_display = pd.DataFrame({
                        'Bulan': range(1, len(demand) + 1),
                        'Demand': demand.astype(int)
                    })
                    st.dataframe(df_display, use_container_width=True, height=300)
                    
                    st.metric("Total Data Points", len(demand))
                    col_a, col_b, col_c = st.columns(3)
                    col_a.metric("Mean", f"{demand.mean():.0f}")
                    col_b.metric("Max", f"{demand.max():.0f}")
                    col_c.metric("Min", f"{demand.min():.0f}")
                
                with col2:
                    st.subheader("📉 Visualisasi Data")
                    fig, ax = plt.subplots(figsize=(10, 5))
                    ax.plot(range(len(demand)), demand, marker='o', linestyle='-', linewidth=2, markersize=6)
                    ax.set_xlabel('Bulan', fontsize=12)
                    ax.set_ylabel('Demand', fontsize=12)
                    ax.set_title('Data Demand Historis', fontsize=14, fontweight='bold')
                    ax.grid(True, alpha=0.3)
                    st.pyplot(fig)
            
            if start_button:
                with st.spinner('🔄 Sedang memproses data dan training model...'):
                    
                    demand_smooth = np.convolve(demand, np.ones(window_size)/window_size, mode='valid')
                    data_min, data_max = demand_smooth.min(), demand_smooth.max()
                    if data_max == data_min:
                        data_max = data_min + 1.0  # hindari pembagian nol
                    demand_norm = (demand_smooth - data_min) / (data_max - data_min)
                    
                    X = demand_norm[:-1].reshape(-1, 1)
                    y = demand_norm[1:].reshape(-1, 1)
                    
                    split_idx = int(len(X) * 0.8)
                    X_train, X_test = X[:split_idx], X[split_idx:]
                    y_train, y_test = y[:split_idx], y[split_idx:]
                    
                    with tab2:
                        st.subheader("🤖 Proses Training ANN Dasar (data ter-smoothing)")
                        progress_bar = st.progress(0)
                        status_text = st.empty()
                        
                        nn = NeuralNetwork(X_train.shape[1], hidden1_size, hidden2_size, 1, learning_rate)
                        
                        for epoch in range(epochs):
                            output = nn.forward(X_train)
                            nn.backward(X_train, y_train, output)
                            
                            if epoch % (epochs // 10) == 0:
                                progress_bar.progress((epoch + 1) / epochs)
                                status_text.text(f"Training... Epoch {epoch}/{epochs}")
                        
                        progress_bar.progress(1.0)
                        status_text.text("✅ Training selesai!")
                        
                        y_pred_test = nn.forward(X_test)
                        mse_test = np.mean((y_test - y_pred_test)**2)
                        # WAPE pada skala asli demand (aman untuk nilai 0)
                        _scale = data_max - data_min
                        mape_test = wape(y_test * _scale + data_min, y_pred_test * _scale + data_min)
                        
                        st.success("✅ Model berhasil ditraining!")
                        
                        col1, col2, col3, col4 = st.columns(4)
                        col1.metric("Architecture", f"1-{hidden1_size}-{hidden2_size}-1")
                        col2.metric("Learning Rate", learning_rate)
                        col3.metric("MSE (Test)", f"{mse_test:.6f}")
                        col4.metric("WAPE (Test)", f"{mape_test:.2f}%")
                        
                        st.subheader("📊 Evaluasi Model: Actual vs Predicted")
                        fig, ax = plt.subplots(figsize=(12, 5))
                        ax.plot(range(len(y_test)), y_test, 'o-', label='Actual', linewidth=2)
                        ax.plot(range(len(y_test)), y_pred_test, 's-', label='Predicted', linewidth=2)
                        ax.set_xlabel('Data Point', fontsize=12)
                        ax.set_ylabel('Normalized Value', fontsize=12)
                        ax.set_title('Model Performance on Test Data', fontsize=14, fontweight='bold')
                        ax.legend(fontsize=12)
                        ax.grid(True, alpha=0.3)
                        st.pyplot(fig)
                        plt.close(fig)
                    
                    with tab3:
                        st.subheader("🔮 Hasil Forecasting")
                        
                        last_input_norm = demand_norm[-1].reshape(1, 1)
                        hasil_forecast = forecast_future(
                            model=nn,
                            last_known_input=last_input_norm,
                            steps=jumlah_bulan_forecast,
                            data_min=data_min,
                            data_max=data_max
                        )
                        
                        from sarima_forecaster import run_sarima_comparison
                        from prophet_forecaster import run_prophet_comparison

                        try:
                            cmp = run_model_comparison(
                                demand        = demand,
                                h_forecast    = jumlah_bulan_forecast,
                                model_names   = selected_models,
                                ctx           = model_ctx,
                                h_bt          = bt_h,
                                max_origins   = bt_origins,
                                final_choice  = final_model_choice,
                            )
                            final_forecast   = np.asarray(cmp["final_forecast"], float)
                            final_model_name = cmp["final_model"]
                            final_wape       = float(cmp["final_wape"])
                        except Exception as e:
                            st.error(f"Perbandingan model gagal: {e}. Memakai ANN dasar sebagai cadangan.")
                            final_forecast   = np.asarray(hasil_forecast, float)
                            final_model_name = "ANN (dasar)"
                            final_wape       = float(mape_test)

                        run_sarima_comparison(
                            demand_data     = demand,
                            ann_forecast    = final_forecast,
                            ann_mape        = final_wape,
                            n_forecast      = jumlah_bulan_forecast,
                            seasonal_period = sarima_seasonal_period,
                            trend           = sarima_trend,
                            ci_width        = sarima_ci,
                            ref_label       = final_model_name,
                            show_scorecard  = False,
                        )

                        run_prophet_comparison(
                            demand_data               = demand,
                            ann_forecast              = final_forecast,
                            ann_mape                  = final_wape,
                            n_forecast                = jumlah_bulan_forecast,
                            freq                      = prophet_freq,
                            seasonality_mode          = prophet_seasonality_mode,
                            changepoint_prior_scale   = prophet_changepoint_scale,
                            interval_width            = prophet_ci,
                            country_holidays          = prophet_country_holidays,
                            ref_label                 = final_model_name,
                            show_scorecard            = False,
                            start_date                = str(data_start),
                        )
                        
                        df_forecast = pd.DataFrame({
                            'Bulan': [f"+{i+1}" for i in range(jumlah_bulan_forecast)],
                            'Prediksi Demand': [int(round(val)) for val in final_forecast]
                        })
                        
                        forecast_params = {
                            'window_size': window_size,
                            'hidden1': hidden1_size,
                            'hidden2': hidden2_size,
                            'learning_rate': learning_rate,
                            'epochs': epochs,
                            'mse': float(mse_test),
                            'mape': float(final_wape),
                            'metric_name': 'WAPE backtest',
                            'best_model': final_model_name
                        }
                        
                        if save_forecast_to_db(st.session_state.current_user, df_forecast.to_dict(), forecast_params):
                            st.success("💾 Hasil forecast telah disimpan ke PostgreSQL database!")

                        # ── Sync ke Inventory Dashboard ──────────────────
                        if selected_product_label != "(Tidak disync)" and inventory_products:
                            selected_sku  = inventory_products[selected_product_label]
                            selected_name = selected_product_label.split(" (")[0]
                            ok = save_forecast_to_inventory(
                                sku          = selected_sku,
                                product_name = selected_name,
                                predictions  = list(final_forecast),
                                mape         = float(final_wape),
                                window_size  = int(window_size),
                            )
                            if ok:
                                st.info(
                                    f"🔗 Forecast **{selected_name}** tersimpan ke Inventory! "
                                    "Buka **Inventory Dashboard → Sync Forecast** untuk update demand."
                                )
                        
                        col1, col2 = st.columns([1, 2])
                        
                        with col1:
                            st.dataframe(df_forecast, use_container_width=True, height=400)
                            
                            st.markdown("**📊 Statistik Forecast:**")
                            st.metric("Rata-rata", f"{final_forecast.mean():.0f}")
                            st.metric("Maksimum", f"{final_forecast.max():.0f}")
                            st.metric("Minimum", f"{final_forecast.min():.0f}")
                        
                        with col2:
                            fig, ax = plt.subplots(figsize=(12, 6))
                            ax.plot(range(len(demand)), demand,
                                   'o-', label='Data Historis', linewidth=2, markersize=6)
                            ax.plot(range(len(demand), len(demand) + jumlah_bulan_forecast),
                                   final_forecast, 's--',
                                   label=f'Forecast {jumlah_bulan_forecast} Bulan ({final_model_name})',
                                   linewidth=2, markersize=6, color='red')
                            ax.axvline(x=len(demand)-0.5, color='gray', linestyle=':',
                                      linewidth=2, alpha=0.7, label='Batas Historis')
                            ax.set_xlabel('Periode', fontsize=12)
                            ax.set_ylabel('Demand', fontsize=12)
                            ax.set_title('Peramalan Demand PPIC', fontsize=14, fontweight='bold')
                            ax.legend(fontsize=11)
                            ax.grid(True, alpha=0.3)
                            st.pyplot(fig)
                            plt.close(fig)
                    
                    with tab4:
                        st.subheader("📥 Download Hasil")
                        
                        csv_buffer = io.StringIO()
                        df_forecast.to_csv(csv_buffer, index=False)
                        csv_str = csv_buffer.getvalue()
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.download_button(
                                label="📄 Download Hasil Forecast (CSV)",
                                data=csv_str,
                                file_name=f"forecast_{st.session_state.current_user}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                                mime="text/csv",
                                use_container_width=True
                            )
                        
                        with col2:
                            report = f"""LAPORAN FORECASTING PPIC

User: {st.session_state.current_user}
Tanggal: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

Parameter Model:
- Architecture: 1-{hidden1_size}-{hidden2_size}-1
- Learning Rate: {learning_rate}
- Epochs: {epochs}
- Window Size: {window_size}

Model Terpilih: {final_model_name}
- WAPE (backtest walk-forward): {final_wape:.2f}%

ANN Dasar (data ter-smoothing):
- MSE (Test): {mse_test:.6f}
- WAPE (Test): {mape_test:.2f}%

Hasil Forecasting {jumlah_bulan_forecast} Bulan:
{df_forecast.to_string()}

Statistik Forecast:
- Rata-rata: {final_forecast.mean():.0f}
- Maksimum: {final_forecast.max():.0f}
- Minimum: {final_forecast.min():.0f}
"""
                            
                            st.download_button(
                                label="📋 Download Report Lengkap (TXT)",
                                data=report,
                                file_name=f"report_{st.session_state.current_user}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                                mime="text/plain",
                                use_container_width=True
                            )
        
        else:
            st.info("👈 Silakan input data demand melalui sidebar untuk memulai forecasting")
    
    elif page == "📜 History":
        st.header("📜 History Forecasting")
        
        history = get_user_history_db(st.session_state.current_user)
        
        if len(history) == 0:
            st.info("Belum ada history forecasting. Mulai forecasting untuk menyimpan history!")
        else:
            st.success(f"📊 Total {len(history)} forecasting telah dilakukan")
            
            for idx, entry in enumerate(history):
                with st.expander(f"🔍 Forecast #{idx + 1} - {entry['timestamp']}"):
                    col1, col2 = st.columns([2, 1])
                    
                    with col1:
                        st.subheader("Hasil Prediksi")
                        df_hist = pd.DataFrame(entry['forecast_data'])
                        st.dataframe(df_hist, use_container_width=True)
                    
                    with col2:
                        st.subheader("Parameter Model")
                        params = entry['params']
                        st.write(f"**Window Size:** {params['window_size']}")
                        st.write(f"**Architecture:** 1-{params['hidden1']}-{params['hidden2']}-1")
                        st.write(f"**Learning Rate:** {params['learning_rate']}")
                        st.write(f"**Epochs:** {params['epochs']}")
                        st.write(f"**MSE:** {params['mse']:.6f}")
                        st.write(f"**{params.get('metric_name', 'MAPE')}:** {params['mape']:.2f}%")
                        if params.get('best_model'):
                            st.write(f"**Model:** {params['best_model']}")
                    
                    csv_buffer = io.StringIO()
                    df_hist.to_csv(csv_buffer, index=False)
                    st.download_button(
                        label="📥 Download Hasil Ini (CSV)",
                        data=csv_buffer.getvalue(),
                        file_name=f"history_{entry['id']}_{entry['timestamp'].replace(' ', '_').replace(':', '-')}.csv",
                        mime="text/csv",
                        key=f"download_{entry['id']}"
                    )
    
    elif page == "👤 Profile":
        st.header("👤 Profile User")
        
        user_info = get_user_info_db(st.session_state.current_user)
        stats = get_user_stats_db(st.session_state.current_user)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Informasi Akun")
            st.write(f"**Username:** {st.session_state.current_user}")
            st.write(f"**Email:** {user_info['email']}")
            st.write(f"**Member Since:** {user_info['created_at']}")
            st.write(f"**Total Forecasts:** {stats['total_forecasts']}")
        
        with col2:
            st.subheader("Statistik Penggunaan")
            st.metric("Total Forecasting", stats['total_forecasts'])
            st.metric("Last Activity", stats['last_activity'])
        
        st.markdown("---")
        
        st.subheader("⚙️ Pengaturan")
        col_a, col_b = st.columns(2)
        
        with col_a:
            if st.button("🗑️ Hapus Semua History", type="secondary", use_container_width=True):
                if delete_user_history_db(st.session_state.current_user):
                    st.success("History berhasil dihapus!")
                    st.rerun()
                else:
                    st.error("Gagal menghapus history!")
        
        with col_b:
            st.info("💾 Data tersimpan permanen di PostgreSQL")

st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'> Forecasting System | PROJECT 1</div>",
    unsafe_allow_html=True
)
