import streamlit as st
import numpy as np
import pandas as pd
import joblib
import time

# --- Konfigurasi Halaman Dasar (Layout Wide) ---
st.set_page_config(page_title="Simulator Risiko Mesin", page_icon="⚙️", layout="wide")

# --- 1. Memuat Model dan Scaler ---
@st.cache_resource
def load_model_and_scaler():
    try:
        loaded_model = joblib.load('model_risiko_v1.joblib')
        loaded_scaler = joblib.load('scaler_risiko_v1.joblib')
        return loaded_model, loaded_scaler
    except FileNotFoundError:
        st.error("❌ File model atau scaler tidak ditemukan. Pastikan file .joblib sudah ada di direktori.")
        return None, None

model, scaler = load_model_and_scaler()

# --- 2. Fungsi Etika Data (Anonymization) ---
def clean_sensitive_data(df_input):
    """Menghapus data PII sebelum masuk ke model prediksi."""
    cols_to_remove = ['Nama_Operator', 'NIK_Petugas']
    df_cleaned = df_input.drop(columns=[c for c in cols_to_remove if c in df_input.columns])
    return df_cleaned

# --- 3. Sidebar Informasi ---
with st.sidebar:
    st.header("ℹ️ Tentang Sistem")
    st.write("Aplikasi ini adalah **Simulator Risiko Kegagalan Mesin** yang ditenagai oleh _Machine Learning_.")
    st.write("Sistem mendeteksi anomali pada suhu dan getaran mesin secara _real-time_ untuk mencegah kerusakan.")
    st.markdown("---")
    st.write("🛠️ **Versi Model:** 1.0 (Linear Regression)")
    st.write("🟢 **Status Deployment:** Aktif")

# --- 4. Header Utama ---
st.title("⚙️ Dashboard Cerdas: Risiko Mesin")
st.markdown("Pantau tingkat risiko kegagalan mesin produksi secara _real-time_.")
st.divider()

# --- 5. Tata Letak (Layout) Terbagi 2 Kolom ---
col1, col2 = st.columns([1, 1.2]) # Kolom kanan sedikit lebih lebar

# --- PANEL KIRI: INPUT ---
with col1:
    st.subheader("📝 Panel Input Sensor")
    with st.form("input_sensor"):
        st.info("Masukkan metrik operasional mesin saat ini.")
        nama_operator = st.text_input("Nama Operator", placeholder="Contoh: Budi Santoso")
        
        # Menggunakan kolom di dalam form agar lebih ringkas
        c1, c2 = st.columns(2)
        with c1:
            suhu_input = st.number_input("Suhu Mesin (°C)", min_value=0.0, max_value=200.0, value=85.0, step=1.0)
        with c2:
            getaran_input = st.number_input("Level Getaran", min_value=0.0, max_value=50.0, value=7.0, step=0.1)
        
        st.markdown("*(Catatan Etika: Nama operator akan otomatis dianonimkan oleh sistem)*")
        
        # Tombol submit memenuhi lebar kolom
        submit_button = st.form_submit_button(label="🚀 Mulai Analisis Risiko", use_container_width=True)

# --- PANEL KANAN: OUTPUT & ANALISIS ---
with col2:
    st.subheader("📊 Hasil Analisis Model")
    
    if submit_button:
        if model is not None and scaler is not None:
            # Simulasi proses komputasi agar UI terasa lebih interaktif
            with st.spinner("Memproses data sensor dan menjalankan model AI..."):
                time.sleep(1) 
            
            # 1. Cek Monitoring Drift Sederhana
            if suhu_input > 120 or suhu_input < 10:
                st.warning("⚠️ **Data Drift Terdeteksi:** Suhu input berada di luar profil data pelatihan (baseline).")
            
            # 2. Menyiapkan data mentah
            raw_input = pd.DataFrame({
                'Nama_Operator': [nama_operator],
                'Suhu': [suhu_input],
                'Getaran': [getaran_input]
            })
            
            # 3. Proses Anonymization
            final_input = clean_sensitive_data(raw_input)
            
            # 4. Transformasi dan Prediksi
            data_baru = np.array(final_input)
            data_baru_scaled = scaler.transform(data_baru)
            hasil_simulasi = model.predict(data_baru_scaled)
            skor = hasil_simulasi[0]
            
            # 5. Interpretasi Hasil Berbasis Rule
            st.success("✅ Simulasi berhasil diselesaikan!")
            
            if skor < 30:
                status = "Aman (Rendah)"
                keterangan = "Mesin beroperasi normal. Lanjutkan pemantauan rutin."
                st_color = st.info
            elif 30 <= skor < 70:
                status = "Waspada (Menengah)"
                keterangan = "Mesin menunjukkan tanda-tanda stres. Jadwalkan inspeksi dalam waktu dekat."
                st_color = st.warning
            else:
                status = "Kritis (Tinggi)"
                keterangan = "Risiko kegagalan fatal! Segera hentikan operasi dan lakukan perbaikan."
                st_color = st.error

            # 6. Tampilan Metrik Angka Utama
            metrik_col1, metrik_col2 = st.columns(2)
            with metrik_col1:
                st.metric(label="Skor Risiko (Skala Prediksi)", value=f"{skor:.2f}")
            with metrik_col2:
                st.metric(label="Status Operasional", value=status)
            
            # 7. Visualisasi Bar Limit (Dibatasi maksimal 100 agar UI tidak rusak)
            progress_val = min(max(int(skor), 0), 100) 
            st.progress(progress_val, text=f"Indikator Bahaya: {progress_val}%")
            
            # 8. Pesan Tindakan
            st_color(f"**TINDAKAN:** {keterangan}")
            
            # 9. Bukti Implementasi Etika Data (Bisa di-klik)
            with st.expander("🔍 Lihat Bukti Proses Anonimisasi (Etika Data)"):
                st.write("**Data Awal (Memuat PII):**")
                st.dataframe(raw_input)
                st.write("**Data Akhir (Setelah PII Dibuang):**")
                st.dataframe(final_input)
                st.caption("Model ML hanya memproses data numerik sensor, memastikan privasi pengguna terjaga.")

    else:
        # Tampilan kosong (default) sebelum tombol ditekan
        st.info("Menunggu input data. Silakan isi form di sebelah kiri lalu klik tombol analisis.")