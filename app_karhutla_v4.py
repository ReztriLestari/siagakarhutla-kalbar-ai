import io
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import altair as alt
import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st

# ==============================================================================
# KONFIGURASI HALAMAN & DATA REFERENSI WILAYAH KALIMANTAN BARAT
# ==============================================================================
st.set_page_config(
    page_title="SiagaKarhutla AI — Kalimantan Barat",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded"
)

WILAYAH_KALBAR = {
    "Kab. Kubu Raya": (-0.5, 109.5, "Lahan gambut pesisir & delta Kapuas (rawan tinggi)"),
    "Kab. Ketapang": (-2.0, 110.5, "Gambut luas & perkebunan selatan (hotspot historis tertinggi)"),
    "Kab. Sintang": (0.0, 111.5, "Lahan gambut pedalaman & kawasan hutan"),
    "Kab. Kayong Utara": (-1.0, 110.0, "Gambut pesisir & penyangga Taman Nasional Gunung Palung"),
    "Kab. Sambas": (1.5, 109.5, "Pesisir utara & lahan gambut pertanian"),
    "Kota Pontianak": (0.0, 109.5, "Lahan gambut perkotaan & pinggiran"),
    "Kota Singkawang": (1.0, 109.0, "Pesisir barat & perbukitan"),
    "Kab. Mempawah": (0.5, 109.0, "Lahan gambut pesisir barat"),
    "Kab. Bengkayang": (1.0, 109.5, "Perbatasan & hutan dataran rendah"),
    "Kab. Landak": (0.5, 110.0, "Perkebunan & dataran tengah"),
    "Kab. Sanggau": (0.0, 110.5, "Lembah Sungai Kapuas & perkebunan"),
    "Kab. Sekadau": (0.0, 111.0, "Dataran aluvial & perbukitan"),
    "Kab. Melawi": (-0.5, 111.5, "Hutan hujan tropis & perbukitan selatan"),
    "Kab. Kapuas Hulu": (1.0, 112.5, "Taman Nasional Danau Sentarum & lahan rawa"),
}

NAMA_BULAN = {
    1: "Januari", 2: "Februari", 3: "Maret", 4: "April",
    5: "Mei", 6: "Juni", 7: "Juli", 8: "Agustus",
    9: "September", 10: "Oktober", 11: "November", 12: "Desember"
}

LABEL_FITUR = {
    "BULAN": "Faktor Musiman (Bulan)",
    "PRECTOTCORR": "Curah Hujan Harian (mm)",
    "RAIN_14D": "Akumulasi Hujan 14 Hari (mm)",
    "RAIN_7D": "Akumulasi Hujan 7 Hari (mm)",
    "RH_7D_MEAN": "Rata-rata Kelembapan 7 Hari (%)",
    "TMAX_7D_MEAN": "Rata-rata Suhu Maks 7 Hari (°C)",
    "RH2M": "Kelembapan Relatif Harian (%)",
    "T2M_MAX": "Suhu Maksimum Harian (°C)",
    "T2M": "Suhu Rata-rata Harian (°C)",
    "WS2M": "Kecepatan Angin 2m (m/s)",
    "DRY_STREAK": "Hari Tanpa Hujan Berturut-turut",
    "grid_lat": "Koordinat Lintang (Latitude)",
    "grid_lon": "Koordinat Bujur (Longitude)"
}

MODEL_PATH = "model_rf_karhutla_v3_binary.joblib"
DATA_HIST_PATH = "data/dataset_karhutla_kalbar_final.csv"

# ==============================================================================
# FUNGSI PEMUATAN MODEL, REKAYASA FITUR & PENGAMBILAN DATA API
# ==============================================================================
@st.cache_resource
def load_model():
    artifact = joblib.load(MODEL_PATH)
    return artifact["model"], artifact["features"]

def hitung_fitur_rolling(df, grid_lat, grid_lon):
    """Menghitung akumulasi kekeringan 7 & 14 hari serta hari tanpa hujan berturut-turut."""
    df = df.copy()
    df["BULAN"] = pd.to_datetime(df["tanggal"]).dt.month
    df["RAIN_7D"] = df["PRECTOTCORR"].rolling(7, min_periods=1).sum()
    df["RAIN_14D"] = df["PRECTOTCORR"].rolling(14, min_periods=1).sum()
    df["RH_7D_MEAN"] = df["RH2M"].rolling(7, min_periods=1).mean()
    df["TMAX_7D_MEAN"] = df["T2M_MAX"].rolling(7, min_periods=1).mean()

    kering = (df["PRECTOTCORR"] < 1.0).astype(int)
    df["DRY_STREAK"] = kering.groupby((kering == 0).cumsum()).cumsum()
    df["grid_lat"] = grid_lat
    df["grid_lon"] = grid_lon
    return df

@st.cache_data(ttl=1800)
def fetch_open_meteo_otomatis(lat, lon):
    """Mengambil 14 hari cuaca ke belakang + prakiraan 7 hari ke depan dari Open-Meteo."""
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": (
            "temperature_2m_mean,temperature_2m_max,"
            "relative_humidity_2m_mean,precipitation_sum,wind_speed_10m_mean"
        ),
        "wind_speed_unit": "ms",
        "timezone": "Asia/Pontianak",
        "past_days": 14,
        "forecast_days": 7
    }
    resp = requests.get(url, params=params, timeout=20)
    resp.raise_for_status()
    daily = resp.json()["daily"]

    df = pd.DataFrame({
        "tanggal": daily["time"],
        "T2M": daily["temperature_2m_mean"],
        "T2M_MAX": daily["temperature_2m_max"],
        "RH2M": daily["relative_humidity_2m_mean"],
        "PRECTOTCORR": daily["precipitation_sum"],
        # Konversi kecepatan angin 10m ke 2m (faktor profil angin FAO-56 = 0.748)
        "WS2M": np.array(daily["wind_speed_10m_mean"], dtype=float) * 0.748
    })
    df = hitung_fitur_rolling(df, lat, lon)
    return df.tail(7).reset_index(drop=True)

@st.cache_data(ttl=3600)
def fetch_nasa_power_terbaru(lat, lon):
    """Mengambil data observasi satelit NASA POWER 21 hari terakhir."""
    end_dt = datetime.now()
    start_dt = end_dt - timedelta(days=21)
    url = "https://power.larc.nasa.gov/api/temporal/daily/point"
    params = {
        "parameters": "PRECTOTCORR,T2M,T2M_MAX,RH2M,WS2M",
        "community": "AG",
        "longitude": lon,
        "latitude": lat,
        "start": start_dt.strftime("%Y%m%d"),
        "end": end_dt.strftime("%Y%m%d"),
        "format": "CSV"
    }
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()

    lines = resp.text.splitlines()
    header_idx = next(i for i, line in enumerate(lines) if line.startswith("YEAR,"))
    df = pd.read_csv(io.StringIO("\n".join(lines[header_idx:])))
    df.replace(-999.0, np.nan, inplace=True)
    df.dropna(subset=["PRECTOTCORR", "T2M", "T2M_MAX", "RH2M", "WS2M"], inplace=True)

    df["tanggal"] = pd.to_datetime(
        df["YEAR"].astype(int).astype(str) + df["DOY"].astype(int).astype(str).str.zfill(3),
        format="%Y%j"
    ).dt.strftime("%Y-%m-%d")

    df = hitung_fitur_rolling(df, lat, lon)
    return df.tail(7).reset_index(drop=True)

@st.cache_data(ttl=1800)
def scan_seluruh_kalbar(_model, fitur_list):
    """Mengambil prediksi risiko hari ini secara paralel untuk 14 Kabupaten/Kota Kalbar."""
    def proses_satu_wilayah(item):
        nama_wilayah, (lat, lon, deskripsi) = item
        df_w = fetch_open_meteo_otomatis(lat, lon)
        hari_ini = df_w.iloc[[0]]
        prob = float(_model.predict_proba(hari_ini[fitur_list])[0, 1])
        return {
            "Kabupaten/Kota": nama_wilayah,
            "lat": lat,
            "lon": lon,
            "Karakteristik Lahan": deskripsi,
            "Tanggal": hari_ini["tanggal"].values[0],
            "Suhu Maks (°C)": round(float(hari_ini["T2M_MAX"].values[0]), 1),
            "Kelembapan (%)": round(float(hari_ini["RH2M"].values[0]), 1),
            "Hujan Hari Ini (mm)": round(float(hari_ini["PRECTOTCORR"].values[0]), 1),
            "Hujan 7 Hari (mm)": round(float(hari_ini["RAIN_7D"].values[0]), 1),
            "Hari Kering": int(hari_ini["DRY_STREAK"].values[0]),
            "Probabilitas (%)": round(prob * 100, 1),
            "Status Zona": klasifikasi_zona(prob),
            "warna_peta": "#16A34A" if prob < 0.35 else ("#EAB308" if prob < 0.60 else "#DC2626")
        }

    with ThreadPoolExecutor(max_workers=7) as executor:
        hasil = list(executor.map(proses_satu_wilayah, WILAYAH_KALBAR.items()))

    df_hasil = pd.DataFrame(hasil).sort_values("Probabilitas (%)", ascending=False).reset_index(drop=True)
    return df_hasil

@st.cache_data
def load_historical_data():
    if not os.path.exists(DATA_HIST_PATH):
        return None
    df = pd.read_csv(DATA_HIST_PATH)
    df = df.sort_values(["grid_lat", "grid_lon", "acq_date"]).reset_index(drop=True)
    df["BULAN"] = pd.to_datetime(df["acq_date"]).dt.month

    grp = df.groupby(["grid_lat", "grid_lon"])
    df["RAIN_7D"] = grp["PRECTOTCORR"].transform(lambda s: s.rolling(7, min_periods=1).sum())
    df["RAIN_14D"] = grp["PRECTOTCORR"].transform(lambda s: s.rolling(14, min_periods=1).sum())
    df["RH_7D_MEAN"] = grp["RH2M"].transform(lambda s: s.rolling(7, min_periods=1).mean())
    df["TMAX_7D_MEAN"] = grp["T2M_MAX"].transform(lambda s: s.rolling(7, min_periods=1).mean())

    def hitung_hari_kering(rain_series):
        kering = (rain_series < 1.0).astype(int)
        return kering.groupby((kering == 0).cumsum()).cumsum()

    df["DRY_STREAK"] = grp["PRECTOTCORR"].transform(hitung_hari_kering)
    return df

def klasifikasi_zona(prob):
    if prob < 0.35:
        return "🟢 Zona Hijau (Rendah)"
    elif prob < 0.60:
        return "🟡 Zona Kuning (Waspada)"
    else:
        return "🔴 Zona Merah (Siaga Darurat)"

def tampilkan_kartu_hasil(wilayah, tanggal_str, prob_waspada, row_fitur):
    if prob_waspada < 0.35:
        st.success(f"### 🟢 ZONA HIJAU: RISIKO RENDAH — Probabilitas {prob_waspada*100:.1f}%")
        st.info(
            f"**Rekomendasi Operasional ({wilayah} | {tanggal_str}):** Kondisi cuaca dan kelembapan "
            "permukaan lahan terpantau aman. Lanjutkan pemantauan rutin harian satelit NASA FIRMS."
        )
    elif prob_waspada < 0.60:
        st.warning(f"### 🟡 ZONA KUNING: RISIKO SEDANG / WASPADA — Probabilitas {prob_waspada*100:.1f}%")
        st.info(
            f"**Rekomendasi Operasional ({wilayah} | {tanggal_str}):** Potensi kemunculan titik panas mulai meningkat. "
            "Tingkatkan patroli terpadu desa rawan karhutla dan sosialisasi pencegahan pembakaran lahan."
        )
    else:
        st.error(f"### 🔴 ZONA MERAH: RISIKO TINGGI / SIAGA DARURAT — Probabilitas {prob_waspada*100:.1f}%")
        st.info(
            f"**Rekomendasi Operasional ({wilayah} | {tanggal_str}):** Melampaui ambang batas siaga (≥ 60%). "
            "Aktifkan posko darurat BPBD/Manggala Agni, lakukan pembasahan lahan gambut, dan siagakan sekat bakar."
        )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Suhu Maksimum", f"{row_fitur['T2M_MAX']:.1f} °C")
    m2.metric("Kelembapan", f"{row_fitur['RH2M']:.1f} %")
    m3.metric("Hujan Hari Ini", f"{row_fitur['PRECTOTCORR']:.1f} mm")
    m4.metric("Akumulasi 7 / 14 Hari", f"{row_fitur['RAIN_7D']:.1f} / {row_fitur['RAIN_14D']:.1f} mm")
    m5.metric("Hari Tanpa Hujan", f"{int(row_fitur['DRY_STREAK'])} hari")

# ==============================================================================
# INISIALISASI MODEL & SIDEBAR INFORMASI
# ==============================================================================
if not os.path.exists(MODEL_PATH):
    st.error(f"File model '{MODEL_PATH}' tidak ditemukan. Pastikan Anda menjalankan aplikasi dari folder D:\\karhutla\\.")
    st.stop()

model, fitur_lengkap = load_model()
df_hist = load_historical_data()

with st.sidebar:
    st.image("D:\karhutla\logo karhutla.png", width=64)
    st.title("SiagaKarhutla AI")
    st.caption("Sistem Peringatan Dini Kebakaran Hutan & Lahan Kalimantan Barat")

    st.markdown("---")
    st.markdown("**Status Komponen Sistem**")
    st.success("Model RF V3: Aktif (13 Fitur)")
    if df_hist is not None:
        st.success(f"Data Historis: {len(df_hist):,} baris")
    else:
        st.warning("Data Historis CSV tidak ditemukan")

    st.markdown("---")
    st.markdown("**Legenda Ambang Batas AI**")
    st.markdown(
        "- 🟢 **Hijau (< 35%):** Kondisi Aman\n"
        "- 🟡 **Kuning (35% – 59,9%):** Waspada\n"
        "- 🔴 **Merah (≥ 60%):** Siaga Darurat"
    )

    st.markdown("---")
    st.markdown("**Performa Validasi (Uji 2026)**")
    st.write("• **ROC-AUC:** `0,9296`")
    st.write("• **Akurasi (T=0,60):** `83,97%`")
    st.write("• **Recall Waspada:** `90,50%`")
    st.write("• **Precision Aman:** `99,00%`")
    st.caption("Proyek Kecerdasan Buatan — Universitas Muhammadiyah Pontianak")

# ==============================================================================
# HEADER UTAMA & NAVIGASI TAB
# ==============================================================================
st.title("🔥 SiagaKarhutla AI — Sistem Prediksi Risiko Karhutla Kalimantan Barat")
st.markdown(
    "Pemodelan Prediktif Berbasis **Random Forest (V3)** dengan Integrasi Data Titik Panas **NASA FIRMS (MODIS)** "
    "dan Parameter Meteorologi **NASA POWER & Open-Meteo**"
)

tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 Prediksi Real-Time & Prakiraan 7 Hari",
    "🗺️ Pemantauan 14 Kab/Kota Kalbar",
    "🛰️ Validasi Historis (2023–2026)",
    "📊 Analisis Model & Etika AI"
])

# ==============================================================================
# TAB 1: PREDIKSI REAL-TIME & PRAKIRAAN 7 HARI PER WILAYAH
# ==============================================================================
with tab1:
    col_kiri, col_kanan = st.columns([1, 1.65], gap="large")

    with col_kiri:
        st.subheader("⚙️ Konfigurasi Wilayah & Sumber")
        wilayah = st.selectbox("Pilih Kabupaten/Kota:", list(WILAYAH_KALBAR.keys()))
        grid_lat, grid_lon, deskripsi_lahan = WILAYAH_KALBAR[wilayah]

        st.info(
            f"**Koordinat Grid:** `Lat {grid_lat}°`, `Lon {grid_lon}°`\n\n"
            f"**Karakteristik Lahan:** {deskripsi_lahan}"
        )

        mode_sumber = st.radio(
            "Pilih Mode Pengambilan Data:",
            [
                "🌐 Otomatis Real-Time & Prakiraan 7 Hari (Open-Meteo)",
                "🛰️ Otomatis Observasi Satelit Terbaru (NASA POWER)",
                "🎛️ Simulasi Manual (Cadangan Offline)"
            ]
        )

        if st.button("🔄 Muat Ulang Data API Terbaru", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

    with col_kanan:
        st.subheader("🤖 Hasil Analisis Risiko Karhutla")

        # MODE 1: OTOMATIS OPEN-METEO
        if mode_sumber.startswith("🌐"):
            try:
                with st.spinner(f"Menarik data cuaca 14 hari terakhir & prakiraan 7 hari untuk {wilayah}..."):
                    df_live = fetch_open_meteo_otomatis(grid_lat, grid_lon)

                probs = model.predict_proba(df_live[fitur_lengkap])[:, 1]
                df_live["Probabilitas (%)"] = np.round(probs * 100, 1)
                df_live["Status Zona"] = [klasifikasi_zona(p) for p in probs]

                hari_ini = df_live.iloc[0]
                tampilkan_kartu_hasil(wilayah, f"Hari Ini ({hari_ini['tanggal']})", probs[0], hari_ini)

                st.markdown("#### 📈 Tren Probabilitas Risiko & Curah Hujan (7 Hari ke Depan)")
                c_graf1, c_graf2 = st.columns(2)
                with c_graf1:
                    st.caption("Probabilitas Risiko Karhutla (%)")
                    st.bar_chart(df_live.set_index("tanggal")[["Probabilitas (%)"]], color="#EA580C")
                with c_graf2:
                    st.caption("Prakiraan Curah Hujan Harian (mm)")
                    st.bar_chart(df_live.set_index("tanggal")[["PRECTOTCORR"]], color="#0284C7")

                with st.expander("📋 Lihat Tabel Rincian Parameter Cuaca & Unduh Laporan", expanded=True):
                    tabel_tampil = df_live[[
                        "tanggal", "T2M_MAX", "RH2M", "PRECTOTCORR",
                        "RAIN_7D", "RAIN_14D", "DRY_STREAK",
                        "Probabilitas (%)", "Status Zona"
                    ]].rename(columns={
                        "tanggal": "Tanggal",
                        "T2M_MAX": "Suhu Maks (°C)",
                        "RH2M": "Kelembapan (%)",
                        "PRECTOTCORR": "Hujan (mm)",
                        "RAIN_7D": "Hujan 7H (mm)",
                        "RAIN_14D": "Hujan 14H (mm)",
                        "DRY_STREAK": "Hari Kering"
                    })
                    st.dataframe(tabel_tampil, use_container_width=True, hide_index=True)

                    csv_bytes = tabel_tampil.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label=f"⬇️ Unduh Laporan Prakiraan 7 Hari ({wilayah}) — CSV",
                        data=csv_bytes,
                        file_name=f"prediksi_karhutla_{wilayah.lower().replace(' ', '_')}.csv",
                        mime="text/csv"
                    )
            except Exception as e:
                st.error(f"Gagal terhubung ke API Open-Meteo ({e}). Gunakan Mode Simulasi Manual sebagai cadangan.")

        # MODE 2: OTOMATIS NASA POWER
        elif mode_sumber.startswith("🛰️"):
            try:
                with st.spinner(f"Menarik data satelit NASA POWER terbaru untuk {wilayah}..."):
                    df_nasa = fetch_nasa_power_terbaru(grid_lat, grid_lon)

                probs = model.predict_proba(df_nasa[fitur_lengkap])[:, 1]
                df_nasa["Probabilitas (%)"] = np.round(probs * 100, 1)
                df_nasa["Status Zona"] = [klasifikasi_zona(p) for p in probs]

                terbaru = df_nasa.iloc[-1]
                st.caption("Catatan: Data meteorologi satelit NASA POWER memiliki jeda kalibrasi ±2–3 hari dari waktu nyata.")
                tampilkan_kartu_hasil(wilayah, f"Observasi Terakhir ({terbaru['tanggal']})", probs[-1], terbaru)

                st.dataframe(
                    df_nasa[[
                        "tanggal", "T2M_MAX", "RH2M", "PRECTOTCORR",
                        "RAIN_7D", "RAIN_14D", "DRY_STREAK",
                        "Probabilitas (%)", "Status Zona"
                    ]],
                    use_container_width=True,
                    hide_index=True
                )
            except Exception as e:
                st.error(f"Gagal terhubung ke server NASA POWER ({e}). Silakan beralih ke Mode Open-Meteo atau Manual.")

        # MODE 3: SIMULASI MANUAL DENGAN PRESET SKENARIO CEPAT
        else:
            st.caption("Pilih skenario cepat untuk pengujian instan atau atur slider secara manual:")
            p1, p2 = st.columns(2)
            if p1.button("🔥 Isi Skenario Kemarau Ekstrem (Agustus)", use_container_width=True):
                st.session_state["preset"] = "kering"
            if p2.button("🌧️ Isi Skenario Musim Hujan (Desember)", use_container_width=True):
                st.session_state["preset"] = "basah"

            preset = st.session_state.get("preset", "kering")
            def_bulan = 7 if preset == "kering" else 11
            def_tmax = 35.2 if preset == "kering" else 29.8
            def_tavg = 29.0 if preset == "kering" else 25.8
            def_rh = 58.0 if preset == "kering" else 88.0
            def_ws = 3.6 if preset == "kering" else 1.8
            def_rain = 0.0 if preset == "kering" else 24.0
            def_r7 = 1.5 if preset == "kering" else 82.0
            def_r14 = 4.0 if preset == "kering" else 155.0
            def_dry = 14 if preset == "kering" else 0

            bulan = st.selectbox("Bulan Prakiraan:", list(NAMA_BULAN.keys()), index=def_bulan, format_func=lambda b: f"{b} - {NAMA_BULAN[b]}")
            c1, c2 = st.columns(2)
            with c1:
                t2m_max = st.slider("Suhu Maksimum (°C)", 26.0, 38.0, def_tmax, 0.1)
                t2m = st.slider("Suhu Rata-rata (°C)", 23.0, 33.0, def_tavg, 0.1)
                rh2m = st.slider("Kelembapan Relatif (%)", 35.0, 100.0, def_rh, 0.5)
                ws2m = st.slider("Kecepatan Angin (m/s)", 0.5, 8.0, def_ws, 0.1)
            with c2:
                rain_today = st.slider("Curah Hujan Hari Ini (mm)", 0.0, 50.0, def_rain, 0.5)
                rain_7d = st.slider("Akumulasi Hujan 7 Hari (mm)", 0.0, 150.0, def_r7, 0.5)
                rain_14d = st.slider("Akumulasi Hujan 14 Hari (mm)", 0.0, 250.0, def_r14, 1.0)
                dry_streak = st.slider("Hari Tanpa Hujan", 0, 30, def_dry, 1)

            row_manual = pd.Series({
                "PRECTOTCORR": rain_today, "T2M": t2m, "T2M_MAX": t2m_max,
                "RH2M": rh2m, "WS2M": ws2m, "RAIN_7D": rain_7d, "RAIN_14D": rain_14d,
                "RH_7D_MEAN": max(35.0, rh2m - 2.0) if dry_streak >= 5 else rh2m,
                "TMAX_7D_MEAN": t2m_max - 0.3, "DRY_STREAK": dry_streak,
                "grid_lat": grid_lat, "grid_lon": grid_lon, "BULAN": bulan
            })
            prob_manual = model.predict_proba(pd.DataFrame([row_manual])[fitur_lengkap])[0, 1]
            tampilkan_kartu_hasil(wilayah, f"Simulasi ({NAMA_BULAN[bulan]})", prob_manual, row_manual)

# ==============================================================================
# TAB 2: PEMANTAUAN SERENTAK 14 KABUPATEN/KOTA KALIMANTAN BARAT
# ==============================================================================
with tab2:
    st.subheader("🗺️ Peta Zonasi & Peringkat Risiko Hari Ini — Seluruh Kalimantan Barat")
    st.markdown("Memindai kondisi meteorologi real-time di **14 Kabupaten/Kota** Kalimantan Barat secara serentak.")

    try:
        with st.spinner("Memindai cuaca & menghitung risiko di 14 Kabupaten/Kota Kalimantan Barat..."):
            df_kalbar = scan_seluruh_kalbar(model, fitur_lengkap)

        jml_merah = int((df_kalbar["Probabilitas (%)"] >= 60.0).sum())
        jml_kuning = int(((df_kalbar["Probabilitas (%)"] >= 35.0) & (df_kalbar["Probabilitas (%)"] < 60.0)).sum())
        jml_hijau = int((df_kalbar["Probabilitas (%)"] < 35.0).sum())
        wilayah_tertinggi = df_kalbar.iloc[0]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("🔴 Zona Merah (Siaga)", f"{jml_merah} wilayah")
        k2.metric("🟡 Zona Kuning (Waspada)", f"{jml_kuning} wilayah")
        k3.metric("🟢 Zona Hijau (Aman)", f"{jml_hijau} wilayah")
        k4.metric("Risiko Tertinggi Hari Ini", f"{wilayah_tertinggi['Kabupaten/Kota']} ({wilayah_tertinggi['Probabilitas (%)']}%)")

        col_peta, col_tabel = st.columns([1.05, 1.35], gap="large")
        with col_peta:
            st.markdown("**Sebaran Spasial Titik Pusat Kabupaten/Kota**")
            try:
                st.map(df_kalbar, latitude="lat", longitude="lon", color="warna_peta", size=1000, zoom=5)
            except Exception:
                st.scatter_chart(df_kalbar, x="lon", y="lat", color="Status Zona", size=150)

        with col_tabel:
            st.markdown("**Peringkat Tingkat Kerawanan Wilayah Hari Ini**")
            kolom_ringkas = [
                "Kabupaten/Kota", "Suhu Maks (°C)", "Kelembapan (%)",
                "Hujan 7 Hari (mm)", "Hari Kering", "Probabilitas (%)", "Status Zona"
            ]
            st.dataframe(df_kalbar[kolom_ringkas], use_container_width=True, hide_index=True)

            st.download_button(
                label="⬇️ Unduh Rekapitulasi 14 Kabupaten/Kota Kalbar (CSV)",
                data=df_kalbar.drop(columns=["warna_peta"]).to_csv(index=False).encode("utf-8"),
                file_name=f"monitoring_kalbar_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv"
            )
    except Exception as e:
        st.warning(f"Pemindaian serentak membutuhkan koneksi internet ke Open-Meteo ({e}).")

# ==============================================================================
# TAB 3: VALIDASI HISTORIS DATA SATELIT NYATA (2023 - 2026)
# ==============================================================================
import altair as alt

def cari_wilayah_terdekat(lat, lon):
    """Mencocokkan koordinat grid 0,5 derajat ke Kabupaten/Kota Kalbar terdekat."""
    terdekat = min(
        WILAYAH_KALBAR.items(),
        key=lambda item: (item[1][0] - lat) ** 2 + (item[1][1] - lon) ** 2
    )
    return terdekat[0]

with tab3:
    st.subheader("🛰️ Validasi Model pada Dataset Historis Kalimantan Barat (2023–2026)")

    if df_hist is None:
        st.warning(
            f"File `{DATA_HIST_PATH}` tidak ditemukan di direktori lokal. "
            "Letakkan file CSV gabungan di folder `data/` untuk mengaktifkan fitur validasi historis."
        )
    else:
        tgl_min = pd.to_datetime(df_hist["acq_date"].min()).date()
        tgl_max = pd.to_datetime(df_hist["acq_date"].max()).date()
        default_tgl = datetime(2026, 9, 14).date()
        if not (tgl_min <= default_tgl <= tgl_max):
            default_tgl = tgl_max

        tgl_obj = st.date_input(
            "Pilih Tanggal Kejadian (Kalender 2023–2026):",
            value=default_tgl,
            min_value=tgl_min,
            max_value=tgl_max,
            help="Klik kolom tanggal untuk membuka kalender (rentang 1 Jan 2023 – 30 Nov 2026)."
        )
        tgl_pilih = tgl_obj.strftime("%Y-%m-%d")
        df_tgl = df_hist[df_hist["acq_date"] == tgl_pilih].copy()

        if df_tgl.empty:
            st.warning(f"Data untuk tanggal {tgl_pilih} tidak tersedia di dataset.")
        else:
            total_grid = len(df_tgl)
            prob_tgl = model.predict_proba(df_tgl[fitur_lengkap])[:, 1]

            df_tgl["Wilayah Terdekat"] = [
                cari_wilayah_terdekat(la, lo) for la, lo in zip(df_tgl["grid_lat"], df_tgl["grid_lon"])
            ]
            df_tgl["Probabilitas (%)"] = np.round(prob_tgl * 100, 1)
            df_tgl["Zona Peringatan AI"] = [klasifikasi_zona(p) for p in prob_tgl]
            df_tgl["Aktual NASA FIRMS"] = np.where(
                df_tgl["hotspot_count"] >= 1, "Aktif (≥ 1 Hotspot)", "Aman (0 Hotspot)"
            )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Titik Panas Aktual", f"{int(df_tgl['hotspot_count'].sum())} titik")
            m2.metric("Grid Aktif (FIRMS)", f"{int((df_tgl['hotspot_count'] >= 1).sum())} / {total_grid} grid")
            m3.metric("Grid Waspada/Siaga (AI)", f"{int((prob_tgl >= 0.35).sum())} / {total_grid} grid")
            m4.metric("Rata-rata Hujan Kalbar", f"{df_tgl['PRECTOTCORR'].mean():.2f} mm")

            st.markdown("**Peta Grid 0,5° — Perbandingan Zonasi AI pada Tanggal Terpilih**")

            domain_zona = [
                "🔴 Zona Merah (Siaga Darurat)",
                "🟡 Zona Kuning (Waspada)",
                "🟢 Zona Hijau (Rendah)"
            ]
            range_warna = ["#DC2626", "#EAB308", "#16A34A"]

            peta_grid = (
                alt.Chart(df_tgl)
                .mark_square(size=350, opacity=0.9, stroke="#FFFFFF", strokeWidth=1)
                .encode(
                    x=alt.X(
                        "grid_lon:Q",
                        title="Bujur (Longitude °BT)",
                        scale=alt.Scale(domain=[108.5, 114.5])
                    ),
                    y=alt.Y(
                        "grid_lat:Q",
                        title="Lintang (Latitude °LU/LS)",
                        scale=alt.Scale(domain=[-3.5, 2.5])
                    ),
                    color=alt.Color(
                        "Zona Peringatan AI:N",
                        scale=alt.Scale(domain=domain_zona, range=range_warna),
                        legend=alt.Legend(title="Zona Peringatan AI", orient="bottom")
                    ),
                    tooltip=[
                        alt.Tooltip("Wilayah Terdekat:N", title="Wilayah Terdekat"),
                        alt.Tooltip("grid_lat:Q", title="Lintang (°)"),
                        alt.Tooltip("grid_lon:Q", title="Bujur (°)"),
                        alt.Tooltip("PRECTOTCORR:Q", title="Hujan Hari Ini (mm)"),
                        alt.Tooltip("DRY_STREAK:Q", title="Hari Tanpa Hujan"),
                        alt.Tooltip("hotspot_count:Q", title="Titik Panas Aktual"),
                        alt.Tooltip("Probabilitas (%):Q", title="Probabilitas AI (%)"),
                        alt.Tooltip("Zona Peringatan AI:N", title="Status Zonasi")
                    ]
                )
                .properties(height=420)
            )
            st.altair_chart(peta_grid, use_container_width=True)

            with st.expander(f"📋 Lihat Rincian {total_grid} Grid Koordinat pada Tanggal {tgl_pilih}"):
                df_tampil_grid = df_tgl[[
                    "Wilayah Terdekat", "grid_lat", "grid_lon", "PRECTOTCORR",
                    "RAIN_7D", "RH2M", "DRY_STREAK", "hotspot_count",
                    "Aktual NASA FIRMS", "Probabilitas (%)", "Zona Peringatan AI"
                ]].sort_values("Probabilitas (%)", ascending=False)
                st.dataframe(df_tampil_grid, use_container_width=True, hide_index=True)

        st.markdown("#### 📅 Tren Bulanan Kemunculan Titik Panas di Kalimantan Barat (2023–2026)")
        tren_bulanan = (
            df_hist.assign(Tahun_Bulan=df_hist["acq_date"].str.slice(0, 7))
            .groupby("Tahun_Bulan")["hotspot_count"]
            .sum()
        )
        st.line_chart(tren_bulanan, color="#DC2626")
# ==============================================================================
# TAB 4: ANALISIS MODEL, PERBANDINGAN EKSPERIMEN & ETIKA AI
# ==============================================================================
with tab4:
    st.subheader("📊 Evaluasi Eksperimen Model Random Forest (Data Uji Tahun 2026)")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Skor ROC-AUC", "0,9296")
    c2.metric("Akurasi (Threshold 0,60)", "83,97%")
    c3.metric("Recall Kelas Waspada", "90,50%")
    c4.metric("Precision Kelas Aman", "99,00%")

    st.markdown("#### 1. Perbandingan Tiga Iterasi Eksperimen Model")
    df_eksperimen = pd.DataFrame([
        {
            "Iterasi Model": "Model V1 (Baseline 3 Kelas)",
            "Konfigurasi Fitur & Target": "Cuaca harian 1 hari tanpa penyeimbangan data",
            "Akurasi Uji 2026": "86,11%",
            "Recall Kelas Aktif / Waspada": "29% (Sedang) / 2% (Tinggi)",
            "ROC-AUC": "—"
        },
        {
            "Iterasi Model": "Model V2 (3 Kelas + Rolling)",
            "Konfigurasi Fitur & Target": "Indeks kekeringan 7–14 hari + class_weight balanced",
            "Akurasi Uji 2026": "77,63%",
            "Recall Kelas Aktif / Waspada": "83% (Sedang) / 12% (Tinggi)",
            "ROC-AUC": "—"
        },
        {
            "Iterasi Model": "Model V3 (Champion Biner, T=0,50)",
            "Konfigurasi Fitur & Target": "2 Kelas (Aman vs Waspada) + indeks kekeringan 7–14 hari",
            "Akurasi Uji 2026": "80,74%",
            "Recall Kelas Aktif / Waspada": "92,28% (2.283 / 2.474 kasus)",
            "ROC-AUC": "0,9296"
        },
        {
            "Iterasi Model": "Model V3 (Champion Biner, T=0,60)",
            "Konfigurasi Fitur & Target": "2 Kelas + optimal threshold 0,60 (tekan false alarm 17,9%)",
            "Akurasi Uji 2026": "83,97%",
            "Recall Kelas Aktif / Waspada": "90,50% (2.239 / 2.474 kasus)",
            "ROC-AUC": "0,9296"
        }
    ])
    st.dataframe(df_eksperimen, use_container_width=True, hide_index=True)

    st.markdown("#### 2. Tingkat Kontribusi Variabel Cuaca (Feature Importance)")
    fi_df = pd.DataFrame({
        "Parameter": [LABEL_FITUR.get(f, f) for f in fitur_lengkap],
        "Kontribusi (%)": np.round(model.feature_importances_ * 100, 2)
    }).sort_values("Kontribusi (%)", ascending=False).set_index("Parameter")
    st.bar_chart(fi_df, color="#EA580C")

    st.markdown("#### 3. Tata Kelola Etika AI & Keterbatasan Sistem")
    st.warning(
        "**Prinsip Human-in-the-Loop & Keterbatasan Teknis:**\n"
        "1. **Keterbatasan Sensor Satelit:** Dataset latih berasal dari sensor MODIS (resolusi spasial 1 km) yang "
        "dapat mengalami hambatan deteksi apabila tertutup awan tebal atau asap pekat.\n"
        "2. **Titik Panas ≠ Bukti Pelanggaran Hukum:** Deteksi anomali termal satelit dapat berasal dari aktivitas "
        "industri legal atau pembakaran terkendali. Hasil prediksi AI berfungsi sebagai **sistem peringatan dini** "
        "dan wajib diverifikasi di lapangan oleh petugas BPBD maupun Manggala Agni sebelum penetapan status darurat."
    )