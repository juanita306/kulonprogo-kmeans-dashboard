import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy.spatial import ConvexHull
import numpy as np

# =========================================================
# PAGE CONFIG 
# =========================================================
st.set_page_config(
    page_title="Dashboard Potensi Wilayah - Kulon Progo",
    page_icon="🗺️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# CUSTOM CSS 
# =========================================================
st.markdown("""
<style>
/* Latar Belakang Utama (Abu-abu sangat muda) */
.stApp, [data-testid="stAppViewContainer"] {
    background-color: #F4F7F6 !important;
    color: #333333 !important;
}
[data-testid="stHeader"] { background-color: #F4F7F6 !important; }

/* Sidebar (Biru Tosca Gelap) */
section[data-testid="stSidebar"] {
    background-color: #2F5C7A !important;
}
section[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

/* Kustomisasi Metrik / Widget Box (Mint, Kuning, Merah Pastel) */
.widget-box {
    padding: 20px;
    border-radius: 8px;
    box-shadow: 0 4px 6px rgba(0,0,0,0.05);
    margin-bottom: 15px;
    font-family: sans-serif;
}
.bg-mint { background-color: #88C9B3; color: white; }
.bg-yellow { background-color: #F0DE72; color: #333; }
.bg-red { background-color: #E37B7D; color: white; }
.bg-white { background-color: #FFFFFF; border: 1px solid #E0E0E0; }

.widget-title { font-size: 14px; font-weight: 600; opacity: 0.9; text-transform: uppercase; letter-spacing: 1px; }
.widget-value { font-size: 32px; font-weight: 800; margin: 5px 0; }
.widget-sub { font-size: 12px; opacity: 0.8; }

/* Container Grafik Putih */
.chart-container {
    background-color: #FFFFFF;
    border-radius: 8px;
    padding: 15px;
    box-shadow: 0 4px 6px rgba(0,0,0,0.05);
    border: 1px solid #EFEFEF;
    height: 100%;
}
.section-title { font-size: 18px; font-weight: 700; color: #2F5C7A; margin-bottom: 10px; border-bottom: 2px solid #F4F7F6; padding-bottom: 5px;}
</style>
""", unsafe_allow_html=True)

# =========================================================
# LOAD DATA & PREPROCESSING
# =========================================================
@st.cache_data
def load_data():
    df = pd.read_csv('hasil_klaster_pkl.csv')
    df['Klaster'] = (df['Klaster'].astype(int) + 1).astype(str)
    df['Klaster'] = pd.Categorical(df['Klaster'], categories=['1', '2', '3'], ordered=True)
    return df

@st.cache_data
def load_geojson():
    with open('Kabupaten Kulon Progo-KECAMATAN.geojson', 'r') as f:
        return json.load(f)

df = load_data()
geojson_data = load_geojson()

WARNA_KLASTER = {
    '1': '#88C9B3', 
    '2': '#F0DE72', 
    '3': '#E37B7D'  
}

# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:
    st.title("K-Means Analytics")
    st.markdown("Kabupaten Kulon Progo", unsafe_allow_html=True)
    st.markdown("---")
    
    # Filter Interaktif
    klaster_pilihan = st.multiselect(
        "🔎 Filter Klaster:",
        options=sorted(df['Klaster'].unique()),
        default=sorted(df['Klaster'].unique())
    )
    
df_filtered = df[df['Klaster'].isin(klaster_pilihan)]

# =========================================================
# HEADER & KPI WIDGETS (BARIS 1)
# =========================================================
st.markdown("""
<h2 style='color:#2F5C7A; margin-bottom:0px;'>
Dashboard Analisis Karakteristik Kapanewon Kabupaten Kulon Progo
</h2>

<p style='font-size:22px; color:#777; margin-top:0px;'>
Implementasi Algoritma K-Means Clustering <br>
Data BPS Kabupaten Kulon Progo Tahun 2025
</p>
""", unsafe_allow_html=True)

# Metrik 
tot_wilayah = len(df_filtered)
avg_kepadatan = int(df_filtered['Kepadatan.Penduduk'].mean()) if not df_filtered.empty else 0
tot_faskes = int(df_filtered['Fasilitas.Kesehatan'].sum())
tot_faspend = int(df_filtered['Fasilitas.Pendidikan'].sum())
tot_koperasi = int(df_filtered['Koperasi.Aktif'].sum())

# Layout 5 Kolom 
col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.markdown(f"""
    <div class="widget-box bg-mint">
        <div class="widget-title">Kapanewon</div>
        <div class="widget-value">{tot_wilayah}</div>
        <div class="widget-sub">Wilayah Terpilih</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="widget-box bg-mint" style="opacity: 0.85;">
        <div class="widget-title">Kepadatan</div>
        <div class="widget-value">{avg_kepadatan}</div>
        <div class="widget-sub">Rata-rata (Jiwa/km²)</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="widget-box bg-yellow">
        <div class="widget-title">Faskes</div>
        <div class="widget-value">{tot_faskes}</div>
        <div class="widget-sub">Total Fasilitas Kesehatan</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class="widget-box bg-yellow" style="opacity: 0.85;">
        <div class="widget-title">Pendidikan</div>
        <div class="widget-value">{tot_faspend}</div>
        <div class="widget-sub">Total Fasilitas Pendidikan</div>
    </div>
    """, unsafe_allow_html=True)

with col5:
    st.markdown(f"""
    <div class="widget-box bg-red">
        <div class="widget-title">Koperasi</div>
        <div class="widget-value">{tot_koperasi}</div>
        <div class="widget-sub">Unit Aktif Beroperasi</div>
    </div>
    """, unsafe_allow_html=True)

# =========================================================
# BARIS 2: RADAR CHART, DONUT CHART, HEATMAP 
# =========================================================
st.markdown("<br>", unsafe_allow_html=True)
col_pca, col_donut, col_heat = st.columns([1.2, 1, 1.2]) 

# # 1. PCA CHART (Profil Klaster)
with col_pca:
    st.markdown('<div class="chart-container"><div class="section-title">🕸️ Sebaran Karakteristik (PCA)</div>', unsafe_allow_html=True)
    
    df_pca = df.copy()
    var_cols = ['Kepadatan.Penduduk', 'Fasilitas.Kesehatan', 'Fasilitas.Pendidikan', 'Koperasi.Aktif']
    
    scaler_pca = StandardScaler()
    df_scaled = scaler_pca.fit_transform(df_pca[var_cols])
    
    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(df_scaled)
    
    df_pca['Dim1'] = pca_result[:, 0]
    df_pca['Dim2'] = pca_result[:, 1]
    
    df_pca_filtered = df_pca[df_pca['Klaster'].isin(klaster_pilihan)]
    
    fig_pca = go.Figure()
    urutan_warna = ['#88C9B3', '#F0DE72', '#E37B7D']
    
    for klaster in sorted(df_pca_filtered['Klaster'].unique()):
        df_k = df_pca_filtered[df_pca_filtered['Klaster'] == klaster]
        warna = WARNA_KLASTER.get(str(klaster), '#CCCCCC')

        # A. Scatter titik lokasi Kapanewon
        fig_pca.add_trace(go.Scatter(
            x=df_k['Dim1'], y=df_k['Dim2'],
            mode='markers+text', name=f'Klaster {klaster}',
            text=df_k['Kecamatan'], textposition='top center',
            marker=dict(color=warna, size=8),
            showlegend=False,
            textfont=dict(size=10) 
        ))
        
        # B. Convex Hull 
        if len(df_k) >= 3:
            points = df_k[['Dim1', 'Dim2']].values
            hull = ConvexHull(points)
            hull_points = np.append(points[hull.vertices], [points[hull.vertices[0]]], axis=0)
            
            fig_pca.add_trace(go.Scatter(
                x=hull_points[:, 0], y=hull_points[:, 1],
                mode='lines', fill='toself', fillcolor=warna,
                opacity=0.2, line=dict(color=warna, width=2),
                showlegend=False, hoverinfo='skip'
            ))
            
    fig_pca.update_layout(
        height=280, margin=dict(t=20, b=10, l=10, r=10),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False), 
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        plot_bgcolor='#FFFFFF'
    )
    
    st.plotly_chart(fig_pca, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# 2. DONUT CHART (Proporsi)
with col_donut:
    st.markdown('<div class="chart-container"><div class="section-title">🍩 Proporsi Wilayah</div>', unsafe_allow_html=True)
    
    fig_donut = px.pie(
        df_filtered, 
        names='Klaster', 
        hole=0.6,
        color='Klaster',
        color_discrete_map=WARNA_KLASTER  
    )
    
    fig_donut.update_layout(height=280, margin=dict(t=10, b=10, l=10, r=10), showlegend=False)
    fig_donut.add_annotation(text=f"{len(df_filtered)}", x=0.5, y=0.55, font_size=40, showarrow=False, font_color="#2F5C7A")
    fig_donut.add_annotation(text="Kapanewon", x=0.5, y=0.4, font_size=14, showarrow=False)
    
    st.plotly_chart(fig_donut, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# 3. HEATMAP KORELASI
with col_heat:
    st.markdown('<div class="chart-container"><div class="section-title">🌡️ Matriks Korelasi Variabel</div>', unsafe_allow_html=True)
    corr_matrix = df[['Kepadatan.Penduduk', 'Fasilitas.Kesehatan', 'Fasilitas.Pendidikan', 'Koperasi.Aktif']].corr()
    fig_heat = px.imshow(
        corr_matrix, 
        text_auto=".2f", 
        color_continuous_scale=["#E37B7D", "#FFFFFF", "#88C9B3"], 
        aspect="auto"
    )
    fig_heat.update_layout(height=280, margin=dict(t=20, b=20, l=10, r=10), coloraxis_showscale=False)
    st.plotly_chart(fig_heat, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# =========================================================
# BARIS 3: TABEL STATISTIK DESKRIPTIF & CENTROID
# =========================================================
st.markdown("<br>", unsafe_allow_html=True)
st.markdown('<div class="chart-container"><div class="section-title">📊 Ringkasan Statistik & Titik Pusat Klaster</div>', unsafe_allow_html=True)

col_stat, col_centroid = st.columns(2)

with col_stat:
    st.markdown("**Statistik Deskriptif Kapanewon:**")
    df_stat = df_filtered[['Kepadatan.Penduduk', 'Fasilitas.Kesehatan', 'Fasilitas.Pendidikan', 'Koperasi.Aktif']].describe().T
    st.dataframe(
        df_stat[['mean', 'min', 'max', 'std']].style.format("{:.2f}"), 
        use_container_width=True
    )

with col_centroid:
    st.markdown("**Nilai Pusat (Centroid) per Klaster:**")
    df_centroid = df_filtered.groupby('Klaster')[['Kepadatan.Penduduk', 'Fasilitas.Kesehatan', 'Fasilitas.Pendidikan', 'Koperasi.Aktif']].mean()
    st.dataframe(
        df_centroid.style.format("{:.2f}"), 
        use_container_width=True
    )

st.markdown('</div>', unsafe_allow_html=True)

# =========================================================
# BARIS 4: CHOROPLETH MAP 
# =========================================================
st.markdown("<br>", unsafe_allow_html=True)
st.markdown('<div class="chart-container"><div class="section-title">🗺️ Peta Pemetaan Potensi Wilayah Kapanewon</div>', unsafe_allow_html=True)

col_map, col_desc = st.columns([3, 1])

with col_map:
    fig_map = px.choropleth_mapbox(
        df_filtered,
        geojson=geojson_data,
        locations='Kecamatan',
        featureidkey='properties.kecamatan',
        color='Klaster',
        color_discrete_map=WARNA_KLASTER,
        category_orders={'Klaster': ['1', '2', '3']}, 
        mapbox_style="carto-positron",
        zoom=9.8,
        center={"lat": -7.82, "lon": 110.13}, 
        opacity=0.8,
        hover_name='Kecamatan',
        hover_data={'Klaster': True, 'Kepadatan.Penduduk': True, 'Fasilitas.Kesehatan': True, 'Fasilitas.Pendidikan': True}
    )
    
    fig_map.update_layout(
        margin={"r":0,"t":0,"l":0,"b":0},
        height=400,
        legend=dict(orientation="v", y=1, x=1.02, traceorder="normal") 
    )
    st.plotly_chart(fig_map, use_container_width=True)

with col_desc:
    st.markdown("""
    **Interpretasi Peta:**
    <br><br>
    """, unsafe_allow_html=True)
    
    # Loop 
    for klaster, warna in WARNA_KLASTER.items():
        if klaster == '1': label = "Prioritas Pembangunan"
        elif klaster == '2': label = "Wilayah Berkembang"
        else: label = "Pusat Kegiatan"
        
        st.markdown(f"""
        <div style='display:flex; align-items:center; margin-bottom:8px;'>
            <div style='width:15px; height:15px; background-color:{warna}; margin-right:10px; border-radius:3px;'></div>
            <b>Klaster {klaster}</b> ({label})
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("""
    <br>
    <i>Peta ini memetakan tipologi 12 Kapanewon di Kabupaten Kulon Progo berdasarkan pendekatan klasterisasi untuk evaluasi kebijakan pembangunan.</i>
    """, unsafe_allow_html=True)