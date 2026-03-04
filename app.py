import streamlit as st
import pandas as pd
import joblib
import os
import plotly.graph_objects as go
import plotly.express as px
import numpy as np

# --- 1. SAYFA VE TASARIM AYARLARI ---
st.set_page_config(
    page_title="AI Health Guard Pro", 
    page_icon="🛡️", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS ile Özel Tasarım (Karanlık Mod ve Kartlar)
st.markdown("""
<style>
    .stApp { background-color: #0E1117; }
    .metric-card {
        background-color: #262730;
        border: 1px solid #444;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        transition: transform 0.3s;
        margin-bottom: 20px;
    }
    .metric-card:hover { transform: scale(1.02); border-color: #00C9FF; box-shadow: 0 0 10px rgba(0,201,255,0.2); }
    h1, h2, h3 { color: #FAFAFA; }
    .stTabs [data-baseweb="tab-list"] { gap: 20px; }
    .stTabs [data-baseweb="tab"] { height: 50px; white-space: pre-wrap; background-color: #1E1E1E; border-radius: 5px; color: white; }
    .stTabs [data-baseweb="tab"][aria-selected="true"] { background-color: #00C9FF; color: black; }
</style>
""", unsafe_allow_html=True)

# --- 2. AYARLAR VE SÖZLÜKLER ---
MODELS_DIR = 'models/' if os.path.exists('models/') else '../models/'

# Tahmin Kısmı İçin (Tab 1)
DISEASES = {
    "kalp": "Kalp Krizi", "diyabet": "Diyabet", "inme": "İnme/Felç",
    "koah": "KOAH", "bobrek": "Böbrek", "depresyon": "Depresyon",
    "tansiyon": "Yüksek Tansiyon", "kolesterol": "Yüksek Kolesterol"
}

# Korelasyon Kısmı İçin (Tab 3 - Sadece elindeki 11 veriyi eşleştireceğiz)
CORRELATION_MAPPING = {
    "Kalp":       ["CVDINFR4", "CVDINFR3", "CVDINFR2"],     
    "Diyabet":    ["DIABETE4", "DIABETE3", "DIABETE2"],       
    "İnme":       ["CVDSTRK3", "CVDSTRK2"],   
    "KOAH":       ["CHCCOPD3", "CHCCOPD2", "CHCCOPD1", "CHCCOPD"],          
    "Böbrek":     ["CHCKDNY2", "CHCKDNY1"], 
    "Depresyon":  ["ADDEPEV3", "ADDEPEV2"],     
    "Tansiyon":   ["BPHIGH6", "BPHIGH4", "BPHIGH5", "_RFHYPE5", "_RFHYPE6"], 
    "Kolesterol": ["TOLDHI3", "TOLDHI2", "_RFCHOL3", "_RFCHOL2"] 
}

ALGO_OPTIONS = {
    "XGBoost (Ultra Performans)": "xgboost",
    "Random Forest": "rf",
    "Lojistik Regresyon": "logistic",
    "LightGBM": "lgbm"
}

# --- 3. BAŞLIK ---
st.title("🛡️ AI Health Guard: Kapsamlı Sağlık Analitik Paneli")
st.markdown("Yapay zeka modelleri, istatistiksel analizler ve **12 farklı sağlık kriteri** ile 360° sağlık taraması.")

# --- 4. SIDEBAR (KULLANICI GİRİŞLERİ) ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3004/3004458.png", width=100)
    st.header("⚙️ Kontrol Paneli")
    algo_label = st.selectbox("AI Motoru", list(ALGO_OPTIONS.keys()))
    algo_tag = ALGO_OPTIONS[algo_label]
    
    st.divider()
    
    with st.form("risk_form"):
        st.subheader("1. Biyometrik Veriler")
        age = st.selectbox("Yaş Grubu", [1,2,3,4,5,6,7,8,9,10,11,12,13], format_func=lambda x: f"{18 + (x-1)*5}-{24 + (x-1)*5}" if x < 13 else "80+")
        sex = st.radio("Cinsiyet", [1, 2], format_func=lambda x: "Erkek" if x==1 else "Kadın", horizontal=True)
        bmi = st.slider("BMI (Vücut Kitle İndeksi)", 10.0, 50.0, 25.0)
        
        st.subheader("2. Klinik Durum")
        health = st.selectbox("Genel Sağlık", [1,2,3,4,5], format_func=lambda x: ["Mükemmel","Çok İyi","İyi","Orta","Kötü"][x-1])
        diffwalk = st.radio("Yürüme Zorluğu?", [1, 2], format_func=lambda x: "Evet" if x==1 else "Hayır", horizontal=True)
        checkup = st.selectbox("Son Check-up", [1, 2, 3, 4, 8], format_func=lambda x: {1:"Son 1 yıl", 2:"1-2 yıl", 3:"2-5 yıl", 4:"5+ yıl", 8:"Hiç"}.get(x))
        
        st.subheader("3. Alışkanlıklar & Ruh Hali")
        col1, col2 = st.columns(2)
        with col1:
            smoker = st.radio("Sigara", [1, 2], format_func=lambda x: "Evet" if x==1 else "Hayır")
            alcohol = st.number_input("Alkol (Gün/Hafta)", 0, 30, 0)
        with col2:
            sport = st.radio("Spor", [1, 2], format_func=lambda x: "Evet" if x==1 else "Hayır")
            sleep = st.number_input("Uyku (Saat)", 1, 12, 7)
            
        phys_days = st.slider("Fiziksel Kötü Gün (Ayda)", 0, 30, 0)
        ment_days = st.slider("Ruhsal Kötü Gün (Ayda)", 0, 30, 0)

        st.markdown("---")
        submit_btn = st.form_submit_button("ANALİZİ BAŞLAT", type="primary")

# --- 5. ANALİZ MANTIĞI ---
if submit_btn:
    # Veriyi modele uygun hazırla
    input_data = pd.DataFrame({
        '_AGEG5YR': [age], 'SEXVAR': [sex], '_BMI5': [bmi * 100], 'GENHLTH': [health], 
        '_RFSMOK3': [smoker], '_TOTINDA': [sport], 'ALCDAY5': [alcohol], 'SLEPTIM1': [sleep],
        'DIFFWALK': [diffwalk], 'MENTHLTH': [ment_days], 'PHYSHLTH': [phys_days], 'CHECKUP1': [checkup]
    })
    
    # --- SEKMELER (TABS) ---
    tab1, tab2, tab3 = st.tabs(["📋 RİSK RAPORU", "📊 GÖRSEL ANALİZ", "📉 VERİ LABORATUVARI"])
    
    results = [] 

    # --- TAB 1: RİSK KARTLARI ---
    with tab1:
        st.subheader(f"Hastalık Risk Tahminleri ({algo_label})")
        cols = st.columns(4)
        
        for i, (disease_code, disease_name) in enumerate(DISEASES.items()):
            filename = f"model_{disease_code}_{algo_tag}.pkl"
            path = os.path.join(MODELS_DIR, filename)
            
            with cols[i % 4]:
                try:
                    # Model Yükleme
                    model = joblib.load(path)
                    
                    # Tahmin
                    if hasattr(model, "predict_proba"):
                        try:
                            prob = model.predict_proba(input_data)[0][1] * 100
                        except:
                            # Yedek plan: Sadece temel sütunları kullan
                            common_cols = ['_AGEG5YR', 'SEXVAR', '_BMI5', 'GENHLTH', '_RFSMOK3', '_TOTINDA', 'ALCDAY5', 'SLEPTIM1']
                            prob = model.predict_proba(input_data[common_cols])[0][1] * 100
                    else:
                        pred = model.predict(input_data)[0]
                        prob = 90.0 if pred == 1 else 10.0
                    
                    results.append({"Hastalık": disease_name, "Risk": prob})

                    # Renk Kodları
                    if prob > 50: color, status, icon = "#FF4B4B", "YÜKSEK", "🚨"
                    elif prob > 20: color, status, icon = "#FFA500", "ORTA", "⚠️"
                    else: color, status, icon = "#00C9FF", "DÜŞÜK", "✅"

                    st.markdown(f"""
                    <div class="metric-card" style="border-top: 5px solid {color};">
                        <h4 style="margin:0; color:#bbb; font-size:16px;">{disease_name}</h4>
                        <h1 style="color:{color}; margin: 10px 0; font-size:36px;">%{prob:.1f}</h1>
                        <p style="color:#eee; font-weight:bold; margin:0;">{icon} {status}</p>
                    </div>
                    """, unsafe_allow_html=True)
                except Exception as e:
                    st.error(f"{disease_name}: Model dosyası eksik.")

    # --- TAB 2: GRAFİKLER ---
    with tab2:
        if results:
            df_res = pd.DataFrame(results)
            col_radar, col_bar = st.columns([1, 1])

            with col_radar:
                st.markdown("#### 🕸️ Sağlık Profili Radarı")
                categories = df_res['Hastalık'].tolist()
                values = df_res['Risk'].tolist()
                categories.append(categories[0]) 
                values.append(values[0])

                fig_radar = go.Figure(data=go.Scatterpolar(
                    r=values, theta=categories, fill='toself', 
                    line_color='#00C9FF', fillcolor='rgba(0, 201, 255, 0.2)'
                ))
                fig_radar.update_layout(
                    polar=dict(radialaxis=dict(visible=True, range=[0, 100], gridcolor='#333'), bgcolor='rgba(0,0,0,0)'),
                    paper_bgcolor='rgba(0,0,0,0)', font=dict(color='white'), height=450, margin=dict(t=30, b=30)
                )
                st.plotly_chart(fig_radar, use_container_width=True)

            with col_bar:
                st.markdown("#### 📊 Risk Öncelik Sıralaması")
                df_res = df_res.sort_values('Risk', ascending=True)
                fig_bar = px.bar(df_res, x='Risk', y='Hastalık', orientation='h', text_auto='.1f',
                                 color='Risk', color_continuous_scale=['#00C9FF', '#FFA500', '#FF4B4B'])
                fig_bar.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', 
                                      font=dict(color='white'), height=450, xaxis=dict(range=[0,100]))
                st.plotly_chart(fig_bar, use_container_width=True)

    # --- TAB 3: VERİ LABORATUVARI (GÜNCELLENEN KISIM) ---
    with tab3:
        st.markdown("#### 🧬 Veri Seti Analizi (11 Kriter)")
        st.caption("2020-2024 yılları arasındaki gerçek hasta verilerinin korelasyon analizi.")
        
        # Dosya Yolunu Belirle (Önce küçük dosyayı ara)
        data_path = 'secili_ham_veriler.csv'
        if not os.path.exists(data_path): data_path = '../secili_ham_veriler.csv'
        if not os.path.exists(data_path): data_path = 'data/processed/cleaned_data.csv' # Yedek

        col_heat, col_pop = st.columns([2, 1]) # Grafik alanı daha geniş olsun

        # B. HEATMAP (11 Sütunlu Gerçek Veri)
        with col_heat:
            if os.path.exists(data_path):
                # Önbellekleme sayesinde her seferinde dosyayı tekrar okumaz, hızlı çalışır
                @st.cache_data(show_spinner=False)
                def load_real_correlation(path):
                    try:
                        df = pd.read_csv(path)
                        
                        # Analiz Tablosu Hazırla
                        analysis_df = pd.DataFrame()
                        
                        # CORRELATION_MAPPING'deki kodları elindeki 11 sütunla eşleştir
                        for label, codes in CORRELATION_MAPPING.items():
                            available_cols = [c for c in codes if c in df.columns]
                            
                            if available_cols:
                                # DÖNÜŞÜM: 1->1, 2->0 (BRFSS standardı)
                                # 7 (Bilmiyorum), 9 (Red) -> NaN
                                temp_data = df[available_cols].replace({2:0, 7:None, 9:None})
                                
                                # Eğer birden fazla yıl varsa (örn: Hem 2020 hem 2021), herhangi birinde 1 ise 1 al.
                                analysis_df[label] = temp_data.max(axis=1)
                        
                        return analysis_df.corr()
                    except:
                        return None

                corr_matrix = load_real_correlation(data_path)

                if corr_matrix is not None:
                    fig_corr = px.imshow(
                        corr_matrix, 
                        text_auto=".2f",
                        color_continuous_scale='RdBu_r', # Kırmızı (Pozitif), Mavi (Negatif)
                        zmin=-1, zmax=1,
                        aspect="auto"
                    )
                    fig_corr.update_layout(
                        title="Hastalıklar Arası İlişki Matrisi",
                        paper_bgcolor='rgba(0,0,0,0)', 
                        plot_bgcolor='rgba(0,0,0,0)',
                        font=dict(color='white'),
                        height=500
                    )
                    st.plotly_chart(fig_corr, use_container_width=True)
                else:
                    st.warning("Veri okunamadı veya korelasyon hesaplanamadı.")
            else:
                st.error("⚠️ 'secili_ham_veriler.csv' dosyası bulunamadı!")
                st.info("Lütfen az önceki kodu çalıştırıp dosyayı oluşturun.")

        # C. TOPLUM KIYASLAMASI (Örnek)
        with col_pop:
            st.markdown("#### 👥 Toplum Ortalaması")
            categories_comp = ['BMI', 'Uyku', 'Fiz. Kötü Gün']
            user_vals = [bmi, sleep, phys_days]
            avg_vals = [28.0, 7.0, 3.5]
            
            fig_comp = go.Figure()
            fig_comp.add_trace(go.Bar(x=categories_comp, y=user_vals, name='Siz', marker_color='#00C9FF'))
            fig_comp.add_trace(go.Bar(x=categories_comp, y=avg_vals, name='Ortalama', marker_color='#555'))
            
            fig_comp.update_layout(barmode='group', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', 
                                   font=dict(color='white'), height=400, legend=dict(orientation="h", y=1.1))
            st.plotly_chart(fig_comp, use_container_width=True)

else:
    st.info("👈 Analizi başlatmak için sol menüden bilgilerinizi girip butona basın.")
    st.markdown("""
    <div style="text-align: center; padding: 50px; opacity: 0.5;">
        <h1>🛡️ AI HEALTH GUARD</h1>
        <p>Verilerinizi girin, yapay zeka sağlığınızı analiz etsin.</p>
    </div>
    """, unsafe_allow_html=True)