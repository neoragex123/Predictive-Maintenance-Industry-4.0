import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from pathlib import Path
import datetime

# Configuration de la page
st.set_page_config(page_title="Supervision PRONOSTIA", page_icon="🏭", layout="wide")

# Chemins — résolution dynamique (fonctionne sur toute machine)
# dashboard/app.py est dans <projet_root>/dashboard/, donc on remonte d'un niveau
PROJECT_PATH = Path(__file__).resolve().parent.parent
METRICS_PATH = PROJECT_PATH / 'outputs' / 'metrics'
MODELS_PATH  = PROJECT_PATH / 'models'
PROCESSED_PATH = PROJECT_PATH / 'data' / 'processed'

@st.cache_data
def load_data_and_model():
    try:
        df = pd.read_csv(os.path.join(PROCESSED_PATH, 'dataset_learning.csv'))
        model = joblib.load(os.path.join(MODELS_PATH, 'best_model_v3_lgbm_rul_percent.pkl'))
        features = joblib.load(os.path.join(MODELS_PATH, 'features_v3.pkl'))
        return df, model, features
    except Exception as e:
        st.error(f"Erreur de chargement : {e}")
        return None, None, None

df_raw, model, features = load_data_and_model()

if df_raw is None:
    st.stop()

# --- Fonctions Utilitaires ---
def get_status(rul):
    if rul > 0.6: return "🟢 Normal"
    elif rul > 0.2: return "🟠 Dégradation"
    else: return "🔴 Critique"

def compute_rolling(b_df):
    """Calcul des features rolling alignées avec le modèle NB06 (sans leakage)."""
    b1 = b_df.sort_values('time_index').copy()
    window = 15
    # Features rolling — identiques au NB06 (add_rolling_clean)
    key = ['h_rms','v_rms','h_kurtosis','h_crest_factor','h_energy',
           'v_kurtosis','h_peak_to_peak','temp_mean','temp_max']
    for f in key:
        if f in b1.columns:
            b1[f'{f}_rmean'] = b1[f].rolling(window, min_periods=1).mean()
            b1[f'{f}_rstd']  = b1[f].rolling(window, min_periods=1).std().fillna(0)
            b1[f'{f}_diff1'] = b1[f].diff(1).fillna(0)
            b1[f'{f}_diff5'] = b1[f].diff(5).fillna(0)
    # Health Indicators normalisés par bearing (comme NB06)
    if 'h_rms' in b1.columns:
        b1['hi_rms_norm'] = (b1['h_rms'] - b1['h_rms'].min()) / (b1['h_rms'].max() - b1['h_rms'].min() + 1e-10)
    if 'h_kurtosis' in b1.columns:
        b1['hi_kurt_norm'] = (b1['h_kurtosis'] - b1['h_kurtosis'].min()) / (b1['h_kurtosis'].max() - b1['h_kurtosis'].min() + 1e-10)
    # PAS de life_fraction (= leakage en production)
    # Créer les colonnes manquantes attendues par le modèle
    for f in features:
        if f not in b1.columns:
            b1[f] = 0.0
    
    # Prédictions RUL
    X_input = b1[features].fillna(0).values
    preds = model.predict(X_input)
    b1['RUL_pred'] = np.clip(preds, 0.0, 1.0)
    return b1

# Sidebar Navigation
st.sidebar.title("🏭 PRONOSTIA Dashboard")
page = st.sidebar.radio("Navigation", [
    "🌍 1. Vue Globale", 
    "🔍 2. Détail Équipement", 
    "🚨 3. Alertes Maintenance"
])

st.sidebar.markdown("---")
st.sidebar.info("Système de Maintenance Prédictive propulsé par l'IA et Big Data.")

# Préparation des données globales
bearings = df_raw['bearing_id'].unique()

# ==========================================
# PAGE 1 : VUE GLOBALE DES ÉQUIPEMENTS
# ==========================================
if page == "🌍 1. Vue Globale":
    st.title("🌍 Vue globale des équipements")
    st.markdown("Aperçu en temps réel de l'état de l'ensemble du parc de machines.")
    
    # On simule un "instant T" différent pour chaque roulement pour avoir de la diversité (comme dans une vraie usine)
    demo_fractions = {
        'Bearing1_1': -15,               # Fin de vie (Critique)
        'Bearing1_2': 0.75,              # 75% de sa vie (Dégradation)
        'Bearing2_1': 0.30,              # 30% de sa vie (Normal)
        'Bearing2_2': 0.50,              # 50% de sa vie (Normal)
        'Bearing3_1': -5,                # Panne imminente (Critique)
        'Bearing3_2': 0.85               # 85% de sa vie (Dégradation)
    }
    
    global_data = []
    for b in bearings:
        df_b = df_raw[df_raw['bearing_id'] == b]
        df_b_proc = compute_rolling(df_b)
        
        # On choisit l'instant T selon notre dictionnaire de démo
        frac = demo_fractions.get(b, 0.5)
        if isinstance(frac, int) and frac < 0:
            target_row = df_b_proc.iloc[frac] if len(df_b_proc) > abs(frac) else df_b_proc.iloc[-1]
        else:
            idx = int(len(df_b_proc) * frac)
            target_row = df_b_proc.iloc[idx]
        
        rul_est = target_row['RUL_pred']
        
        global_data.append({
            "Identifiant": b,
            "RUL estimé (%)": f"{rul_est*100:.1f} %",
            "Statut": get_status(rul_est),
            "Température moy.": f"{target_row.get('temp_mean', 0):.1f} °C",
            "Vibration RMS (h)": f"{target_row.get('h_rms', 0):.3f} g",
            "Date estimée panne": (datetime.datetime.now() + datetime.timedelta(hours=float(rul_est)*100)).strftime("%Y-%m-%d %H:00")
        })
    
    df_global = pd.DataFrame(global_data)
    
    # KPIs Top
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Équipements", len(bearings))
    col2.metric("En fonctionnement Normal", sum(1 for d in global_data if "Normal" in d['Statut']))
    col3.metric("En Dégradation", sum(1 for d in global_data if "Dégradation" in d['Statut']))
    col4.metric("Critique (Arrêt requis)", sum(1 for d in global_data if "Critique" in d['Statut']))
    
    st.markdown("### 📋 Tableau de bord des roulements")
    st.dataframe(df_global, use_container_width=True)

# ==========================================
# PAGE 2 : DÉTAIL D'UN ÉQUIPEMENT
# ==========================================
elif page == "🔍 2. Détail Équipement":
    st.title("🔍 Détail et Diagnostic d'un Équipement")
    
    selected_bearing = st.selectbox("Sélectionnez l'équipement à analyser :", bearings)
    df_b = df_raw[df_raw['bearing_id'] == selected_bearing]
    df_b_proc = compute_rolling(df_b)
    
    current_rul = df_b_proc.iloc[-1]['RUL_pred']
    st.subheader(f"Statut actuel : {get_status(current_rul)}")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Courbe de Vibration (RMS Horizontale)**")
        st.line_chart(df_b_proc.set_index('time_index')['h_rms'], color="#3498db")
        
    with col2:
        st.markdown("**Courbe de Température**")
        if 'temp_mean' in df_b_proc.columns and df_b_proc['temp_mean'].sum() > 0:
            st.line_chart(df_b_proc.set_index('time_index')['temp_mean'], color="#e67e22")
        else:
            st.info("Aucune donnée de température pour cet équipement.")
            
    st.markdown("---")
    st.markdown("### 📈 Courbe du RUL Prédit")
    
    # Comparaison brute et lissée
    df_b_proc['RUL Prédit (Lissé)'] = df_b_proc['RUL_pred'].rolling(10, min_periods=1).mean()
    
    chart_data = pd.DataFrame({
        "RUL Prédit (Brut)": df_b_proc['RUL_pred'].values,
        "RUL Prédit (Lissé)": df_b_proc['RUL Prédit (Lissé)'].values,
        "Seuil Critique": [0.2] * len(df_b_proc)
    }, index=df_b_proc['time_index'])
    
    st.line_chart(chart_data, color=["#95a5a6", "#2ecc71", "#e74c3c"], height=350)
    
    st.markdown("💡 *Le lissage permet de s'affranchir du bruit des capteurs et d'obtenir une tendance plus fiable pour la planification de la maintenance.*")

# ==========================================
# PAGE 3 : ALERTES MAINTENANCE
# ==========================================
elif page == "🚨 3. Alertes Maintenance":
    st.title("🚨 Gestion des Alertes et Interventions")
    
    alerts = []
    for b in bearings:
        df_b = df_raw[df_raw['bearing_id'] == b]
        df_b_proc = compute_rolling(df_b)
        # Simulation: on regarde si le bearing a franchi un seuil
        min_rul = df_b_proc['RUL_pred'].min()
        last_rul = df_b_proc['RUL_pred'].iloc[-1]
        
        if last_rul < 0.2:
            alerts.append({
                "Équipement": b,
                "Niveau de Risque": "🔴 Élevé",
                "Seuil dépassé": "RUL < 20%",
                "Recommandation": "Arrêt d'urgence et remplacement immédiat du roulement.",
                "Date Alerte": datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
            })
        elif last_rul < 0.4:
            alerts.append({
                "Équipement": b,
                "Niveau de Risque": "🟠 Modéré",
                "Seuil dépassé": "RUL < 40%",
                "Recommandation": "Planifier une inspection visuelle lors du prochain arrêt.",
                "Date Alerte": datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
            })
            
    if len(alerts) == 0:
        st.success("✅ Aucun équipement en état critique. Le parc est sain.")
    else:
        st.warning(f"⚠️ {len(alerts)} équipements nécessitent une attention particulière.")
        df_alerts = pd.DataFrame(alerts)
        
        # Affichage avec style
        def color_risk(val):
            color = '#ff4b4b' if 'Élevé' in val else '#ffa07a' if 'Modéré' in val else ''
            return f'color: {color}; font-weight: bold;'
            
        st.dataframe(df_alerts.style.map(color_risk, subset=['Niveau de Risque']), use_container_width=True)
        
        st.markdown("### Historique des événements")
        for alert in alerts:
            with st.expander(f"Détail : {alert['Équipement']} - {alert['Niveau de Risque']}"):
                st.write(f"**Recommandation métier :** {alert['Recommandation']}")
                st.write("*Note : Une équipe de maintenance doit être assignée à cette tâche dans la GMAO.*")
