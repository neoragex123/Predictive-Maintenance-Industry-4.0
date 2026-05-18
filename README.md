# 🏭 Predictive Maintenance 4.0 — End-to-End Big Data & AI Pipeline

> **Projet de Fin d'Études (PFE)** — Pipeline complet de maintenance prédictive industrielle appliqué aux roulements à billes (Dataset PRONOSTIA/IEEE PHM 2012), couvrant l'ingestion temps réel, le traitement distribué, la modélisation IA sans *Data Leakage*, et le déploiement MLOps.

---

## 📋 Table des Matières

1. [Contexte & Problématique](#-contexte--problématique)
2. [Architecture du Projet](#-architecture-du-projet)
3. [Dataset PRONOSTIA](#-dataset-pronostia)
4. [Structure des Fichiers](#-structure-des-fichiers)
5. [Méthodologie](#-méthodologie)
6. [Résultats](#-résultats)
7. [Stack Technique](#-stack-technique)
8. [Installation & Lancement](#-installation--lancement)
9. [Dashboard Streamlit](#-dashboard-streamlit)
10. [MLflow Tracking](#-mlflow-tracking)

---

## 🎯 Contexte & Problématique

La **maintenance corrective** (réparer après la panne) coûte cher : arrêts de production non planifiés, pièces en urgence, sécurité des opérateurs. La **maintenance prédictive** vise à anticiper la défaillance grâce aux données capteurs, en répondant à la question :

> *"Combien de temps reste-t-il avant que ce roulement tombe en panne ?"*

Ce projet construit un pipeline **End-to-End** répondant à cette question, de la donnée brute IoT jusqu'à l'alerte opérateur sur un dashboard temps réel.

---

## 🏗️ Architecture du Projet

```
┌─────────────────────────────────────────────────────────────────────┐
│                     INDUSTRIE 4.0 — FLUX DONNÉES                    │
│                                                                     │
│  [Capteur Vibration]  ──►  [Apache Kafka]  ──►  [Consumer IA]      │
│  (acc_*.csv @ 25.6kHz)     (Topic: stream)       (Alerte RUL)      │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     DATA ENGINEERING (Big Data)                     │
│                                                                     │
│  [PySpark]  ──►  Feature Extraction  ──►  [Parquet / HDFS]         │
│  (local[*])      (RMS, Kurtosis...)        (format Data Lake)       │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     DATA SCIENCE (Modélisation)                     │
│                                                                     │
│  [NB01] Exploration  ──►  [NB02] Feature Engineering               │
│                                   │                                 │
│                                   ▼                                 │
│  [NB03] Baseline     ──►  [NB05] Correction Leakage                │
│  (RUL minutes)              (RUL_percent, LOBO strict)              │
│                                   │                                 │
│                                   ▼                                 │
│              [NB06] Modèle Final (MAE ≈ 17.5%)                     │
│              GBM · XGBoost · LightGBM · RF · ExtraTrees            │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                          MLOps & DÉPLOIEMENT                        │
│                                                                     │
│  [MLflow]  ──►  Tracking Expériences  ──►  Model Registry          │
│  [Streamlit]  ──►  Dashboard Supervision  ──►  Alertes Maintenance  │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 📦 Dataset PRONOSTIA

| Attribut | Détail |
|---|---|
| **Source** | FEMTO-ST Institute — IEEE PHM 2012 Data Challenge |
| **Équipements** | Roulements à billes (PRONOSTIA test bench) |
| **Capteurs** | Accéléromètres (vibration H + V) + thermocouples (température) |
| **Fréquence d'acquisition** | 25 600 Hz — 1 fichier `acc_*.csv` toutes les 10 secondes |
| **Structure** | Learning set (6 roulements jusqu'à la panne) + Test set (11 tronqués) + Full Test (6 complets) |
| **Cible modélisée** | `RUL_percent` = Remaining Useful Life normalisée ∈ [0, 1] |

---

## 📁 Structure des Fichiers

```
projet maintenance preventif v2/
│
├── 📂 data/
│   ├── raw/pronostia/
│   │   ├── Learning_set/      ← 6 roulements (vie complète jusqu'à panne)
│   │   ├── Test_set/          ← 11 roulements tronqués (scénario temps réel)
│   │   └── Full_Test_Set/     ← 6 roulements (vérité terrain)
│   └── processed/
│       ├── dataset_learning.csv    ← Features extraites — Learning set
│       ├── dataset_fulltest.csv    ← Features extraites — Full Test
│       ├── dataset_all.csv         ← Fusion complète
│       └── features_spark.parquet  ← Sortie PySpark (format Big Data)
│
├── 📂 notebooks/
│   ├── 01_exploration_nettoyage.ipynb     ← EDA & statistiques descriptives
│   ├── 02_feature_engineering.ipynb       ← Extraction 30 features statiques
│   ├── 03_modelisation_evaluation.ipynb   ← Baseline (RUL en minutes)
│   ├── 04_amelioration_scores.ipynb       ← LightGBM, Rolling, Ensemble
│   ├── 05_diagnostic_correction.ipynb     ← Détection & correction leakage
│   ├── 06_resultats_corriges.ipynb        ← ⭐ Modèle final (RUL_percent)
│   └── 07_mlflow_tracking.ipynb           ← Enregistrement MLflow
│
├── 📂 data_engineering/
│   ├── NB_DE1_pyspark_features.ipynb      ← Feature extraction via PySpark
│   ├── NB_DE2_kafka_simulation.ipynb      ← Simulation streaming IoT Kafka
│   └── docker-compose.yml                 ← Kafka + Zookeeper + Kafdrop
│
├── 📂 models/
│   ├── best_model_v3_lgbm_rul_percent.pkl ← ⭐ Modèle déployé (LightGBM)
│   ├── best_model_GradientBoosting.pkl
│   ├── features_v3.pkl                    ← Liste des 68 features du modèle
│   └── selected_features_v2.pkl
│
├── 📂 outputs/
│   ├── figures/                           ← 13 graphiques générés
│   └── metrics/                           ← JSON/CSV des performances
│
├── 📂 dashboard/
│   └── app.py                             ← Dashboard Streamlit (3 pages)
│
├── 📂 mlruns/                             ← Historique MLflow local
├── launch_dashboard.bat                   ← Raccourci lancement dashboard
├── launch_mlflow.bat                      ← Raccourci lancement MLflow UI
└── requirements.txt                       ← Dépendances Python
```

---

## 🔬 Méthodologie

### Étape 1 — Feature Engineering (68 features)

Pour chaque snapshot (fichier `acc_*.csv`), les features suivantes sont extraites :

| Catégorie | Features | Nb |
|---|---|---|
| **Vibration H statique** | mean, std, variance, rms, peak-to-peak, kurtosis, skewness, energy, crest_factor, shape_factor, impulse_factor, clearance_factor | 12 |
| **Vibration V statique** | (mêmes 12, axe vertical) | 12 |
| **Température statique** | mean, min, max, median, std, range | 6 |
| **Rolling (fenêtre=15)** | rmean, rstd, diff1, diff5 × 9 features clés | 36 |
| **Health Indicators** | hi_rms_norm, hi_kurt_norm (normalisés par bearing) | 2 |
| **Total** | | **68** |

### Étape 2 — Validation sans Data Leakage

La stratégie **Leave-One-Bearing-Out (LOBO)** est utilisée :
- À chaque itération, **1 roulement** sert de jeu de test
- Les **autres roulements** servent d'entraînement
- La feature `life_fraction` (qui implique la durée totale de vie) est **exclue** (Data Leakage)
- La cible `RUL_percent` est normalisée, rendant les roulements comparables entre eux

### Étape 3 — Comparaison des Modèles

5 algorithmes évalués en validation LOBO stricte sur la cible `RUL_percent` :

| Modèle | MAE | RMSE | R² | Rang |
|---|---|---|---|---|
| **XGBoost** | **17.52%** | **22.05%** | **0.365** | 🥇 |
| GradientBoosting | 17.50% | 22.13% | 0.354 | 🥈 |
| ExtraTrees | 18.34% | 22.98% | 0.340 | 🥉 |
| LightGBM | 18.28% | 23.15% | 0.300 | 4 |
| RandomForest | 19.63% | 25.05% | 0.185 | 5 |

> **Modèle déployé** : LightGBM (`best_model_v3_lgbm_rul_percent.pkl`) — meilleur compromis vitesse/performance pour le temps réel.

---

## 📈 Résultats

### Interprétation Métier

| RUL Prédit | Statut | Action |
|---|---|---|
| > 60% | 🟢 **Normal** | Aucune intervention |
| 20% – 60% | 🟠 **Dégradation** | Planifier inspection au prochain arrêt |
| < 20% | 🔴 **Critique** | Arrêt d'urgence et remplacement immédiat |

### Évolution de la Démarche

| Phase | Cible | Meilleur MAE | R² | Problème |
|---|---|---|---|---|
| NB03 Baseline | RUL (minutes) | 17.65 min | **-0.88** ❌ | R² négatif (leakage) |
| NB04 Amélioration | RUL (minutes) | 17.87 min | **-1.57** ❌ | Toujours négatif |
| **NB06 Corrigé** | **RUL_percent** | **17.5%** | **+0.365** ✅ | Résultats valides |

---

## 🛠️ Stack Technique

| Couche | Technologies |
|---|---|
| **Ingestion** | Apache Kafka 7.5, Zookeeper, Kafdrop (Docker) |
| **Traitement distribué** | Apache Spark (PySpark), Apache Parquet, PyArrow |
| **Data Science** | Python 3.10, Pandas, NumPy, Scikit-Learn, SciPy |
| **Machine Learning** | LightGBM, XGBoost, GradientBoosting, RandomForest |
| **MLOps** | MLflow (tracking + model registry) |
| **Dashboard** | Streamlit |
| **Conteneurisation** | Docker, Docker Compose |

---

## ⚙️ Installation & Lancement

### Prérequis

- Python 3.10+
- Docker Desktop (pour Kafka)
- Git

### 1. Cloner le projet

```bash
git clone https://github.com/neoragex123/Predictive-Maintenance-Industry-4.0.git
cd "projet maintenance preventif v2"
```

### 2. Installer les dépendances Python

```bash
pip install -r requirements.txt
```

### 3. (Optionnel) Lancer l'infrastructure Kafka

```bash
cd data_engineering
docker-compose up -d
```

Vérifier que Kafka est actif : [http://localhost:9000](http://localhost:9000) (interface Kafdrop)

### 4. Lancer le Dashboard Streamlit

```bash
# Option A — Script Windows
launch_dashboard.bat

# Option B — Ligne de commande
streamlit run dashboard/app.py
```

Dashboard disponible sur : [http://localhost:8501](http://localhost:8501)

### 5. Lancer le Tracking MLflow

```bash
# Option A — Script Windows
launch_mlflow.bat

# Option B — Ligne de commande
mlflow ui
```

Interface MLflow disponible sur : [http://localhost:5000](http://localhost:5000)

### 6. Exécuter les Notebooks (ordre recommandé)

```
notebooks/01 → 02 → 03 → 04 → 05 → 06 → 07
data_engineering/NB_DE1 → NB_DE2 (nécessite Kafka)
```

---

## 📊 Dashboard Streamlit

Le dashboard propose **3 pages** :

| Page | Description |
|---|---|
| 🌍 **Vue Globale** | KPIs temps réel : état de l'ensemble du parc (Normal / Dégradation / Critique), tableau de bord des roulements |
| 🔍 **Détail Équipement** | Courbes vibration RMS, température, RUL prédit (brut + lissé), seuil critique |
| 🚨 **Alertes Maintenance** | Liste des équipements critiques avec niveau de risque et recommandations d'intervention |

---

## 🧪 MLflow Tracking

Toutes les expériences sont tracées dans `mlruns/`. Pour chaque run MLflow :

- **Paramètres** : nom du modèle, features utilisées, hyperparamètres
- **Métriques** : MAE, RMSE, R² (train et test LOBO)
- **Artefacts** : modèles `.pkl`, graphiques de prédiction

---

## 📚 Références

- Nectoux, P. et al. (2012). *PRONOSTIA: An Experimental Platform for Bearings Accelerated Degradation Tests*. IEEE PHM 2012 Data Challenge.
- IEEE PHM 2012 Data Challenge — [Lien officiel](https://www.femto-st.fr/en/Research-departments/AS2M/Research-groups/PHM/IEEE-PHM-2012-Data-challenge-Variants)

---

*Projet réalisé dans le cadre d'un PFE — Génie Informatique / Data Engineering & IA.*
