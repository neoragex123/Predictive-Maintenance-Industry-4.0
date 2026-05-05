# Architecture Big Data pour la Maintenance Prédictive (Industrie 4.0)

## 1. Vue d'ensemble
L'objectif de cette architecture est de démontrer comment le modèle d'Intelligence Artificielle entraîné localement (via les notebooks) peut être mis en production à l'échelle industrielle pour traiter les données générées par des centaines d'équipements en temps réel.

Cette architecture répond aux exigences de **Volume**, de **Vélocité** et de **Variété** caractéristiques de l'Industrie 4.0.

## 2. Les Composants de l'Architecture

### A. Ingestion et Streaming (La Vélocité)
* **Outil :** Apache Kafka
* **Rôle :** Dans l'usine, les capteurs de vibration et de température acquièrent des données à haute fréquence (25.6 kHz). Kafka agit comme un tampon (buffer) distribué. Les capteurs (Producers) écrivent les données brutes dans des *topics* Kafka, et les moteurs d'analyse (Consumers) viennent lire ces flux sans latence et sans perte.
* **Preuve de concept :** Voir le notebook `NB_DE2_kafka_simulation.ipynb` qui simule l'envoi de signaux capteurs vers un topic Kafka et un consommateur qui lit et réagit à ces signaux en temps réel.

### B. Traitement et Feature Engineering (Le Volume)
* **Outil :** Apache Spark (PySpark)
* **Rôle :** Avant d'entraîner un modèle sur des Téraoctets d'historique de signaux vibratoires, Pandas atteint très vite ses limites de mémoire. Spark permet de distribuer les calculs (ex: moyennes mobiles, kurtosis, signaux RMS) sur un cluster.
* **Preuve de concept :** Voir le notebook `NB_DE1_pyspark_features.ipynb` qui extrait les caractéristiques vibratoires de manière distribuée.

### C. Stockage (Data Lake)
* **Outils :** HDFS ou Amazon S3, et le format Apache Parquet.
* **Rôle :** Le stockage distribué garantit la résilience. Les features extraites par Spark sont sauvegardées au format **Parquet**. Ce format compressé et orienté colonnes est le standard Big Data qui réduit drastiquement les temps de lecture lors de l'entraînement des modèles IA.

### D. Intelligence Artificielle & MLOps
* **Outils :** LightGBM / XGBoost, MLflow
* **Rôle :** Le modèle de Machine Learning est entraîné sur le Data Lake. MLflow (dont le tracking est implémenté dans le notebook de Data Science) permet de tracer les expériences, les scores (MAE, R²) et de versionner le meilleur modèle pour le mettre en production de manière sécurisée.

### E. Visualisation et Décision
* **Outil :** Streamlit / Kibana
* **Rôle :** Un tableau de bord se connecte à la sortie temps réel (via le consumer Kafka) pour afficher l'évolution de la dégradation (RUL_percent) et générer des alertes de maintenance.

## 3. Schéma du Flux (Pipeline Global)

```text
[Capteurs Vibratoires & Thermiques]
         | (Haute fréquence)
         v
    [Apache Kafka]  -----(Temps Réel)----->  [Consumer IA (Modèle LightGBM)]
         |                                           |
         | (Batch / Historisation)                   v
         v                                   [Dashboard Streamlit] (Alertes)
 [Apache Spark (PySpark)]
    (Feature Engineering)
         |
         v
[Data Lake (Fichiers Parquet / HDFS)]
         |
         v
[Entraînement Modèle IA (Scikit-Learn/LGBM)]
         |
         v
  [MLflow Tracking] (Registre Modèles)
```

## 4. Pourquoi ces choix répondent à la problématique du PFE
L'encadrant a souligné l'importance de la vision Big Data. Cette architecture prouve que le projet n'est pas limité à un simple script Pandas/Scikit-Learn. Il s'intègre dans un écosystème cloud/Hadoop robuste capable d'ingérer, de transformer, et d'appliquer de l'IA en streaming sur des chaînes de production réelles.
