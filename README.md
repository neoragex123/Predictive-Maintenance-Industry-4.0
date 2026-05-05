# 🏭 Predictive Maintenance 4.0 - End-to-End Big Data & AI Pipeline

Ce projet est une solution complète (*End-to-End*) de maintenance prédictive appliquée aux roulements industriels (Dataset PRONOSTIA). Il couvre l'ensemble du cycle de vie de la donnée : de l'ingestion temps réel jusqu'au déploiement MLOps.

## 🚀 Fonctionnalités Clés
- **Ingestion Temps Réel** : Simulation d'un flux IoT haute fréquence via **Apache Kafka**.
- **Calcul Distribué** : Extraction de caractéristiques temporelles (Rolling Features) distribuée via **Apache Spark (PySpark)** et sauvegarde en **Parquet**.
- **Modélisation IA** : Algorithmes de Boosting (GradientBoosting, XGBoost) avec élimination du *Data Leakage* et validation stricte *Leave-One-Bearing-Out (LOBO)*.
- **MLOps** : Tracking des modèles avec **MLflow** et développement d'un Dashboard interactif de supervision avec **Streamlit**.

## 🏗️ Architecture du Projet


## 🛠️ Stack Technique
- **Data Engineering** : Apache Kafka, Zookeeper, Kafdrop, PySpark, Apache Parquet.
- **Data Science** : Python, Pandas, Scikit-Learn, LightGBM, XGBoost.
- **MLOps & Front-End** : MLflow, Streamlit, Docker.

## 📈 Résultats
En utilisant une cible normalisée (`RUL_percent`), le modèle GradientBoosting obtient une **Erreur Absolue Moyenne (MAE) de 17.5%**, ce qui permet de déclencher des alertes de maintenance de manière fiable bien avant la casse de l'équipement.

## 💻 Comment lancer le projet localement
1. **Lancer Kafka** : `cd data_engineering && docker-compose up -d`
2. **Dashboard Streamlit** : Exécuter `launch_dashboard.bat` (ou `streamlit run dashboard/app.py`)
3. **Tracking MLflow** : Exécuter `launch_mlflow.bat` (ou `mlflow ui`)
