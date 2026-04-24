# ⚡ InjuryWatch

**Premier League Player Injury Risk Predictor** — A machine learning application that predicts the likelihood of Premier League players suffering major injuries (90+ days missed) based on physical attributes, workload metrics, and historical injury data.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Flask](https://img.shields.io/badge/Flask-3.0-green)
![XGBoost](https://img.shields.io/badge/XGBoost-ML-orange)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-yellow)

## 📊 Model Performance

| Metric | Score |
|--------|-------|
| **Accuracy** | 82.6% |
| **Precision** | 70.7% |
| **Recall** | 72.5% |
| **F1 Score** | 71.6% |
| **AUC-ROC** | 88.6% |

## 🔍 Key Findings

The **top 3 injury risk factors** discovered by the model:

1. **Squad Appearances** — Players with fewer squad selections are at significantly higher risk, suggesting they may already be carrying minor injuries
2. **Career Days Injured** — Historical injury record is the second strongest predictor of future injuries
3. **Previous Season Injury** — Players who suffered significant injuries last season face elevated risk

## 🏗️ Tech Stack

- **ML Models**: Logistic Regression, KNN, Random Forest, XGBoost (winner)
- **Backend**: Python, Flask, scikit-learn, XGBoost
- **Frontend**: HTML/CSS/JavaScript
- **Data**: Kaggle datasets (FBref player stats + Transfermarkt injury records)
- **Deployment**: Render

## 📁 Project Structure

```
InjuryWatch/
├── backend/
│   ├── app.py              # Flask API server
│   └── model/
│       ├── injury_model.pkl # Trained XGBoost model
│       ├── scaler.pkl       # StandardScaler
│       └── feature_cols.pkl # Feature column names
├── frontend/
│   └── index.html           # Dashboard UI
├── data/
│   ├── raw/                 # Source datasets (not in repo)
│   ├── processed/           # Cleaned data (not in repo)
│   └── scrapers/            # Data collection scripts
├── notebooks/
│   └── plots/               # Visualization outputs
├── train_model.py           # ML pipeline script
├── requirements.txt
├── Procfile                 # Render deployment
└── README.md
```

## 🚀 Setup & Run Locally

### 1. Clone and install

```bash
git clone https://github.com/Matthewtemie/InjuryWatch.git
cd InjuryWatch
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

### 2. Download datasets

Place these CSV files in `data/raw/`:
- [Football Player Injury Data](https://www.kaggle.com/datasets/kolambekalpesh/football-player-injury-data) (primary dataset)
- [Player Injuries Impact](https://www.kaggle.com/datasets/amritbiswas007/player-injuries-and-team-performance-dataset)

### 3. Train the model

```bash
python train_model.py
```

This runs the complete ML pipeline: data cleaning → feature engineering → model training → evaluation → saves model artifacts.

### 4. Run the app

```bash
cd backend
python app.py
```

Open `http://localhost:5000` in your browser.

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/health` | Health check |
| POST | `/api/predict` | Predict risk for a player |
| GET | `/api/players` | Get all players with risk scores |
| GET | `/api/feature-importance` | Feature importance rankings |
| GET | `/api/stats` | Model performance metrics |

### Example: Predict endpoint

```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"age": 28, "height_cm": 180, "weight_kg": 76, "bmi": 23.5, ...}'
```

## 🧠 Methodology

1. **Data**: 1,301 player-season records from 604 Premier League players (2016-2020), sourced from Kaggle
2. **Feature Engineering**: 28 features including physical attributes (BMI, height), workload metrics (minutes/game, squad utilization), and historical injury patterns
3. **Target Variable**: Binary classification — major injury defined as 90+ days missed in a season
4. **Class Imbalance**: Handled with SMOTE oversampling on training data
5. **Models Compared**: Logistic Regression, KNN, Random Forest, XGBoost
6. **Winner**: XGBoost with highest F1 (0.716) and AUC-ROC (0.886)

## ⚠️ Disclaimer

This tool is for educational and analytical purposes only. It should not be used as the sole basis for medical, coaching, or player management decisions.

## 👤 Author

**Matthew** — [GitHub](https://github.com/Matthewtemie) · Built as part of the #BuildInPublic daily coding challenge