# ⚽ InjuryWatch

**Live App:** [injurywatch.onrender.com](https://injurywatch.onrender.com/)

I built InjuryWatch to answer a question I've always had as a football fan — can we actually predict which Premier League players are most likely to pick up serious injuries? Turns out, with the right data and a bit of machine learning, we can get pretty close.

The app takes real player data (workload, physical attributes, injury history) and runs it through an XGBoost model to flag players at high risk of missing 90+ days to injury. It covers all 574 players in the 2024-25 Premier League season.

## How it works

I trained models on 660 player-season records from 2016-2020, sourced from Kaggle datasets that combine FBref performance stats with Transfermarkt injury histories. After comparing Logistic Regression, KNN, Random Forest, and XGBoost head-to-head, XGBoost came out on top across every metric.

The model looks at 28 features per player. The biggest predictor turned out to be **squad appearances** — players who are frequently left out of matchday squads are far more likely to suffer major injuries, which makes sense since they're often already carrying knocks. Historical injury record and previous season injuries were the next strongest signals.

For the 2024-25 predictions, I matched current FBref player stats with historical injury data where available (131 players had direct matches), and used training data medians as sensible defaults for the rest.

## Results

| Metric | Score |
|--------|-------|
| Accuracy | 82.6% |
| Precision | 70.7% |
| Recall | 72.5% |
| F1 Score | 71.6% |
| AUC-ROC | 88.6% |

The model correctly flags players like Michail Antonio, Callum Wilson, and Ben Davies as high risk — all well-known for recurring injury problems. On the flip side, consistently available players like Mohamed Salah, Erling Haaland, and Bruno Guimarães score very low risk.

## What I used

- **Python** for everything — data prep, modeling, backend
- **XGBoost** as the final model (beat Random Forest, Logistic Regression, and KNN)
- **scikit-learn** for preprocessing, scaling, cross-validation, and evaluation
- **SMOTE** to handle class imbalance in the training data
- **Flask** for the REST API
- **HTML/CSS/JS** for the frontend dashboard
- **Render** for deployment

## Running it yourself

```bash
git clone https://github.com/Matthewtemie/InjuryWatch.git
cd InjuryWatch
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

# Train the model
python train_model.py

# Prepare 2024-25 player predictions
python prepare_current_season.py

# Start the app
cd backend
python app.py
```

Then open `http://localhost:5000`.

## Project structure

```
InjuryWatch/
├── backend/
│   ├── app.py                  # Flask API + serves frontend
│   └── model/                  # Trained model artifacts
├── frontend/
│   └── index.html              # Dashboard UI
├── data/
│   ├── raw/                    # Source datasets
│   ├── processed/              # Cleaned data ready for predictions
│   └── scrapers/               # Data collection scripts
├── notebooks/plots/            # Visualizations from model training
├── train_model.py              # Full ML pipeline
├── prepare_current_season.py   # Maps 2024-25 players to model features
└── requirements.txt
```

## API

The backend exposes a few endpoints if you want to build on top of it:

- `GET /api/players` — all players with risk scores (supports `?position=Forward&sort=risk_desc&limit=50`)
- `POST /api/predict` — predict risk for custom player stats
- `GET /api/feature-importance` — ranked list of injury risk factors
- `GET /api/stats` — model performance metrics
- `GET /api/health` — health check

## Disclaimer

This is an educational project. I built it to practice supervised ML techniques and deploy a real application. It should not be used for actual medical or coaching decisions — injury prediction is inherently uncertain and this model doesn't account for everything that goes into a player's fitness.

## About

I'm Matthew, and I built this as part of my daily #BuildInPublic coding challenge. You can follow my progress  or check out my other projects on [GitHub](https://github.com/Matthewtemie).