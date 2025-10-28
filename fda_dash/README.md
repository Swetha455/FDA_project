## Cosmetics Sales Forecasting Dashboard (Plotly Dash)

### Quickstart

1. Create a virtual environment (recommended)
```bash
python -m venv .venv
. .venv/Scripts/activate
```

2. Install dependencies
```bash
pip install -r requirements.txt
```

3. Run the app
```bash
python app.py
```
Dash app will start at `http://127.0.0.1:8050`.

- First run will generate a synthetic dataset in `data/cosmetics_sales.csv`, train models (LightGBM + MLP ensemble with Optuna tuning), compute SHAP, and save to `models/sales_forecast.pkl`.
- Subsequent runs will reuse saved artifacts if present.

### Optional API Endpoints
- `GET /train` – retrain models and refresh artifacts.
- `POST /predict` – JSON body with product fields returns prediction + recommendations.
- `GET /explain` – returns global SHAP importances.

### Project Structure
```
/data/cosmetics_sales.csv
/models/sales_forecast.pkl
/app.py
/assets/style.css
/requirements.txt
/README.md
```

### Notes (Windows)
- If LightGBM wheels fail to install, upgrade pip and wheel: `pip install --upgrade pip wheel` and retry.
- NLTK stopwords are downloaded automatically on first run.
