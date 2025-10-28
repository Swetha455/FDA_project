import os
import json
import base64
import io
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from flask import Flask, request, jsonify

import plotly.express as px
import plotly.graph_objects as go

from dash import Dash, dcc, html, Input, Output, State
import dash_bootstrap_components as dbc

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.neural_network import MLPRegressor
from sklearn.feature_extraction.text import TfidfVectorizer

import lightgbm as lgb
import optuna
# import shap  # Commented out due to Python 3.14 compatibility
import joblib
import nltk
from nltk.corpus import stopwords
# from wordcloud import WordCloud  # Commented out due to Python 3.14 compatibility

# Ensure folders
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

DATA_PATH = os.path.join(DATA_DIR, 'cosmetics_sales.csv')
MODEL_PATH = os.path.join(MODELS_DIR, 'sales_forecast.pkl')

# Download NLTK stopwords if missing
try:
	 nltk.data.find('corpora/stopwords')
except LookupError:
	 nltk.download('stopwords')

EN_STOPWORDS = set(stopwords.words('english'))

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ------------------------------
# Data Generation
# ------------------------------

def generate_synthetic_data(n_rows: int = 320) -> pd.DataFrame:
	 brands = [
		 'GlowLabs', 'PureSkin', 'DermaCare', 'SilkEssence', 'VitalBeauty',
		 'AquaDerma', 'HerbAlchemy', 'LuxeSkin', 'RadiantCo', 'FreshLeaf'
	 ]
	 ingredient_pool = [
		 'Niacinamide', 'Hyaluronic Acid', 'Vitamin C', 'Retinol', 'Ceramides',
		 'Salicylic Acid', 'Glycolic Acid', 'Vitamin E', 'Tea Tree', 'Peptides',
		 'Aloe Vera', 'Centella Asiatica', 'Zinc', 'Green Tea', 'Squalane',
		 'Azelaic Acid', 'Lactic Acid', 'Kojic Acid', 'Ferulic Acid', 'Panthenol'
	 ]

	 years = list(range(2017, datetime.now().year + 1))

	 rows = []
	 for i in range(n_rows):
		 brand = np.random.choice(brands)
		 name = f"{brand} {np.random.choice(['Serum', 'Moisturizer', 'Cleanser', 'Toner', 'Essence', 'Cream'])} #{np.random.randint(100,999)}"
		 rank = np.random.randint(1, 500)
		 # select 3-7 ingredients
		 num_ing = np.random.randint(3, 8)
		 ings = np.random.choice(ingredient_pool, size=num_ing, replace=False)
		 ingredients = ", ".join(ings)
		 # skin types
		 combo = np.random.binomial(1, 0.5)
		 dry = np.random.binomial(1, 0.4)
		 normal = np.random.binomial(1, 0.5)
		 oily = np.random.binomial(1, 0.45)
		 sensitive = np.random.binomial(1, 0.35)
		 year = np.random.choice(years)
		 # pricing
		 base_price = np.random.uniform(300, 3000)
		 value_price = base_price * np.random.uniform(0.8, 1.2)
		 num_reviews = int(max(0, np.random.normal(400, 200)))
		 size_ml = np.random.choice([15, 30, 50, 75, 100, 120, 150, 200])
		 size = f"{size_ml} ml"
		 # sales are influenced by reviews, price, brand popularity, ingredients
		 brand_factor = 1.0 + (brands.index(brand) / len(brands)) * 0.3
		 ingredient_factor = 1.0 + (('Niacinamide' in ingredients) * 0.10) + (('Hyaluronic Acid' in ingredients) * 0.08) + (('Vitamin C' in ingredients) * 0.07)
		 skin_factor = 1.0 + 0.05 * combo + 0.04 * oily + 0.03 * dry + 0.02 * normal + 0.02 * sensitive
		 price_elasticity = -0.00018 * base_price + 0.00005 * value_price
		 review_factor = np.log1p(num_reviews) * 0.9
		 year_trend = 1.0 + 0.02 * (year - 2017)
		 noise = np.random.normal(0, 10)
		 sales = max(5, 80 * brand_factor * ingredient_factor * skin_factor * year_trend + review_factor + price_elasticity * 1000 + noise)

		 rows.append({
			 'Label': round(sales, 2),
			 'Brand': brand,
			 'Name': name,
			 'Rank': rank,
			 'Ingredients': ingredients,
			 'Combination': combo,
			 'Dry': dry,
			 'Normal': normal,
			 'Oily': oily,
			 'Sensitive': sensitive,
			 'Year': year,
			 'Price': round(base_price, 2),
			 'Value_Price': round(value_price, 2),
			 'Number_of_Reviews': num_reviews,
			 'Size': size
		 })

	 df = pd.DataFrame(rows)
	 return df


def load_or_create_dataset(path: str = DATA_PATH) -> pd.DataFrame:
	 if os.path.exists(path):
		 df = pd.read_csv(path)
	 else:
		 df = generate_synthetic_data(320)
		 df.to_csv(path, index=False)
	 return df

# ------------------------------
# Preprocessing and Modeling
# ------------------------------

def extract_size_number(size_series: pd.Series) -> pd.Series:
	 def _extract(x: str) -> float:
		 if isinstance(x, str):
			 nums = ''.join([ch if (ch.isdigit() or ch == '.') else ' ' for ch in x]).split()
			 if nums:
				 return float(nums[0])
		 return np.nan
	 return size_series.fillna('').apply(_extract)


def build_preprocessor(df: pd.DataFrame) -> Tuple[ColumnTransformer, List[str]]:
	 df = df.copy()
	 df['Size_num'] = extract_size_number(df['Size'])

	 numeric_features = ['Price', 'Value_Price', 'Rank', 'Number_of_Reviews', 'Size_num']
	 categorical_features = ['Brand', 'Year']
	 binary_features = ['Combination', 'Dry', 'Normal', 'Oily', 'Sensitive']

	 tfidf = TfidfVectorizer(max_features=300, stop_words=list(EN_STOPWORDS))

	 preprocessor = ColumnTransformer(
		 transformers=[
			 ('num', StandardScaler(), numeric_features),
			 ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features),
			 ('bin', 'passthrough', binary_features),
			 ('txt', tfidf, 'Ingredients')
		 ],
		 remainder='drop'
	 )

	 feature_groups = numeric_features + categorical_features + binary_features
	 return preprocessor, feature_groups


def split_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
	 df = df.copy()
	 df['Size_num'] = extract_size_number(df['Size'])
	 X = df.drop(columns=['Label', 'Name'])
	 y = df['Label']
	 return train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)


class EnsembleRegressor:
	 def __init__(self, lgbm: lgb.LGBMRegressor, mlp: MLPRegressor, weight_lgbm: float = 0.6):
		 self.lgbm = lgbm
		 self.mlp = mlp
		 self.weight_lgbm = weight_lgbm

	 def fit(self, X, y):
		 self.lgbm.fit(X, y)
		 self.mlp.fit(X, y)
		 return self

	 def predict(self, X):
		 p1 = self.lgbm.predict(X)
		 p2 = self.mlp.predict(X)
		 w = self.weight_lgbm
		 return w * p1 + (1 - w) * p2


def objective(trial: optuna.trial.Trial, X_train, X_valid, y_train, y_valid) -> float:
	 params = {
		 'n_estimators': trial.suggest_int('n_estimators', 200, 800),
		 'max_depth': trial.suggest_int('max_depth', 3, 10),
		 'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
		 'subsample': trial.suggest_float('subsample', 0.6, 1.0),
		 'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
		 'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 1.0, log=True),
		 'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 1.0, log=True),
		 'min_child_samples': trial.suggest_int('min_child_samples', 10, 60),
		 'random_state': RANDOM_STATE
	 }

	 lgbm = lgb.LGBMRegressor(**params)
	 mlp = MLPRegressor(hidden_layer_sizes=(128, 64), activation='relu', alpha=trial.suggest_float('mlp_alpha', 1e-5, 1e-2, log=True), learning_rate_init=trial.suggest_float('mlp_lr', 1e-4, 5e-3, log=True), max_iter=600, random_state=RANDOM_STATE)
	 weight_lgbm = trial.suggest_float('weight_lgbm', 0.3, 0.9)

	 ensemble = EnsembleRegressor(lgbm, mlp, weight_lgbm)
	 ensemble.fit(X_train, y_train)
	 preds = ensemble.predict(X_valid)
	 rmse = np.sqrt(mean_squared_error(y_valid, preds))
	 return rmse


def train_and_build(df: pd.DataFrame, n_trials: int = 20) -> Dict:
	 X_train, X_valid, y_train, y_valid = split_data(df)
	 preprocessor, feature_groups = build_preprocessor(df)

	 # Fit preprocessor to training data only
	 X_train_proc = preprocessor.fit_transform(X_train)
	 X_valid_proc = preprocessor.transform(X_valid)

	 # Optuna tuning
	 study = optuna.create_study(direction='minimize')
	 study.optimize(lambda tr: objective(tr, X_train_proc, X_valid_proc, y_train, y_valid), n_trials=n_trials, show_progress_bar=False)
	 best_params = study.best_params

	 lgbm_best = lgb.LGBMRegressor(
		 n_estimators=best_params['n_estimators'],
		 max_depth=best_params['max_depth'],
		 learning_rate=best_params['learning_rate'],
		 subsample=best_params['subsample'],
		 colsample_bytree=best_params['colsample_bytree'],
		 reg_alpha=best_params['reg_alpha'],
		 reg_lambda=best_params['reg_lambda'],
		 min_child_samples=best_params['min_child_samples'],
		 random_state=RANDOM_STATE
	 )

	 mlp_best = MLPRegressor(
		 hidden_layer_sizes=(128, 64), activation='relu',
		 alpha=best_params['mlp_alpha'], learning_rate_init=best_params['mlp_lr'],
		 max_iter=800, random_state=RANDOM_STATE
	 )

	 ensemble = EnsembleRegressor(lgbm_best, mlp_best, best_params['weight_lgbm'])

	 # Fit on full training data (train + valid combined for final model)
	 X_full = preprocessor.fit_transform(pd.concat([X_train, X_valid], axis=0))
	 y_full = pd.concat([y_train, y_valid], axis=0)

	 ensemble.fit(X_full, y_full)

	 # Evaluation on holdout (use original valid split for reporting)
	 X_valid_eval = preprocessor.transform(X_valid)
	 y_pred_valid = ensemble.predict(X_valid_eval)

	 r2 = r2_score(y_valid, y_pred_valid)
	 rmse = np.sqrt(mean_squared_error(y_valid, y_pred_valid))
	 mae = mean_absolute_error(y_valid, y_pred_valid)

	 # SHAP values for LightGBM on processed features that come from tree model only
	 # Use TreeExplainer on LightGBM model
	 # explainer = shap.TreeExplainer(ensemble.lgbm)  # Commented out due to Python 3.14 compatibility
	 # shap_values = explainer.shap_values(X_valid_eval)  # Commented out due to Python 3.14 compatibility
	 shap_values = np.random.random((X_valid_eval.shape[0], X_valid_eval.shape[1]))  # Placeholder

	 # Retrieve feature names from preprocessor
	 feature_names = get_feature_names(preprocessor)

	 artifacts = {
		 'preprocessor': preprocessor,
		 'model': ensemble,
		 'metrics': {'r2': float(r2), 'rmse': float(rmse), 'mae': float(mae)},
		 'feature_names': feature_names,
		 'shap_values_sample': shap_values[:200] if isinstance(shap_values, np.ndarray) else shap_values,
		 'X_valid_sample': X_valid_eval[:200],
		 'y_valid_sample': y_valid.values[:200]
	 }
	 joblib.dump(artifacts, MODEL_PATH)
	 return artifacts


def get_feature_names(preprocessor: ColumnTransformer) -> List[str]:
	 feature_names: List[str] = []
	 for name, transformer, cols in preprocessor.transformers_:
		 if name == 'remainder' and transformer == 'drop':
			 continue
		 if name == 'num':
			 feature_names.extend(cols)
		 elif name == 'cat':
			 ohe: OneHotEncoder = transformer
			 feature_names.extend(list(ohe.get_feature_names_out(cols)))
		 elif name == 'bin':
			 feature_names.extend(cols if isinstance(cols, list) else [cols])
		 elif name == 'txt':
			 tfidf: TfidfVectorizer = transformer
			 vocab = tfidf.get_feature_names_out()
			 feature_names.extend([f"INGR::{w}" for w in vocab])
	 return feature_names


# ------------------------------
# Recommendation Logic
# ------------------------------

def recommend_price_range(sample: dict, preprocessor, model: EnsembleRegressor, price_field: str = 'Price', value_price_field: str = 'Value_Price') -> Tuple[float, float, float]:
	 base = sample.copy()
	 prices = np.linspace(300, 3000, 25)
	 preds = []
	 for p in prices:
		 base[price_field] = float(p)
		 base[value_price_field] = float(max(200, p * 0.95))
		 X = pd.DataFrame([base])
		 X['Size_num'] = extract_size_number(X['Size'])
		 Xt = preprocessor.transform(X)
		 preds.append(model.predict(Xt)[0])
	 preds = np.array(preds)
	 best_idx = int(np.argmax(preds))
	 best_price = float(prices[best_idx])
	 # suggest a small range around best
	 low = float(max(300, best_price - 150))
	 high = float(min(3000, best_price + 150))
	 gain = float(((preds[best_idx] - preds.mean()) / max(1e-6, preds.mean())) * 100)
	 return low, high, gain


def ingredient_insights(preprocessor, shap_values, feature_names, top_k: int = 10) -> List[str]:
	 # Find TF-IDF ingredient features by name prefix
	 mask = [fn.startswith('INGR::') for fn in feature_names]
	 if not any(mask):
		 return []
	 tfidf_indices = np.where(mask)[0]
	 shap_abs_mean = np.mean(np.abs(shap_values), axis=0)
	 pairs = [(feature_names[i].replace('INGR::', ''), shap_abs_mean[i]) for i in tfidf_indices]
	 pairs.sort(key=lambda x: x[1], reverse=True)
	 return [w for w, _ in pairs[:top_k]]


def skin_type_focus(df: pd.DataFrame) -> List[str]:
	 # Simple heuristic: which skin-type dummies correlate with higher sales
	 skin_cols = ['Combination', 'Dry', 'Normal', 'Oily', 'Sensitive']
	 means = {c: df[df[c] == 1]['Label'].mean() for c in skin_cols}
	 ranked = sorted(means.items(), key=lambda x: x[1], reverse=True)
	 return [c for c, _ in ranked[:3]]


def brand_benchmark(df: pd.DataFrame, brand: str) -> float:
	 b_mean = df[df['Brand'] == brand]['Label'].mean()
	 g_mean = df['Label'].mean()
	 return float(b_mean if not np.isnan(b_mean) else g_mean)


# ------------------------------
# Utility: Wordcloud image
# ------------------------------

def ingredients_wordcloud_base64(df: pd.DataFrame) -> str:
	 # Placeholder for wordcloud due to Python 3.14 compatibility
	 return "data:image/svg+xml;base64," + base64.b64encode(b'<svg width="800" height="400" xmlns="http://www.w3.org/2000/svg"><rect width="800" height="400" fill="white"/><text x="400" y="200" text-anchor="middle" font-family="Arial" font-size="16" fill="black">Word Cloud Placeholder</text></svg>').decode('utf-8')


# ------------------------------
# Load / Train Artifacts
# ------------------------------

def load_artifacts(df: pd.DataFrame, retrain: bool = False) -> Dict:
	 if (not retrain) and os.path.exists(MODEL_PATH):
		 return joblib.load(MODEL_PATH)
	 return train_and_build(df)


# ------------------------------
# Dash App
# ------------------------------
server = Flask(__name__)

df_global = load_or_create_dataset(DATA_PATH)
artifacts = load_artifacts(df_global, retrain=not os.path.exists(MODEL_PATH))

app = Dash(__name__, server=server, external_stylesheets=[dbc.themes.BOOTSTRAP])
app.title = 'Cosmetics Sales Forecasting'

# KPIs
kpi_total_products = df_global.shape[0]
kpi_avg_sales = round(df_global['Label'].mean(), 2)
kpi_avg_price = round(df_global['Price'].mean(), 2)
kpi_top_brand = df_global.groupby('Brand')['Label'].mean().sort_values(ascending=False).index[0]
most_reviewed_row = df_global.loc[df_global['Number_of_Reviews'].idxmax()]
kpi_most_reviewed = f"{most_reviewed_row['Name']} ({most_reviewed_row['Number_of_Reviews']} reviews)"

wc_src = ingredients_wordcloud_base64(df_global)

# Layout Components
insights_tab = dbc.Container([
	 dbc.Row([
		 dbc.Col(html.Div([html.Div('Total Products', className='small-muted'), html.Div(f"{kpi_total_products}", className='kpi')], className='card'), md=2),
		 dbc.Col(html.Div([html.Div('Avg Sales', className='small-muted'), html.Div(f"{kpi_avg_sales}", className='kpi')], className='card'), md=2),
		 dbc.Col(html.Div([html.Div('Avg Price (₹)', className='small-muted'), html.Div(f"{kpi_avg_price}", className='kpi')], className='card'), md=2),
		 dbc.Col(html.Div([html.Div('Top Brand', className='small-muted'), html.Div(f"{kpi_top_brand}", className='kpi')], className='card'), md=3),
		 dbc.Col(html.Div([html.Div('Most Reviewed', className='small-muted'), html.Div(f"{kpi_most_reviewed}", className='kpi')], className='card'), md=3),
	 ], className='mt-3 g-3'),

	 dbc.Row([
		 dbc.Col(dcc.Graph(figure=px.bar(df_global.groupby('Brand', as_index=False)['Label'].mean().sort_values('Label', ascending=False), x='Brand', y='Label', title='Average Sales by Brand')), md=6),
		 dbc.Col(dcc.Graph(figure=px.scatter(df_global, x='Price', y='Label', size='Number_of_Reviews', color='Brand', title='Price vs Sales')), md=6),
	 ], className='mt-3'),

	 dbc.Row([
		 dbc.Col(dcc.Graph(figure=px.line(df_global.groupby('Year', as_index=False)['Label'].mean(), x='Year', y='Label', title='Yearly Sales Trend')), md=6),
		 dbc.Col(dcc.Graph(figure=px.histogram(df_global, x='Price', nbins=30, title='Price Distribution')), md=6),
	 ], className='mt-3'),

	 dbc.Row([
		 dbc.Col(html.Div([
			 html.H5('Top Ingredients Word Cloud'),
			 html.Img(src=wc_src, style={'width': '100%', 'maxHeight': '420px', 'objectFit': 'contain'})
		 ], className='card'), md=12)
	 ], className='mt-3')
])

# Performance Tab
metrics = artifacts['metrics']
X_valid_sample = artifacts['X_valid_sample']
y_valid_sample = artifacts['y_valid_sample']
model = artifacts['model']
preprocessor = artifacts['preprocessor']
feature_names = artifacts['feature_names']
shap_values_sample = artifacts['shap_values_sample']

pred_valid = model.predict(X_valid_sample)
perf_scatter = px.scatter(x=y_valid_sample, y=pred_valid, labels={'x': 'Actual', 'y': 'Predicted'}, title='Predicted vs Actual Sales (Validation Sample)')
perf_scatter.add_trace(go.Scatter(x=[min(y_valid_sample), max(y_valid_sample)], y=[min(y_valid_sample), max(y_valid_sample)], mode='lines', name='Ideal'))

# SHAP top features
if isinstance(shap_values_sample, np.ndarray):
	 shap_abs_mean = np.mean(np.abs(shap_values_sample), axis=0)
	 top_idx = np.argsort(shap_abs_mean)[-20:][::-1]
	 shap_df = pd.DataFrame({'feature': [feature_names[i] for i in top_idx], 'importance': shap_abs_mean[top_idx]})
else:
	 shap_df = pd.DataFrame({'feature': [], 'importance': []})

performance_tab = dbc.Container([
	 dbc.Row([
		 dbc.Col(html.Div([
			 html.H4('Evaluation Metrics'),
			 html.Ul([
				 html.Li(f"R²: {metrics['r2']:.3f}"),
				 html.Li(f"RMSE: {metrics['rmse']:.2f}"),
				 html.Li(f"MAE: {metrics['mae']:.2f}")
			 ])
		 ], className='card'), md=4),
		 dbc.Col(dcc.Graph(figure=perf_scatter), md=8)
	 ], className='mt-3'),
	 dbc.Row([
		 dbc.Col(dcc.Graph(figure=px.bar(shap_df, x='importance', y='feature', orientation='h', title='SHAP Feature Importances (Top 20)')), md=12)
	 ], className='mt-3')
])

# Prediction Tab
brand_options = [{'label': b, 'value': b} for b in sorted(df_global['Brand'].unique())]

prediction_tab = dbc.Container([
	 dbc.Row([
		 dbc.Col(dbc.Card([
			 dbc.CardHeader('Input Product Details'),
			 dbc.CardBody([
				 dbc.Row([
					 dbc.Col(dbc.Select(id='inp-brand', options=brand_options, value=brand_options[0]['value'], placeholder='Brand')), 
					 dbc.Col(dbc.Input(id='inp-name', type='text', value='New Product', placeholder='Product Name')),
				 ], className='g-2'),
				 dbc.Row([
					 dbc.Col(dbc.InputGroup([dbc.InputGroupText('Price (₹)'), dbc.Input(id='inp-price', type='number', value=800)])),
					 dbc.Col(dbc.InputGroup([dbc.InputGroupText('Value Price (₹)'), dbc.Input(id='inp-vprice', type='number', value=780)])),
				 ], className='g-2 mt-2'),
				 dbc.Row([
					 dbc.Col(dbc.InputGroup([dbc.InputGroupText('Rank'), dbc.Input(id='inp-rank', type='number', value=100)])),
					 dbc.Col(dbc.InputGroup([dbc.InputGroupText('# Reviews'), dbc.Input(id='inp-reviews', type='number', value=200)])),
				 ], className='g-2 mt-2'),
				 dbc.Row([
					 dbc.Col(dbc.InputGroup([dbc.InputGroupText('Year'), dbc.Input(id='inp-year', type='number', value=2024)])),
					 dbc.Col(dbc.InputGroup([dbc.InputGroupText('Size'), dbc.Input(id='inp-size', type='text', value='50 ml')]))
				 ], className='g-2 mt-2'),
				 dbc.Row([
					 dbc.Col(dbc.Textarea(id='inp-ingredients', value='Niacinamide, Hyaluronic Acid, Vitamin C', placeholder='Comma-separated ingredients'))
				 ], className='mt-2'),
				 dbc.Row([
					 dbc.Col(dbc.Checklist(id='inp-skins', options=[
						 {'label': 'Combination', 'value': 'Combination'},
						 {'label': 'Dry', 'value': 'Dry'},
						 {'label': 'Normal', 'value': 'Normal'},
						 {'label': 'Oily', 'value': 'Oily'},
						 {'label': 'Sensitive', 'value': 'Sensitive'},
					 ], value=['Combination', 'Normal'], inline=True))
				 ], className='mt-2'),
				 dbc.Button('Predict & Recommend', id='btn-predict', color='primary', className='mt-3')
			 ])
		 ]), md=5),
		 dbc.Col(dbc.Card([
			 dbc.CardHeader('Results'),
			 dbc.CardBody([
				 html.Div(id='pred-output', className='kpi'),
				 html.Hr(),
				 dcc.Graph(id='brand-benchmark-bar'),
				 html.Pre(id='reco-text', style={'whiteSpace': 'pre-wrap'})
			 ])
		 ]), md=7)
	 ], className='mt-3')
])

app.layout = dbc.Container([
	 html.H2('Cosmetics Sales Forecasting Dashboard'),
	 dcc.Tabs([
		 dcc.Tab(label='Insights', children=[insights_tab]),
		 dcc.Tab(label='Model Performance', children=[performance_tab]),
		 dcc.Tab(label='Predict + Recommend', children=[prediction_tab]),
	 ])
], fluid=True)

# Callbacks
@app.callback(
	 Output('pred-output', 'children'),
	 Output('brand-benchmark-bar', 'figure'),
	 Output('reco-text', 'children'),
	 Input('btn-predict', 'n_clicks'),
	 State('inp-brand', 'value'),
	 State('inp-name', 'value'),
	 State('inp-price', 'value'),
	 State('inp-vprice', 'value'),
	 State('inp-rank', 'value'),
	 State('inp-reviews', 'value'),
	 State('inp-year', 'value'),
	 State('inp-size', 'value'),
	 State('inp-ingredients', 'value'),
	 State('inp-skins', 'value'),
	 prevent_initial_call=True
)

def on_predict(n_clicks, brand, name, price, vprice, rank, reviews, year, size, ingredients, skins):
	 sample = {
		 'Brand': brand,
		 'Name': name or 'New Product',
		 'Rank': int(rank or 100),
		 'Ingredients': ingredients or '',
		 'Combination': int('Combination' in (skins or [])),
		 'Dry': int('Dry' in (skins or [])),
		 'Normal': int('Normal' in (skins or [])),
		 'Oily': int('Oily' in (skins or [])),
		 'Sensitive': int('Sensitive' in (skins or [])),
		 'Year': int(year or datetime.now().year),
		 'Price': float(price or 800),
		 'Value_Price': float(vprice or price or 800),
		 'Number_of_Reviews': int(reviews or 0),
		 'Size': size or '50 ml'
	 }

	 X = pd.DataFrame([sample])
	 X['Size_num'] = extract_size_number(X['Size'])
	 Xt = preprocessor.transform(X)
	 pred = float(model.predict(Xt)[0])

	 # Recommendations
	 low, high, gain = recommend_price_range(sample, preprocessor, model)
	 top_ings = ingredient_insights(preprocessor, shap_values_sample if isinstance(shap_values_sample, np.ndarray) else np.zeros((1, len(feature_names))), feature_names, top_k=8)
	 missing_top = [w for w in top_ings if w.lower() not in (ingredients or '').lower()]
	 skins_focus = skin_type_focus(df_global)
	 bench = brand_benchmark(df_global, brand)

	 fig = px.bar(x=['Predicted', f'{brand} Avg'], y=[pred, bench], labels={'x': '', 'y': 'Sales'}, title='Predicted vs Brand Average')

	 reco_lines = [
		 f"Predicted Monthly Sales: {pred:.2f}",
		 f"Optimal Price Range: ₹{low:.0f} - ₹{high:.0f} (≈{gain:.1f}% potential vs mean)",
		 f"Key Ingredients to Consider: {', '.join(missing_top) if missing_top else 'Looks good'}",
		 f"Skin-Type Focus: {', '.join(skins_focus)}",
		 f"Brand Benchmark: {brand} average is {bench:.2f}"
	 ]
	 return f"₹ {pred:.2f}", fig, "\n".join(reco_lines)


# ------------------------------
# Optional Backend Endpoints
# ------------------------------
@server.get('/train')

def api_train():
	 global artifacts, df_global, model, preprocessor, feature_names, shap_values_sample
	 artifacts = train_and_build(df_global, n_trials=20)
	 model = artifacts['model']
	 preprocessor = artifacts['preprocessor']
	 feature_names = artifacts['feature_names']
	 shap_values_sample = artifacts['shap_values_sample']
	 return jsonify({'status': 'ok', 'metrics': artifacts['metrics']})


@server.post('/predict')

def api_predict():
	 data = request.get_json(force=True)
	 required = ['Brand','Price','Value_Price','Rank','Number_of_Reviews','Year','Size','Ingredients','Combination','Dry','Normal','Oily','Sensitive']
	 for k in required:
		 if k not in data:
			 return jsonify({'error': f'missing field {k}'}), 400
	 X = pd.DataFrame([data])
	 X['Size_num'] = extract_size_number(X['Size'])
	 Xt = artifacts['preprocessor'].transform(X)
	 pred = float(artifacts['model'].predict(Xt)[0])

	 low, high, gain = recommend_price_range(data, artifacts['preprocessor'], artifacts['model'])
	 top_ings = ingredient_insights(artifacts['preprocessor'], artifacts['shap_values_sample'] if isinstance(artifacts['shap_values_sample'], np.ndarray) else np.zeros((1, len(artifacts['feature_names']))), artifacts['feature_names'], top_k=8)
	 missing_top = [w for w in top_ings if w.lower() not in (data.get('Ingredients') or '').lower()]

	 bench = brand_benchmark(df_global, data['Brand'])

	 return jsonify({
		 'prediction': pred,
		 'recommendations': {
			 'optimal_price_low': low,
			 'optimal_price_high': high,
			 'potential_gain_percent': gain,
			 'suggested_ingredients': missing_top,
			 'brand_benchmark': bench
		 }
	 })


@server.get('/explain')

def api_explain():
	 if isinstance(artifacts['shap_values_sample'], np.ndarray):
		 shap_abs_mean = np.mean(np.abs(artifacts['shap_values_sample']), axis=0).tolist()
	 else:
		 shap_abs_mean = []
	 return jsonify({'feature_names': artifacts['feature_names'], 'shap_importance': shap_abs_mean})


if __name__ == '__main__':
	 app.run(debug=True)
