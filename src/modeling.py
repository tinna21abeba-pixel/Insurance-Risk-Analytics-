import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional, Union
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import xgboost as xgb
import shap
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')


class InsuranceRiskModeler:
    def __init__(self, target_column: str = 'TotalClaims', categorical_features: Optional[List[str]] = None, numerical_features: Optional[List[str]] = None, random_state: int = 42):
        self.target_column = target_column
        self.categorical_features = categorical_features or []
        self.numerical_features = numerical_features or []
        self.random_state = random_state
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None
        self.preprocessor = None
        self.feature_names = None

    def prepare_features(self, df: pd.DataFrame, exclude_columns: Optional[List[str]] = None) -> pd.DataFrame:
        exclude_columns = exclude_columns or [self.target_column, 'PolicyID', 'TransactionMonth']
        feature_cols = [col for col in df.columns if col not in exclude_columns and col != self.target_column]
        df_processed = df.copy()
        for col in feature_cols:
            if df_processed[col].dtype in ['int64', 'float64']:
                df_processed[col] = df_processed[col].fillna(df_processed[col].median())
            else:
                df_processed[col] = df_processed[col].fillna('Missing')
        return df_processed[feature_cols + [self.target_column]]

    def create_preprocessor(self, df: pd.DataFrame) -> ColumnTransformer:
        if not self.categorical_features and not self.numerical_features:
            numeric_types = ['int64', 'float64']
            self.numerical_features = [col for col in df.columns if df[col].dtype in numeric_types and col != self.target_column]
            self.categorical_features = [col for col in df.columns if col not in self.numerical_features and col != self.target_column]
        numerical_transformer = StandardScaler()
        categorical_transformer = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        preprocessor = ColumnTransformer(transformers=[('num', numerical_transformer, self.numerical_features), ('cat', categorical_transformer, self.categorical_features)], remainder='drop')
        return preprocessor

    def train_test_split_data(self, df: pd.DataFrame, test_size: float = 0.2, stratify_column: Optional[str] = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        X = df.drop(columns=[self.target_column])
        y = df[self.target_column]
        if self.target_column == 'TotalClaims':
            claim_mask = y > 0
            X = X[claim_mask]
            y = y[claim_mask]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=self.random_state, stratify=None)
        return X_train, X_test, y_train, y_test

    def train_model(self, model_name: str, X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series, hyperparams: Optional[Dict] = None) -> Dict[str, float]:
        if model_name == 'linear':
            model = LinearRegression()
        elif model_name == 'random_forest':
            model = RandomForestRegressor(n_estimators=hyperparams.get('n_estimators', 100) if hyperparams else 100, max_depth=hyperparams.get('max_depth', None) if hyperparams else None, random_state=self.random_state, n_jobs=-1)
        elif model_name == 'xgboost':
            model = xgb.XGBRegressor(n_estimators=hyperparams.get('n_estimators', 100) if hyperparams else 100, max_depth=hyperparams.get('max_depth', 6) if hyperparams else 6, learning_rate=hyperparams.get('learning_rate', 0.1) if hyperparams else 0.1, subsample=hyperparams.get('subsample', 0.8) if hyperparams else 0.8, random_state=self.random_state, n_jobs=-1, enable_categorical=True)
        else:
            raise ValueError(f"Unknown model: {model_name}")
        model.fit(X_train, y_train)
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        metrics = {
            'train_rmse': np.sqrt(mean_squared_error(y_train, y_pred_train)),
            'test_rmse': np.sqrt(mean_squared_error(y_test, y_pred_test)),
            'train_r2': r2_score(y_train, y_pred_train),
            'test_r2': r2_score(y_test, y_pred_test),
            'train_mae': mean_absolute_error(y_train, y_pred_train),
            'test_mae': mean_absolute_error(y_test, y_pred_test)
        }
        self.models[model_name] = {'model': model, 'metrics': metrics, 'predictions_test': y_pred_test}
        return metrics

    def compare_models(self, X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series, model_list: Optional[List[str]] = None) -> pd.DataFrame:
        model_list = model_list or ['linear', 'random_forest', 'xgboost']
        comparison_results = []
        for model_name in model_list:
            print(f"🔄 Training {model_name}...")
            metrics = self.train_model(model_name, X_train, y_train, X_test, y_test)
            metrics['model_name'] = model_name
            comparison_results.append(metrics)
        comparison_df = pd.DataFrame(comparison_results)
        comparison_df = comparison_df[['model_name', 'test_rmse', 'test_r2', 'test_mae', 'train_rmse', 'train_r2', 'train_mae']].round(4)
        best_idx = comparison_df['test_r2'].idxmax()
        self.best_model_name = comparison_df.loc[best_idx, 'model_name']
        self.best_model = self.models[self.best_model_name]['model']
        print(f"\n✅ Best model: {self.best_model_name} (Test R² = {comparison_df.loc[best_idx, 'test_r2']:.4f})")
        return comparison_df.sort_values('test_r2', ascending=False)

    def generate_shap_analysis(self, X_train: pd.DataFrame, X_test: pd.DataFrame, sample_size: int = 100, plot_type: str = 'summary') -> Dict[str, any]:
        if self.best_model is None:
            raise ValueError("No best model selected. Run compare_models() first.")
        X_background = X_train.sample(min(sample_size, len(X_train)), random_state=self.random_state)
        X_explain = X_test.sample(min(sample_size, len(X_test)), random_state=self.random_state)
        if self.best_model_name in ['random_forest', 'xgboost']:
            explainer = shap.TreeExplainer(self.best_model)
            shap_values = explainer.shap_values(X_explain)
        else:
            explainer = shap.LinearExplainer(self.best_model, X_background)
            shap_values = explainer.shap_values(X_explain)
        if isinstance(shap_values, list):
            shap_importance = np.mean([np.abs(sv).mean(axis=0) for sv in shap_values], axis=0)
        else:
            shap_importance = np.abs(shap_values).mean(axis=0)
        if hasattr(self.preprocessor, 'named_transformers_'):
            try:
                feature_names = (self.numerical_features + list(self.preprocessor.named_transformers_['cat'].get_feature_names_out(self.categorical_features)))
            except:
                feature_names = X_explain.columns.tolist()
        else:
            feature_names = X_explain.columns.tolist()
        importance_df = pd.DataFrame({'feature': feature_names, 'shap_importance': shap_importance}).sort_values('shap_importance', ascending=False).reset_index(drop=True)
        fig = None
        if plot_type == 'summary':
            fig = self._plot_shap_summary(shap_values, X_explain, feature_names)
        elif plot_type == 'bar':
            fig = self._plot_shap_bar(importance_df, top_n=10)
        return {'shap_values': shap_values, 'feature_importance': importance_df, 'top_features': importance_df.head(10)['feature'].tolist(), 'plot': fig, 'interpretation_guide': self._generate_shap_interpretation_guide(importance_df.head(10))}

    def _plot_shap_summary(self, shap_values, X_data, feature_names, max_display: int = 15) -> plt.Figure:
        plt.figure(figsize=(12, 8))
        shap.summary_plot(shap_values, X_data, feature_names=feature_names, max_display=max_display, show=False, plot_size=(12, 8))
        plt.title('SHAP Feature Impact on Predicted Claim Severity', fontsize=14, fontweight='bold')
        plt.tight_layout()
        fig = plt.gcf()
        plt.close()
        return fig

    def _plot_shap_bar(self, importance_df: pd.DataFrame, top_n: int = 10) -> plt.Figure:
        fig, ax = plt.subplots(figsize=(10, 6))
        top_features = importance_df.head(top_n).sort_values('shap_importance')
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(top_features)))
        ax.barh(top_features['feature'], top_features['shap_importance'], color=colors, edgecolor='black')
        ax.set_xlabel('Mean |SHAP Value| (Impact on Prediction)')
        ax.set_title(f'Top {top_n} Features Driving Claim Severity Predictions')
        ax.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        return fig

    def _generate_shap_interpretation_guide(self, top_features_df: pd.DataFrame) -> List[str]:
        interpretations = []
        for _, row in top_features_df.iterrows():
            feature = row['feature']
            importance = row['shap_importance']
            if any(keyword in feature.lower() for keyword in ['age', 'year', 'registration']):
                interp = (f"• {feature}: Higher values increase predicted claim severity. Interpretation: Older vehicles are associated with higher claim costs. PRICING ACTION: Apply age-based premium surcharges for vehicles >5 years.")
            elif any(keyword in feature.lower() for keyword in ['premium', 'cover', 'suminsured']):
                interp = (f"• {feature}: Strong positive relationship with predicted claims. Interpretation: Higher coverage amounts correlate with higher claim severity. PRICING ACTION: Ensure premium scaling is proportional to sum insured to maintain margin.")
            elif any(keyword in feature.lower() for keyword in ['vehicle', 'make', 'model']):
                interp = (f"• {feature}: Significant impact on risk prediction. Interpretation: Certain vehicle makes/models have systematically different risk profiles. PRICING ACTION: Create vehicle-tier risk categories for granular pricing.")
            elif any(keyword in feature.lower() for keyword in ['province', 'postal', 'location']):
                interp = (f"• {feature}: Geographic risk variation detected. Interpretation: Location is a key driver of claim severity. PRICING ACTION: Implement regional risk multipliers in the pricing engine.")
            else:
                interp = (f"• {feature}: SHAP importance = {importance:.4f}. Interpretation: This feature contributes meaningfully to risk prediction. PRICING ACTION: Include in feature engineering review for next model iteration.")
            interpretations.append(interp)
        return interpretations

    def calculate_risk_based_premium(self, claim_probability: float, predicted_severity: float, expense_loading_pct: float = 0.25, profit_margin_pct: float = 0.15) -> Dict[str, float]:
        pure_premium = claim_probability * predicted_severity
        premium_with_expenses = pure_premium * (1 + expense_loading_pct)
        final_premium = premium_with_expenses / (1 - profit_margin_pct)
        return {'pure_premium': round(pure_premium, 2), 'expense_loading': round(pure_premium * expense_loading_pct, 2), 'profit_component': round(final_premium - premium_with_expenses, 2), 'final_premium': round(final_premium, 2), 'effective_loss_ratio': round(pure_premium / final_premium, 4), 'margin_percentage': round((1 - pure_premium/final_premium) * 100, 2)}

    def generate_pricing_recommendations(self, shap_results: Dict, portfolio_avg_premium: float) -> List[str]:
        recommendations = []
        top_feature = shap_results['top_features'][0] if shap_results['top_features'] else 'Unknown'
        recommendations.append(f"1. FEATURE PRIORITIZATION: Focus underwriting guidelines on '{top_feature}', the strongest predictor of claim severity. Develop automated rules to flag high-risk values during quote generation.")
        recommendations.append("2. DYNAMIC PRICING ENGINE: Implement the dual-component formula: Premium = (P(claim) × Severity) + 25% Expenses + 15% Profit. This ensures premiums reflect true risk while maintaining target margins.")
        recommendations.append("3. LOW-RISK SEGMENT TARGETING: Use model predictions to identify policies with predicted severity < 50th percentile AND claim probability < 20%. Offer targeted discounts (5-10%) to attract this favorable segment.")
        recommendations.append(f"4. MARGIN PROTECTION: Monitor effective loss ratio (target: <70%). If predicted pure premium exceeds {portfolio_avg_premium * 0.7:.0f} ZAR, trigger manual underwriting review before quote approval.")
        recommendations.append("5. MODEL GOVERNANCE: Retrain models quarterly with new claim data. Track feature drift using SHAP value distributions to detect changing risk patterns early.")
        return recommendations

    def run_full_pipeline(self, df: pd.DataFrame, hyperparams: Optional[Dict] = None, generate_shap: bool = True) -> Dict[str, any]:
        print("🚀 Starting Insurance Risk Modeling Pipeline...")
        print("📊 Preparing features...")
        df_prepared = self.prepare_features(df)
        self.preprocessor = self.create_preprocessor(df_prepared.drop(columns=[self.target_column]))
        print("🔀 Splitting data (80/20)...")
        X_train_raw, X_test_raw, y_train, y_test = self.train_test_split_data(df_prepared)
        print("⚙️ Preprocessing features...")
        X_train = pd.DataFrame(self.preprocessor.fit_transform(X_train_raw), columns=self.preprocessor.get_feature_names_out())
        X_test = pd.DataFrame(self.preprocessor.transform(X_test_raw), columns=self.preprocessor.get_feature_names_out())
        self.feature_names = X_train.columns.tolist()
        print("🤖 Training and comparing models...")
        comparison_df = self.compare_models(X_train, y_train, X_test, y_test)
        shap_results = None
        if generate_shap:
            print("🔍 Generating SHAP interpretability analysis...")
            shap_results = self.generate_shap_analysis(X_train, X_test)
        print("💡 Generating pricing recommendations...")
        avg_premium = df['TotalPremium'].median()
        recommendations = self.generate_pricing_recommendations(shap_results or {}, avg_premium)
        pipeline_output = {'model_comparison': comparison_df, 'best_model_name': self.best_model_name, 'best_model': self.best_model, 'preprocessor': self.preprocessor, 'feature_names': self.feature_names, 'shap_analysis': shap_results, 'pricing_recommendations': recommendations, 'sample_pricing_calc': self.calculate_risk_based_premium(claim_probability=0.15, predicted_severity=5000)}
        print("✅ Pipeline complete!")
        return pipeline_output

    def save_model_artifacts(self, output_dir: str = 'models/', prefix: str = 'insurance_risk') -> Dict[str, str]:
        import os
        os.makedirs(output_dir, exist_ok=True)
        saved_files = {}
        if self.best_model:
            model_path = f"{output_dir}/{prefix}_best_model.joblib"
            joblib.dump(self.best_model, model_path)
            saved_files['best_model'] = model_path
        if self.preprocessor:
            prep_path = f"{output_dir}/{prefix}_preprocessor.joblib"
            joblib.dump(self.preprocessor, prep_path)
            saved_files['preprocessor'] = prep_path
        if self.feature_names:
            feat_path = f"{output_dir}/{prefix}_features.json"
            pd.DataFrame({'feature': self.feature_names}).to_json(feat_path, orient='records')
            saved_files['features'] = feat_path
        print(f"💾 Saved {len(saved_files)} artifacts to {output_dir}/")
        return saved_files