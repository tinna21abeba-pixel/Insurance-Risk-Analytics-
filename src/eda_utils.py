import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Tuple, Optional
from scipy import stats
import warnings
warnings.filterwarnings('ignore')


class InsuranceEDA:
    def __init__(self, df: pd.DataFrame, kpi_columns: Optional[List[str]] = None):
        self.df = df.copy()
        self.kpi_columns = kpi_columns or ['TotalPremium', 'TotalClaims']
        self._validate_kpi_columns()

    def _validate_kpi_columns(self) -> None:
        missing = [col for col in self.kpi_columns if col not in self.df.columns]
        if missing:
            raise ValueError(f"KPI columns not found in data: {missing}")

    def get_data_quality_summary(self) -> pd.DataFrame:
        summary = pd.DataFrame({
            'dtype': self.df.dtypes,
            'non_null_count': self.df.count(),
            'null_count': self.df.isnull().sum(),
            'null_percentage': (self.df.isnull().sum() / len(self.df) * 100).round(2),
            'unique_count': self.df.nunique(),
            'sample_value': self.df.iloc[0] if len(self.df) > 0 else None
        })
        return summary.sort_values('null_percentage', ascending=False)

    def get_descriptive_statistics(self, numeric_only: bool = True) -> pd.DataFrame:
        df_subset = self.df.select_dtypes(include=[np.number]) if numeric_only else self.df
        return df_subset.describe().T

    def calculate_grouped_kpis(self, groupby_cols: List[str], kpis: Optional[List[str]] = None) -> pd.DataFrame:
        kpis = kpis or []
        grouped = self.df.groupby(groupby_cols).agg({
            'TotalPremium': ['sum', 'mean', 'count'],
            'TotalClaims': ['sum', 'mean']
        }).reset_index()
        grouped.columns = ['_'.join(col).strip('_') if col[1] else col[0] for col in grouped.columns.values]
        grouped['Loss_Ratio'] = (grouped['TotalClaims_sum'] / grouped['TotalPremium_sum']).replace([np.inf, -np.inf], np.nan)
        grouped['Margin_Total'] = (grouped['TotalPremium_sum'] - grouped['TotalClaims_sum'])
        grouped['Margin_Per_Policy'] = (grouped['Margin_Total'] / grouped['TotalPremium_count'])
        for kpi in kpis:
            if kpi in self.df.columns:
                grouped[f'{kpi}_mean'] = self.df.groupby(groupby_cols)[kpi].mean().values
        return grouped

    def get_loss_ratio_by_dimension(self, dimension: str) -> pd.DataFrame:
        return self.calculate_grouped_kpis([dimension])[[dimension, 'Loss_Ratio', 'TotalPremium_count', 'Margin_Per_Policy']].sort_values('Loss_Ratio', ascending=False)

    def detect_outliers_iqr(self, column: str, multiplier: float = 1.5) -> Dict[str, any]:
        if column not in self.df.columns:
            raise ValueError(f"Column '{column}' not found in dataset")
        Q1 = self.df[column].quantile(0.25)
        Q3 = self.df[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - multiplier * IQR
        upper_bound = Q3 + multiplier * IQR
        outlier_mask = (self.df[column] < lower_bound) | (self.df[column] > upper_bound)
        return {
            'column': column,
            'Q1': Q1,
            'Q3': Q3,
            'IQR': IQR,
            'lower_bound': lower_bound,
            'upper_bound': upper_bound,
            'outlier_count': outlier_mask.sum(),
            'outlier_percentage': (outlier_mask.sum() / len(self.df) * 100).round(2),
            'outlier_indices': self.df[outlier_mask].index.tolist()
        }

    def detect_outliers_percentile(self, column: str, lower_pct: float = 2.5, upper_pct: float = 97.5) -> Dict[str, any]:
        lower_bound = self.df[column].quantile(lower_pct / 100)
        upper_bound = self.df[column].quantile(upper_pct / 100)
        outlier_mask = (self.df[column] < lower_bound) | (self.df[column] > upper_bound)
        return {
            'column': column,
            'lower_bound': lower_bound,
            'upper_bound': upper_bound,
            'lower_percentile': lower_pct,
            'upper_percentile': upper_pct,
            'outlier_count': outlier_mask.sum(),
            'outlier_percentage': (outlier_mask.sum() / len(self.df) * 100).round(2)
        }

    def comprehensive_outlier_report(self, columns: Optional[List[str]] = None) -> pd.DataFrame:
        columns = columns or ['TotalClaims', 'CustomValueEstimate']
        results = []
        for col in columns:
            if col not in self.df.select_dtypes(include=[np.number]).columns:
                continue
            iqr_result = self.detect_outliers_iqr(col)
            pct_result = self.detect_outliers_percentile(col)
            results.append({
                'Column': col,
                'IQR_Outliers': iqr_result['outlier_count'],
                'IQR_Outlier_Pct': iqr_result['outlier_percentage'],
                'IQR_Lower': round(iqr_result['lower_bound'], 2),
                'IQR_Upper': round(iqr_result['upper_bound'], 2),
                'Pct_Outliers': pct_result['outlier_count'],
                'Pct_Outlier_Pct': pct_result['outlier_percentage'],
                'Pct_Lower': round(pct_result['lower_bound'], 2),
                'Pct_Upper': round(pct_result['upper_bound'], 2)
            })
        return pd.DataFrame(results)

    def analyze_temporal_trends(self, date_column: str = 'TransactionMonth', kpi: str = 'TotalClaims') -> pd.DataFrame:
        if date_column not in self.df.columns:
            raise ValueError(f"Date column '{date_column}' not found")
        df_temp = self.df.copy()
        df_temp[date_column] = pd.to_datetime(df_temp[date_column], errors='coerce')
        df_temp = df_temp.dropna(subset=[date_column])
        df_temp['Has_Claim'] = (df_temp['TotalClaims'] > 0).astype(int)
        monthly = df_temp.groupby(df_temp[date_column].dt.to_period('M')).agg({
            'PolicyID': 'count',
            'Has_Claim': ['sum', 'mean'],
            'TotalPremium': 'sum',
            'TotalClaims': 'sum'
        }).reset_index()
        monthly.columns = ['Month', 'Policy_Count', 'Claim_Count', 'Claim_Frequency', 'Premium_Total', 'Claims_Total']
        monthly['Loss_Ratio'] = monthly['Claims_Total'] / monthly['Premium_Total']
        monthly['Severity'] = monthly['Claims_Total'] / monthly['Claim_Count'].replace(0, np.nan)
        monthly['Month_Str'] = monthly['Month'].astype(str)
        return monthly.sort_values('Month')

    def plot_temporal_kpis(self, date_column: str = 'TransactionMonth', figsize: Tuple[int, int] = (14, 6)) -> plt.Figure:
        trends = self.analyze_temporal_trends(date_column)
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        fig.suptitle('Temporal Trends in Insurance Portfolio (Feb 2014 - Aug 2015)', fontsize=16, fontweight='bold')
        axes[0, 0].plot(trends['Month_Str'], trends['Claim_Frequency'], marker='o', linewidth=2, color='#2E86AB')
        axes[0, 0].set_title('Claim Frequency (%)')
        axes[0, 0].tick_params(axis='x', rotation=45)
        axes[0, 0].grid(alpha=0.3)
        axes[0, 1].plot(trends['Month_Str'], trends['Loss_Ratio'] * 100, marker='s', linewidth=2, color='#A23B72')
        axes[0, 1].set_title('Loss Ratio (%)')
        axes[0, 1].tick_params(axis='x', rotation=45)
        axes[0, 1].grid(alpha=0.3)
        axes[1, 0].bar(trends['Month_Str'], trends['Premium_Total'], label='Premium', alpha=0.7, color='#06A77D')
        axes[1, 0].bar(trends['Month_Str'], trends['Claims_Total'], label='Claims', alpha=0.7, color='#F18F01')
        axes[1, 0].set_title('Premium vs Claims (Monthly)')
        axes[1, 0].tick_params(axis='x', rotation=45)
        axes[1, 0].legend()
        axes[1, 0].grid(axis='y', alpha=0.3)
        axes[1, 1].plot(trends['Month_Str'], trends['Severity'], marker='^', linewidth=2, color='#C73E1D')
        axes[1, 1].set_title('Average Claim Severity (ZAR)')
        axes[1, 1].tick_params(axis='x', rotation=45)
        axes[1, 1].grid(alpha=0.3)
        plt.tight_layout()
        return fig

    def plot_geographic_risk_heatmap(self, province_col: str = 'Province', postal_col: str = 'PostalCode', figsize: Tuple[int, int] = (12, 8)) -> plt.Figure:
        geo_kpis = self.calculate_grouped_kpis([province_col])
        fig, ax = plt.subplots(figsize=figsize)
        geo_kpis = geo_kpis.sort_values('Loss_Ratio')
        colors = plt.cm.RdYlGn_r(geo_kpis['Loss_Ratio'].values)
        bars = ax.barh(geo_kpis[province_col], geo_kpis['Loss_Ratio'], color=colors, edgecolor='black')
        ax.set_xlabel('Loss Ratio')
        ax.set_title('Provincial Risk Profile: Loss Ratio by Province')
        ax.grid(axis='x', alpha=0.3)
        for bar, ratio in zip(bars, geo_kpis['Loss_Ratio']):
            if pd.notna(ratio):
                ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2, f'{ratio:.1%}', va='center', fontsize=9)
        plt.tight_layout()
        return fig

    def plot_vehicle_risk_scatter(self, vehicle_col: str = 'VehicleType', figsize: Tuple[int, int] = (10, 6)) -> plt.Figure:
        plot_df = self.df.sample(min(5000, len(self.df)), random_state=42).copy()
        plot_df['Loss_Ratio'] = plot_df['TotalClaims'] / plot_df['TotalPremium']
        plot_df['Loss_Ratio'] = plot_df['Loss_Ratio'].clip(0, 3)
        fig, ax = plt.subplots(figsize=figsize)
        scatter = ax.scatter(plot_df['TotalPremium'], plot_df['TotalClaims'], c=plot_df['Loss_Ratio'], cmap='RdYlGn_r', alpha=0.6, s=30, edgecolors='black', linewidth=0.3)
        ax.set_xlabel('Total Premium (ZAR)')
        ax.set_ylabel('Total Claims (ZAR)')
        ax.set_title('Premium vs Claims: Risk Distribution by Policy')
        ax.grid(alpha=0.3)
        max_val = max(plot_df['TotalPremium'].max(), plot_df['TotalClaims'].max())
        ax.plot([0, max_val], [0, max_val], 'r--', alpha=0.5, label='Break-even (LR=100%)')
        ax.legend()
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Loss Ratio')
        plt.tight_layout()
        return fig

    def plot_gender_claim_distribution(self, gender_col: str = 'Gender', figsize: Tuple[int, int] = (8, 5)) -> plt.Figure:
        if gender_col not in self.df.columns:
            raise ValueError(f"Column '{gender_col}' not found")
        gender_stats = self.df.groupby(gender_col).agg({
            'PolicyID': 'count',
            'TotalClaims': lambda x: (x > 0).sum(),
            'TotalPremium': 'sum',
            'TotalClaims_sum': 'sum'
        }).reset_index()
        gender_stats['Claim_Frequency'] = gender_stats['TotalClaims'] / gender_stats['PolicyID']
        gender_stats['Avg_Severity'] = gender_stats['TotalClaims_sum'] / gender_stats['TotalClaims'].replace(0, np.nan)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        ax1.bar(gender_stats[gender_col], gender_stats['Claim_Frequency'] * 100, color=['#3498db', '#e74c3c', '#9b59b6'][:len(gender_stats)], edgecolor='black')
        ax1.set_ylabel('Claim Frequency (%)')
        ax1.set_title('Claim Frequency by Gender')
        ax1.grid(axis='y', alpha=0.3)
        ax2.bar(gender_stats[gender_col], gender_stats['Avg_Severity'], color=['#2ecc71', '#f39c12', '#1abc9c'][:len(gender_stats)], edgecolor='black')
        ax2.set_ylabel('Average Claim Amount (ZAR)')
        ax2.set_title('Claim Severity by Gender')
        ax2.grid(axis='y', alpha=0.3)
        plt.suptitle('Gender-Based Risk Analysis', fontweight='bold', y=1.02)
        plt.tight_layout()
        return fig
