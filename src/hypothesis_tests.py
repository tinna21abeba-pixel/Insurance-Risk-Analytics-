import pandas as pd
import numpy as np
from scipy import stats
from typing import List, Dict, Tuple, Union, Optional
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')


@dataclass
class HypothesisResult:
    hypothesis_id: str
    hypothesis_description: str
    kpi_tested: str
    test_used: str
    statistic: float
    p_value: float
    alpha: float
    decision: str
    group_a_stats: Dict[str, float]
    group_b_stats: Dict[str, float]
    business_interpretation: Optional[str] = None


class InsuranceHypothesisTester:
    def __init__(self, df: pd.DataFrame, alpha: float = 0.05):
        self.df = df.copy()
        self.alpha = alpha
        self.results: List[HypothesisResult] = []

    def _two_sample_ttest(self, group_a: pd.Series, group_b: pd.Series, equal_var: bool = False) -> Tuple[float, float]:
        return stats.ttest_ind(group_a.dropna(), group_b.dropna(), equal_var=equal_var, nan_policy='omit')

    def _chi_squared_test(self, contingency_table: pd.DataFrame) -> Tuple[float, float]:
        return stats.chi2_contingency(contingency_table)[:2]

    def _z_test_proportions(self, count_a: int, n_a: int, count_b: int, n_b: int) -> Tuple[float, float]:
        prop_a = count_a / n_a
        prop_b = count_b / n_b
        prop_pooled = (count_a + count_b) / (n_a + n_b)
        se = np.sqrt(prop_pooled * (1 - prop_pooled) * (1/n_a + 1/n_b))
        if se == 0:
            return 0, 1.0
        z_stat = (prop_a - prop_b) / se
        p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))
        return z_stat, p_value

    def test_claim_severity_by_category(self, category_col: str, category_a: str, category_b: str, hypothesis_id: str, description: str) -> HypothesisResult:
        df_claims = self.df[self.df['TotalClaims'] > 0].copy()
        if category_col not in df_claims.columns:
            raise ValueError(f"Column '{category_col}' not found")
        group_a = df_claims[df_claims[category_col] == category_a]['TotalClaims']
        group_b = df_claims[df_claims[category_col] == category_b]['TotalClaims']
        if len(group_a) < 2 or len(group_b) < 2:
            return HypothesisResult(
                hypothesis_id=hypothesis_id,
                hypothesis_description=description,
                kpi_tested='Claim Severity',
                test_used='Insufficient Data',
                statistic=np.nan,
                p_value=1.0,
                alpha=self.alpha,
                decision='Fail to Reject H₀',
                group_a_stats={'n': len(group_a), 'mean': group_a.mean() if len(group_a) > 0 else np.nan},
                group_b_stats={'n': len(group_b), 'mean': group_b.mean() if len(group_b) > 0 else np.nan},
                business_interpretation="Insufficient claim data for reliable comparison."
            )
        t_stat, p_value = self._two_sample_ttest(group_a, group_b, equal_var=False)
        decision = 'Reject H₀' if p_value < self.alpha else 'Fail to Reject H₀'
        pooled_std = np.sqrt(((len(group_a)-1)*group_a.std()**2 + (len(group_b)-1)*group_b.std()**2) / (len(group_a) + len(group_b) - 2))
        cohens_d = (group_a.mean() - group_b.mean()) / pooled_std if pooled_std > 0 else 0
        result = HypothesisResult(
            hypothesis_id=hypothesis_id,
            hypothesis_description=description,
            kpi_tested='Claim Severity',
            test_used="Welch's t-test (unequal variance)",
            statistic=round(t_stat, 4),
            p_value=round(p_value, 6),
            alpha=self.alpha,
            decision=decision,
            group_a_stats={'n': len(group_a), 'mean': round(group_a.mean(), 2), 'std': round(group_a.std(), 2)},
            group_b_stats={'n': len(group_b), 'mean': round(group_b.mean(), 2), 'std': round(group_b.std(), 2)},
            business_interpretation=self._format_severity_interpretation(category_col, category_a, category_b, group_a.mean(), group_b.mean(), p_value, cohens_d, decision)
        )
        self.results.append(result)
        return result

    def test_claim_frequency_by_gender(self, gender_col: str = 'Gender', hypothesis_id: str = 'H0_GENDER_FREQ', description: str = "No difference in Claim Frequency between Women and Men") -> HypothesisResult:
        if gender_col not in self.df.columns:
            raise ValueError(f"Column '{gender_col}' not found")
        self.df['Has_Claim'] = (self.df['TotalClaims'] > 0).astype(int)
        contingency = pd.crosstab(self.df[gender_col], self.df['Has_Claim'])
        if contingency.shape != (2, 2):
            return HypothesisResult(hypothesis_id=hypothesis_id, hypothesis_description=description, kpi_tested='Claim Frequency', test_used='Insufficient Categories', statistic=np.nan, p_value=1.0, alpha=self.alpha, decision='Fail to Reject H₀', group_a_stats={}, group_b_stats={}, business_interpretation="Gender categories incomplete for chi-squared test.")
        chi2_stat, p_value = self._chi_squared_test(contingency)
        decision = 'Reject H₀' if p_value < self.alpha else 'Fail to Reject H₀'
        prop_female = contingency.iloc[0, 1] / contingency.iloc[0].sum()
        prop_male = contingency.iloc[1, 1] / contingency.iloc[1].sum()
        result = HypothesisResult(
            hypothesis_id=hypothesis_id,
            hypothesis_description=description,
            kpi_tested='Claim Frequency',
            test_used='Chi-Squared Test of Independence',
            statistic=round(chi2_stat, 4),
            p_value=round(p_value, 6),
            alpha=self.alpha,
            decision=decision,
            group_a_stats={'category': contingency.index[0], 'n': int(contingency.iloc[0].sum()), 'claim_rate': round(prop_female * 100, 2)},
            group_b_stats={'category': contingency.index[1], 'n': int(contingency.iloc[1].sum()), 'claim_rate': round(prop_male * 100, 2)},
            business_interpretation=self._format_frequency_interpretation(prop_female, prop_male, p_value, decision)
        )
        self.results.append(result)
        return result

    def test_margin_by_postal_code(self, postal_col: str = 'PostalCode', postal_a: str = None, postal_b: str = None, hypothesis_id: str = 'H0_POSTAL_MARGIN', description: str = "No difference in Margin between zip codes") -> HypothesisResult:
        if postal_col not in self.df.columns:
            raise ValueError(f"Column '{postal_col}' not found")
        df_margin = self.df.copy()
        df_margin['Margin'] = df_margin['TotalPremium'] - df_margin['TotalClaims']
        if postal_a is None or postal_b is None:
            postal_stats = df_margin.groupby(postal_col)['Margin'].agg(['mean', 'count']).reset_index()
            postal_stats = postal_stats[postal_stats['count'] >= 50]
            if len(postal_stats) < 2:
                return self._insufficient_data_result(hypothesis_id, description, 'Margin')
            postal_a = postal_stats.loc[postal_stats['mean'].idxmax(), postal_col]
            postal_b = postal_stats.loc[postal_stats['mean'].idxmin(), postal_col]
        group_a = df_margin[df_margin[postal_col] == postal_a]['Margin']
        group_b = df_margin[df_margin[postal_col] == postal_b]['Margin']
        if len(group_a) < 2 or len(group_b) < 2:
            return self._insufficient_data_result(hypothesis_id, description, 'Margin')
        t_stat, p_value = self._two_sample_ttest(group_a, group_b, equal_var=False)
        decision = 'Reject H₀' if p_value < self.alpha else 'Fail to Reject H₀'
        result = HypothesisResult(
            hypothesis_id=hypothesis_id,
            hypothesis_description=description,
            kpi_tested='Margin',
            test_used="Welch's t-test (unequal variance)",
            statistic=round(t_stat, 4),
            p_value=round(p_value, 6),
            alpha=self.alpha,
            decision=decision,
            group_a_stats={'postal_code': postal_a, 'n': len(group_a), 'mean_margin': round(group_a.mean(), 2)},
            group_b_stats={'postal_code': postal_b, 'n': len(group_b), 'mean_margin': round(group_b.mean(), 2)},
            business_interpretation=self._format_margin_interpretation(postal_a, postal_b, group_a.mean(), group_b.mean(), p_value, decision)
        )
        self.results.append(result)
        return result

    def _format_severity_interpretation(self, category_col: str, cat_a: str, cat_b: str, mean_a: float, mean_b: float, p_value: float, effect_size: float, decision: str) -> str:
        if decision == 'Fail to Reject H₀':
            return (f"Statistical analysis does not provide sufficient evidence (p={p_value:.4f}) to conclude that claim severity differs between {cat_a} and {cat_b} for {category_col}. Premium pricing can remain consistent across these segments.")
        direction = "higher" if mean_a > mean_b else "lower"
        diff_pct = abs(mean_a - mean_b) / mean_b * 100
        if abs(effect_size) < 0.2:
            effect_note = "(negligible practical significance)"
        elif abs(effect_size) < 0.5:
            effect_note = "(small practical significance)"
        elif abs(effect_size) < 0.8:
            effect_note = "(medium practical significance)"
        else:
            effect_note = "(large practical significance)"
        return (f"⚠️ STATISTICALLY SIGNIFICANT FINDING (p={p_value:.4f}): Claim severity in {cat_a} is {direction} than {cat_b} by {diff_pct:.1f}% {effect_note}. RECOMMENDATION: Consider adjusting risk-based premiums for {category_col}='{cat_a}' to reflect {direction} expected claim costs. This supports targeted pricing strategies.")

    def _format_frequency_interpretation(self, prop_a: float, prop_b: float, p_value: float, decision: str) -> str:
        if decision == 'Fail to Reject H₀':
            return (f"No statistically significant difference in claim frequency detected between groups (p={p_value:.4f}). Marketing campaigns can target both segments with similar risk expectations.")
        direction = "higher" if prop_a > prop_b else "lower"
        diff_pp = abs(prop_a - prop_b) * 100
        return (f"⚠️ STATISTICALLY SIGNIFICANT FINDING (p={p_value:.4f}): Claim frequency differs by {diff_pp:.2f} percentage points between groups. The group with {direction} frequency represents a {'higher-risk' if prop_a > prop_b else 'lower-risk'} segment. RECOMMENDATION: Prioritize marketing spend on the lower-frequency segment and consider risk-adjusted premium discounts to attract this favorable cohort.")

    def _format_margin_interpretation(self, postal_a: str, postal_b: str, margin_a: float, margin_b: float, p_value: float, decision: str) -> str:
        if decision == 'Fail to Reject H₀':
            return (f"Profit margins do not differ significantly between postal codes {postal_a} and {postal_b} (p={p_value:.4f}). Geographic pricing can remain uniform.")
        direction = "more profitable" if margin_a > margin_b else "less profitable"
        diff_amt = abs(margin_a - margin_b)
        return (f"⚠️ STATISTICALLY SIGNIFICANT FINDING (p={p_value:.4f}): Average policy margin in {postal_a} is ZAR {diff_amt:,.0f} {direction} than {postal_b}. RECOMMENDATION: Investigate operational or risk factors driving margin differences. Consider targeted retention strategies for high-margin postal codes and risk reassessment for low-margin areas.")

    def _insufficient_data_result(self, hypothesis_id: str, description: str, kpi: str) -> HypothesisResult:
        return HypothesisResult(hypothesis_id=hypothesis_id, hypothesis_description=description, kpi_tested=kpi, test_used='Insufficient Data', statistic=np.nan, p_value=1.0, alpha=self.alpha, decision='Fail to Reject H₀', group_a_stats={}, group_b_stats={}, business_interpretation="Sample size too small for reliable statistical inference. Collect more data before making segmentation decisions.")

    def get_results_dataframe(self) -> pd.DataFrame:
        if not self.results:
            return pd.DataFrame(columns=['Hypothesis_ID', 'KPI_Tested', 'Test_Used', 'Statistic', 'p_value', 'Decision'])
        records = []
        for r in self.results:
            records.append({'Hypothesis_ID': r.hypothesis_id, 'Hypothesis_Description': r.hypothesis_description, 'KPI_Tested': r.kpi_tested, 'Test_Used': r.test_used, 'Statistic': r.statistic, 'p_value': r.p_value, 'Alpha': r.alpha, 'Decision': r.decision, 'Group_A_Stats': str(r.group_a_stats), 'Group_B_Stats': str(r.group_b_stats), 'Business_Interpretation': r.business_interpretation})
        return pd.DataFrame(records)

    def print_executive_summary(self) -> None:
        if not self.results:
            print("No hypothesis tests have been executed yet.")
            return
        print("\n" + "="*80)
        print("📊 INSURANCE RISK HYPOTHESIS TESTING: EXECUTIVE SUMMARY")
        print("="*80)
        for r in self.results:
            status_icon = "✅" if r.decision == 'Reject H₀' else "⚪"
            print(f"\n{status_icon} {r.hypothesis_id}: {r.decision}")
            print(f"   KPI: {r.kpi_tested} | Test: {r.test_used}")
            print(f"   p-value: {r.p_value:.6f} (α={r.alpha})")
            if r.business_interpretation:
                print(f"   💡 {r.business_interpretation}")
        print("\n" + "="*80)