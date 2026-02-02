

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# Survival analysis imports
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test
from scipy import stats
from sklearn.preprocessing import StandardScaler

# Visualization imports
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.figure_factory as ff

# For automatic display
import webbrowser
import os

class EnhancedLiquidityFramework:
    """
    Enhanced liquidity forecasting framework with automatic graph display
    and comprehensive covariate integration.
    """
    
    def __init__(self, random_seed: int = 42, auto_display: bool = True):
        """
        Initialize the enhanced liquidity forecasting framework.
        
        Args:
            random_seed: Random seed for reproducibility
            auto_display: Whether to automatically display graphs
        """
        np.random.seed(random_seed)
        self.kmf = KaplanMeierFitter()
        self.cph = CoxPHFitter()
        self.portfolio_data = None
        self.survival_models = {}
        self.simulation_results = None
        self.liquidity_scores = {}
        self.auto_display = auto_display
        self.covariate_importance = {}
        
    def load_portfolio_data(self, data: pd.DataFrame):
        """
        Load portfolio data with enhanced covariate processing.
        
        Args:
            data: DataFrame with portfolio data including all covariates
        """
        required_columns = [
            'asset_id', 'vintage_year', 'sector', 'strategy', 
            'fund_size', 'time_to_exit', 'exited', 'market_conditions'
        ]
        
        for col in required_columns:
            if col not in data.columns:
                raise ValueError(f"Missing required column: {col}")
        
        self.portfolio_data = data.copy()
        self._enhance_preprocessing()
        
    def _enhance_preprocessing(self):
        """Enhanced preprocessing with comprehensive covariate engineering."""
        print("🔧 Processing covariates...")
        
        # Convert categorical variables to numeric while preserving labels
        self.sector_labels = {i: sector for i, sector in enumerate(self.portfolio_data['sector'].unique())}
        self.strategy_labels = {i: strategy for i, strategy in enumerate(self.portfolio_data['strategy'].unique())}
        self.market_labels = {i: market for i, market in enumerate(self.portfolio_data['market_conditions'].unique())}
        
        # Create encoded versions
        self.portfolio_data['sector_encoded'] = self.portfolio_data['sector'].astype('category').cat.codes
        self.portfolio_data['strategy_encoded'] = self.portfolio_data['strategy'].astype('category').cat.codes
        self.portfolio_data['market_encoded'] = self.portfolio_data['market_conditions'].astype('category').cat.codes
        
        # Log transform fund size for better modeling
        self.portfolio_data['log_fund_size'] = np.log(self.portfolio_data['fund_size'])
        
        # Create interaction terms
        self.portfolio_data['vintage_strategy'] = (
            self.portfolio_data['vintage_year'] * self.portfolio_data['strategy_encoded']
        )
        self.portfolio_data['sector_market'] = (
            self.portfolio_data['sector_encoded'] * self.portfolio_data['market_encoded']
        )
        
        # Normalize vintage year (center around 2015)
        self.portfolio_data['vintage_normalized'] = self.portfolio_data['vintage_year'] - 2015
        
        print(f"✅ Processed {len(self.portfolio_data)} assets")
        print(f"   Sectors: {list(self.sector_labels.values())}")
        print(f"   Strategies: {list(self.strategy_labels.values())}")
        print(f"   Market Conditions: {list(self.market_labels.values())}")
        
    def fit_enhanced_survival_models(self):
        """Fit enhanced survival models with all covariates."""
        if self.portfolio_data is None:
            raise ValueError("Portfolio data not loaded. Call load_portfolio_data() first.")
        
        print("\n📈 Fitting enhanced survival models...")
        
        # 1. Kaplan-Meier model for overall survival
        print("   - Fitting Kaplan-Meier model...")
        self.kmf.fit(
            durations=self.portfolio_data['time_to_exit'],
            event_observed=self.portfolio_data['exited'],
            label='Overall Portfolio'
        )
        self.survival_models['kaplan_meier'] = self.kmf
        
        # 2. Kaplan-Meier by key covariates
        self._fit_km_by_covariates()
        
        # 3. Enhanced Cox PH model with all covariates
        print("   - Fitting Cox proportional hazards model...")
        covariate_cols = [
            'vintage_normalized', 'sector_encoded', 'strategy_encoded', 
            'log_fund_size', 'market_encoded', 'vintage_strategy', 'sector_market'
        ]
        
        # Prepare data for Cox model
        cox_data = self.portfolio_data[covariate_cols + ['time_to_exit', 'exited']].copy()
        cox_data = cox_data.dropna()
        
        if len(cox_data) > 0:
            self.cph.fit(
                cox_data,
                duration_col='time_to_exit',
                event_col='exited',
                show_progress=False
            )
            self.survival_models['cox_ph'] = self.cph
            
            # Extract covariate importance
            self._extract_covariate_importance()
        
        print("✅ Survival models fitted successfully")
        
    def _fit_km_by_covariates(self):
        """Fit Kaplan-Meier models by key covariates."""
        self.km_by_covariate = {}
        
        # By vintage year groups
        self.portfolio_data['vintage_group'] = pd.cut(
            self.portfolio_data['vintage_year'], 
            bins=[2000, 2008, 2012, 2016, 2020, 2025],
            labels=['2000-2008', '2009-2012', '2013-2016', '2017-2020', '2021-2025']
        )
        
        for group in self.portfolio_data['vintage_group'].cat.categories:
            if pd.notna(group):
                group_data = self.portfolio_data[self.portfolio_data['vintage_group'] == group]
                if len(group_data) > 0:
                    kmf_group = KaplanMeierFitter()
                    kmf_group.fit(
                        durations=group_data['time_to_exit'],
                        event_observed=group_data['exited'],
                        label=f'Vintage {group}'
                    )
                    self.km_by_covariate[f'vintage_{group}'] = kmf_group
        
        # By strategy
        for strategy in self.portfolio_data['strategy'].unique():
            strategy_data = self.portfolio_data[self.portfolio_data['strategy'] == strategy]
            if len(strategy_data) > 0:
                kmf_strategy = KaplanMeierFitter()
                kmf_strategy.fit(
                    durations=strategy_data['time_to_exit'],
                    event_observed=strategy_data['exited'],
                    label=f'{strategy}'
                )
                self.km_by_covariate[f'strategy_{strategy}'] = kmf_strategy
        
        # By sector
        for sector in self.portfolio_data['sector'].unique():
            sector_data = self.portfolio_data[self.portfolio_data['sector'] == sector]
            if len(sector_data) > 0:
                kmf_sector = KaplanMeierFitter()
                kmf_sector.fit(
                    durations=sector_data['time_to_exit'],
                    event_observed=sector_data['exited'],
                    label=f'{sector}'
                )
                self.km_by_covariate[f'sector_{sector}'] = kmf_sector
    
    def _extract_covariate_importance(self):
        """Extract and store covariate importance from Cox model."""
        if 'cox_ph' in self.survival_models:
            summary = self.cph.print_summary()
            covariate_names = [
                'Vintage Year', 'Sector', 'Strategy', 
                'Fund Size (log)', 'Market Conditions', 
                'Vintage×Strategy', 'Sector×Market'
            ]
            
            hazard_ratios = self.cph.hazard_ratios_
            conf_int = self.cph.confidence_intervals_
            
            self.covariate_importance = {
                'covariates': covariate_names,
                'hazard_ratios': hazard_ratios.values,
                'ci_lower': conf_int.iloc[:, 0].values,
                'ci_upper': conf_int.iloc[:, 1].values
            }
    
    def display_survival_curves(self):
        """Display comprehensive survival curves with automatic popup."""
        print("\n📊 Generating survival curves...")
        
        # Create comprehensive survival curves plot
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[
                'Survival by Vintage Year',
                'Survival by Strategy', 
                'Survival by Sector',
                'Covariate Importance (Hazard Ratios)'
            ],
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"type": "bar"}]]
        )
        
        colors = px.colors.qualitative.Set1
        
        # Plot by vintage year
        for i, (key, kmf) in enumerate([(k, v) for k, v in self.km_by_covariate.items() if k.startswith('vintage_')]):
            fig.add_trace(
                go.Scatter(
                    x=kmf.survival_function_.index,
                    y=kmf.survival_function_.values.flatten(),
                    mode='lines',
                    name=kmf._label,
                    line=dict(color=colors[i % len(colors)], width=3),
                    hovertemplate='Time: %{x:.1f} years<br>Survival: %{y:.2%}<extra></extra>'
                ),
                row=1, col=1
            )
        
        # Plot by strategy
        for i, (key, kmf) in enumerate([(k, v) for k, v in self.km_by_covariate.items() if k.startswith('strategy_')]):
            fig.add_trace(
                go.Scatter(
                    x=kmf.survival_function_.index,
                    y=kmf.survival_function_.values.flatten(),
                    mode='lines',
                    name=kmf._label,
                    line=dict(color=colors[i % len(colors)], width=3),
                    hovertemplate='Time: %{x:.1f} years<br>Survival: %{y:.2%}<extra></extra>'
                ),
                row=1, col=2
            )
        
        # Plot by sector (limited to top 4 for clarity)
        sector_models = [(k, v) for k, v in self.km_by_covariate.items() if k.startswith('sector_')][:4]
        for i, (key, kmf) in enumerate(sector_models):
            fig.add_trace(
                go.Scatter(
                    x=kmf.survival_function_.index,
                    y=kmf.survival_function_.values.flatten(),
                    mode='lines',
                    name=kmf._label,
                    line=dict(color=colors[i % len(colors)], width=2),
                    hovertemplate='Time: %{x:.1f} years<br>Survival: %{y:.2%}<extra></extra>'
                ),
                row=2, col=1
            )
        
        # Plot covariate importance
        if self.covariate_importance:
            fig.add_trace(
                go.Bar(
                    x=self.covariate_importance['covariates'],
                    y=self.covariate_importance['hazard_ratios'],
                    error_y=dict(
                        type='data',
                        symmetric=False,
                        arrayminus=self.covariate_importance['hazard_ratios'] - self.covariate_importance['ci_lower'],
                        array=self.covariate_importance['ci_upper'] - self.covariate_importance['hazard_ratios']
                    ),
                    name='Hazard Ratio',
                    marker_color='lightblue',
                    hovertemplate='Covariate: %{x}<br>Hazard Ratio: %{y:.2f}<extra></extra>'
                ),
                row=2, col=2
            )
        
        fig.update_layout(
            title='Enhanced Survival Analysis: Comprehensive Covariate Effects',
            height=800,
            showlegend=True,
            font=dict(size=10)
        )
        
        # Update axes
        fig.update_xaxes(title_text="Time to Exit (Years)", row=1, col=1)
        fig.update_yaxes(title_text="Survival Probability", tickformat='.0%', row=1, col=1)
        fig.update_xaxes(title_text="Time to Exit (Years)", row=1, col=2)
        fig.update_yaxes(title_text="Survival Probability", tickformat='.0%', row=1, col=2)
        fig.update_xaxes(title_text="Time to Exit (Years)", row=2, col=1)
        fig.update_yaxes(title_text="Survival Probability", tickformat='.0%', row=2, col=1)
        fig.update_xaxes(title_text="Covariates", row=2, col=2)
        fig.update_yaxes(title_text="Hazard Ratio", row=2, col=2)
        
        # Save and display
        html_file = 'enhanced_survival_curves.html'
        fig.write_html(html_file)
        
        if self.auto_display:
            self._open_html_file(html_file)
        
        print(f"✅ Survival curves saved to {html_file}")
        if self.auto_display:
            print("🌐 Graph should open in your browser automatically")
        
        return fig
    
    def _open_html_file(self, filename):
        """Open HTML file in default browser."""
        try:
            file_path = os.path.abspath(filename)
            webbrowser.open(f'file://{file_path}')
        except Exception as e:
            print(f"Could not open browser automatically: {e}")
            print(f"Please open {filename} manually")
    
    def run_enhanced_simulation(self, n_simulations: int = 10000):
        """Run enhanced Monte Carlo simulation with covariate-aware sampling."""
        if self.portfolio_data is None:
            raise ValueError("Portfolio data not loaded. Call load_portfolio_data() first.")
        
        print(f"\n🎯 Running enhanced Monte Carlo simulation ({n_simulations} iterations)...")
        
        simulation_results = []
        
        for sim in range(n_simulations):
            # Sample random asset from portfolio
            asset = self.portfolio_data.sample(1).iloc[0]
            
            # Get comprehensive asset characteristics
            asset_characteristics = {
                'vintage_year': asset['vintage_year'],
                'sector': asset['sector'],
                'strategy': asset['strategy'],
                'fund_size': asset['fund_size'],
                'market_conditions': asset['market_conditions'],
                'vintage_normalized': asset['vintage_normalized'],
                'sector_encoded': asset['sector_encoded'],
                'strategy_encoded': asset['strategy_encoded'],
                'log_fund_size': asset['log_fund_size'],
                'market_encoded': asset['market_encoded']
            }
            
            # Sample exit time using enhanced survival model
            exit_time = self._enhanced_survival_sampling(asset_characteristics)
            cashflows = self._generate_enhanced_cashflows(exit_time, asset_characteristics)
            
            # Store comprehensive results
            result = {
                'simulation_id': sim,
                'asset_id': asset['asset_id'],
                'vintage_year': asset['vintage_year'],
                'sector': asset['sector'],
                'strategy': asset['strategy'],
                'fund_size': asset['fund_size'],
                'market_conditions': asset['market_conditions'],
                'exit_time': exit_time,
                'total_invested': cashflows['total_invested'],
                'total_distributed': cashflows['total_distributed'],
                'multiple': cashflows['multiple'],
                'cashflows': cashflows['cashflows']
            }
            
            simulation_results.append(result)
            
            if (sim + 1) % 2000 == 0:
                print(f"   Completed {sim + 1}/{n_simulations} simulations")
        
        self.simulation_results = pd.DataFrame(simulation_results)
        print(f"✅ Simulation completed: {len(self.simulation_results)} scenarios generated")
        
        return self.simulation_results
    
    def _enhanced_survival_sampling(self, characteristics: Dict) -> float:
        """Enhanced survival sampling using Cox model when available."""
        if 'kaplan_meier' not in self.survival_models:
            raise ValueError("Survival models not fitted. Call fit_enhanced_survival_models() first.")
        
        # Base sampling from Kaplan-Meier
        kmf = self.survival_models['kaplan_meier']
        time_points = np.linspace(0, 15, 100)
        survival_probs = kmf.survival_function_at_times(time_points).values
        
        # Sample from survival distribution
        cumulative_probs = 1 - survival_probs
        cumulative_probs = cumulative_probs / cumulative_probs[-1]
        
        sampled_idx = np.random.choice(len(time_points), p=np.diff(np.concatenate([[0], cumulative_probs])))
        base_exit_time = time_points[sampled_idx]
        
        # Adjust using Cox model if available
        if 'cox_ph' in self.survival_models:
            base_exit_time = self._adjust_with_cox_model(base_exit_time, characteristics)
        
        return base_exit_time
    
    def _adjust_with_cox_model(self, base_time: float, characteristics: Dict) -> float:
        """Adjust exit time using Cox proportional hazards model."""
        # Simplified adjustment based on key covariates
        adjustment_factor = 1.0
        
        # Vintage year effect
        vintage_effect = 1.0 + 0.02 * characteristics['vintage_normalized']
        adjustment_factor *= vintage_effect
        
        # Strategy effect
        if characteristics['strategy'] == 'Venture Capital':
            adjustment_factor *= 1.3
        elif characteristics['strategy'] == 'Buyout':
            adjustment_factor *= 0.8
        elif characteristics['strategy'] == 'Distressed':
            adjustment_factor *= 1.1
        
        # Fund size effect
        size_effect = 1.0 + 0.05 * (characteristics['log_fund_size'] - 20)
        adjustment_factor *= size_effect
        
        # Market conditions effect
        if characteristics['market_conditions'] == 'Favorable':
            adjustment_factor *= 0.9
        elif characteristics['market_conditions'] == 'Challenging':
            adjustment_factor *= 1.2
        
        return base_time * adjustment_factor
    
    def _generate_enhanced_cashflows(self, exit_time: float, characteristics: Dict) -> Dict:
        """Generate cash flows enhanced by asset characteristics."""
        # Base investment scales with fund size
        base_investment = min(1e6 * (characteristics['log_fund_size'] / 20), 5e6)
        
        # Capital calls adjusted by strategy
        capital_call_periods = np.random.uniform(0, min(5, exit_time * 0.8), size=np.random.randint(1, 4))
        capital_calls = []
        
        for period in sorted(capital_calls):
            # Strategy-specific capital call patterns
            if characteristics['strategy'] == 'Venture Capital':
                call_amount = base_investment * np.random.uniform(0.15, 0.5) * np.exp(-0.15 * period)
            elif characteristics['strategy'] == 'Buyout':
                call_amount = base_investment * np.random.uniform(0.3, 0.6) * np.exp(-0.25 * period)
            else:
                call_amount = base_investment * np.random.uniform(0.1, 0.4) * np.exp(-0.2 * period)
            
            capital_calls.append({'time': period, 'amount': -call_amount, 'type': 'capital_call'})
        
        # Distributions adjusted by market conditions
        distribution_periods = np.random.uniform(exit_time * 0.6, exit_time, size=np.random.randint(2, 6))
        distributions = []
        
        market_multiplier = 1.0
        if characteristics['market_conditions'] == 'Favorable':
            market_multiplier = 1.3
        elif characteristics['market_conditions'] == 'Challenging':
            market_multiplier = 0.7
        
        for period in sorted(distribution_periods):
            # Strategy and market-adjusted distributions
            if characteristics['strategy'] == 'Venture Capital':
                dist_amount = base_investment * np.random.uniform(0.8, 3.0) * (period / exit_time) * market_multiplier
            elif characteristics['strategy'] == 'Buyout':
                dist_amount = base_investment * np.random.uniform(0.6, 2.0) * (period / exit_time) * market_multiplier
            else:
                dist_amount = base_investment * np.random.uniform(0.5, 2.0) * (period / exit_time) * market_multiplier
            
            distributions.append({'time': period, 'amount': dist_amount, 'type': 'distribution'})
        
        # Combine all cash flows
        all_cashflows = capital_calls + distributions
        all_cashflows.sort(key=lambda x: x['time'])
        
        return {
            'cashflows': all_cashflows,
            'exit_time': exit_time,
            'total_invested': sum(cf['amount'] for cf in capital_calls),
            'total_distributed': sum(cf['amount'] for cf in distributions),
            'multiple': sum(cf['amount'] for cf in distributions) / abs(sum(cf['amount'] for cf in capital_calls)) if capital_calls else 0
        }
    
    def display_comprehensive_results(self):
        """Display comprehensive results with automatic popup."""
        if self.simulation_results is None:
            raise ValueError("Simulation not run. Call run_enhanced_simulation() first.")
        
        print("\n📊 Generating comprehensive results dashboard...")
        
        # Create comprehensive dashboard
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=[
                'Liquidity Scores by Strategy',
                'Exit Time Distribution by Vintage',
                'Multiple Distribution by Market Conditions',
                'Fund Size vs Performance',
                'Portfolio Cashflow Timeline',
                'Key Metrics Summary'
            ],
            specs=[[{"type": "box"}, {"type": "box"}],
                   [{"type": "violin"}, {"type": "scatter"}],
                   [{"type": "scatter"}, {"type": "table"}]]
        )
        
        # Calculate liquidity scores
        self._calculate_enhanced_liquidity_scores()
        
        # 1. Liquidity scores by strategy
        for strategy in self.simulation_results['strategy'].unique():
            strategy_data = self.simulation_results[self.simulation_results['strategy'] == strategy]
            strategy_scores = [self.liquidity_scores.get(asset_id, {}).get('liquidity_score', 50) 
                              for asset_id in strategy_data['asset_id']]
            
            fig.add_trace(
                go.Box(y=strategy_scores, name=str(strategy),
                       hovertemplate='Strategy: ' + str(strategy) + '<br>Liquidity Score: %{y:.1f}<extra></extra>'),
                row=1, col=1
            )
        
        # 2. Exit time by vintage
        fig.add_trace(
            go.Box(x=self.simulation_results['vintage_year'], 
                  y=self.simulation_results['exit_time'],
                  name='Exit Time by Vintage',
                  hovertemplate='Vintage: %{x}<br>Exit Time: %{y:.1f} years<extra></extra>'),
            row=1, col=2
        )
        
        # 3. Multiple by market conditions
        for market in self.simulation_results['market_conditions'].unique():
            market_data = self.simulation_results[self.simulation_results['market_conditions'] == market]
            fig.add_trace(
                go.Violin(y=market_data['multiple'], name=str(market),
                         hovertemplate='Market: ' + str(market) + '<br>Multiple: %{y:.2f}x<extra></extra>'),
                row=2, col=1
            )
        
        # 4. Fund size vs performance
        fig.add_trace(
            go.Scatter(
                x=self.simulation_results['fund_size'] / 1e9,  # Convert to billions
                y=self.simulation_results['multiple'],
                mode='markers',
                name='Fund Size vs Multiple',
                marker=dict(size=8, color='lightblue', opacity=0.6),
                text=self.simulation_results['asset_id'],
                hovertemplate='Asset: %{text}<br>Fund Size: %{x:.1f}B<br>Multiple: %{y:.2f}x<extra></extra>'
            ),
            row=2, col=2
        )
        
        # 5. Cashflow timeline
        timeline_data = []
        for _, row in self.simulation_results.head(200).iterrows():
            for cf in row['cashflows']:
                timeline_data.append({
                    'time': cf['time'],
                    'amount': cf['amount'] / 1e6,
                    'type': cf['type']
                })
        
        timeline_df = pd.DataFrame(timeline_data)
        
        for cf_type in timeline_df['type'].unique():
            type_data = timeline_df[timeline_df['type'] == cf_type]
            fig.add_trace(
                go.Scatter(x=type_data['time'], y=type_data['amount'],
                          mode='markers', name=str(cf_type).replace('_', ' ').title(),
                          hovertemplate='Time: %{x:.1f} years<br>Amount: $%{y:.1f}M<br>Type: ' + str(cf_type) + '<extra></extra>'),
                row=3, col=1
            )
        
        # 6. Key metrics table
        stress_metrics = self._calculate_portfolio_metrics()
        
        fig.add_trace(
            go.Table(
                header=dict(values=['Metric', 'Value'],
                          fill_color='lightblue',
                          align='left'),
                cells=dict(values=[
                    ['Average Exit Time', 'Exit Time Volatility', 'Average Multiple', 
                     'Multiple Volatility', 'Losers (<1x)', 'Big Winners (>3x)', '5th Percentile'],
                    [f"{stress_metrics['avg_exit_time']:.2f} years",
                     f"{stress_metrics['exit_time_volatility']:.2f} years",
                     f"{stress_metrics['avg_multiple']:.2f}x",
                     f"{stress_metrics['multiple_volatility']:.2f}x",
                     f"{stress_metrics['percent_losers']:.1f}%",
                     f"{stress_metrics['percent_big_winners']:.1f}%",
                     f"{stress_metrics['capital_at_risk_5th']:.2f}x"]
                ],
                fill_color='white',
                align='left')
            ),
            row=3, col=2
        )
        
        fig.update_layout(
            title='Enhanced Liquidity Forecasting: Comprehensive Results Dashboard',
            height=1200,
            showlegend=True,
            font=dict(size=10)
        )
        
        # Update axes
        fig.update_yaxes(title_text="Liquidity Score", row=1, col=1)
        fig.update_xaxes(title_text="Vintage Year", row=1, col=2)
        fig.update_yaxes(title_text="Exit Time (Years)", row=1, col=2)
        fig.update_xaxes(title_text="Multiple (x)", row=2, col=1)
        fig.update_yaxes(title_text="Fund Size (B)", row=2, col=2)
        fig.update_yaxes(title_text="Multiple (x)", row=2, col=2)
        fig.update_xaxes(title_text="Time (Years)", row=3, col=1)
        fig.update_yaxes(title_text="Amount ($M)", row=3, col=1)
        
        # Save and display
        html_file = 'enhanced_comprehensive_dashboard.html'
        fig.write_html(html_file)
        
        if self.auto_display:
            self._open_html_file(html_file)
        
        print(f"✅ Comprehensive dashboard saved to {html_file}")
        if self.auto_display:
            print("🌐 Dashboard should open in your browser automatically")
        
        return fig
    
    def _calculate_enhanced_liquidity_scores(self):
        """Calculate enhanced liquidity scores with covariate adjustments."""
        if self.simulation_results is None:
            raise ValueError("Simulation not run. Call run_enhanced_simulation() first.")
        
        asset_metrics = self.simulation_results.groupby('asset_id').agg({
            'exit_time': ['mean', 'std'],
            'multiple': ['mean', 'std'],
            'total_distributed': 'sum',
            'simulation_id': 'count'
        }).round(2)
        
        asset_metrics.columns = ['avg_exit_time', 'std_exit_time', 'avg_multiple', 
                                'std_multiple', 'total_distributed', 'simulation_count']
        
        # Enhanced liquidity score calculation
        asset_metrics['liquidity_score'] = (
            (100 - asset_metrics['avg_exit_time'] * 5) +
            (asset_metrics['avg_multiple'] * 15) +
            (100 / (1 + asset_metrics['std_exit_time'])) +
            (50 / (1 + asset_metrics['std_multiple']))
        ).clip(0, 100).round(2)
        
        self.liquidity_scores = asset_metrics.to_dict('index')
    
    def _calculate_portfolio_metrics(self):
        """Calculate comprehensive portfolio metrics."""
        stress_metrics = {
            'avg_exit_time': self.simulation_results['exit_time'].mean(),
            'exit_time_volatility': self.simulation_results['exit_time'].std(),
            'avg_multiple': self.simulation_results['multiple'].mean(),
            'multiple_volatility': self.simulation_results['multiple'].std(),
            'percent_losers': (self.simulation_results['multiple'] < 1.0).mean() * 100,
            'percent_big_winners': (self.simulation_results['multiple'] > 3.0).mean() * 100,
            'capital_at_risk_5th': self.simulation_results['multiple'].quantile(0.05),
        }
        
        return stress_metrics
    
    def run_complete_analysis(self, n_simulations: int = 10000):
        """Run complete enhanced analysis with automatic graph display."""
        print("🚀 Starting Enhanced Liquidity Forecasting Analysis")
        print("=" * 60)
        
        # Fit enhanced models
        self.fit_enhanced_survival_models()
        
        # Display survival curves
        self.display_survival_curves()
        
        # Run enhanced simulation
        self.run_enhanced_simulation(n_simulations)
        
        # Display comprehensive results
        self.display_comprehensive_results()
        
        print("\n🎉 Enhanced Analysis Complete!")
        print("=" * 60)
        print("All graphs have been generated and should open automatically in your browser.")
        print("Key covariates integrated:")
        print("  ✅ Vintage Year")
        print("  ✅ Sector") 
        print("  ✅ Market Conditions")
        print("  ✅ Fund Size")
        print("  ✅ Strategy")


# Example usage
if __name__ == "__main__":
    # Generate sample data
    np.random.seed(42)
    n_assets = 100
    
    sample_data = pd.DataFrame({
        'asset_id': [f'Asset_{i:03d}' for i in range(n_assets)],
        'vintage_year': np.random.choice(range(2005, 2023), n_assets),
        'sector': np.random.choice(['Technology', 'Healthcare', 'Financial Services', 'Consumer', 'Industrial'], n_assets),
        'strategy': np.random.choice(['Venture Capital', 'Buyout', 'Growth Equity', 'Distressed'], n_assets),
        'fund_size': np.random.lognormal(20, 1, n_assets),
        'time_to_exit': np.random.exponential(7, n_assets),
        'exited': np.random.choice([0, 1], n_assets, p=[0.3, 0.7]),
        'market_conditions': np.random.choice(['Favorable', 'Neutral', 'Challenging'], n_assets)
    })
    
    # Run enhanced analysis
    framework = EnhancedLiquidityFramework(auto_display=True)
    framework.load_portfolio_data(sample_data)
    framework.run_complete_analysis(n_simulations=5000)  # Use 5000 for faster demo
