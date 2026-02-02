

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


class LiquidityForecastingFramework:
   
    
    def __init__(self, random_seed: int = 42):
        """
        Initialize the liquidity forecasting framework.
        
        Args:
            random_seed: Random seed for reproducibility
        """
        np.random.seed(random_seed)
        self.kmf = KaplanMeierFitter()
        self.cph = CoxPHFitter()
        self.portfolio_data = None
        self.survival_models = {}
        self.simulation_results = None
        self.liquidity_scores = {}
        
    def load_portfolio_data(self, data: pd.DataFrame):
        """
        Load portfolio data with required columns:
        - asset_id: Unique identifier for each asset
        - vintage_year: Year of investment
        - sector: Sector classification
        - strategy: Investment strategy
        - fund_size: Size of the fund
        - time_to_exit: Time to exit (in years)
        - exited: Binary flag (1=exited, 0=censored)
        - market_conditions: Market condition indicators
        """
        required_columns = [
            'asset_id', 'vintage_year', 'sector', 'strategy', 
            'fund_size', 'time_to_exit', 'exited', 'market_conditions'
        ]
        
        for col in required_columns:
            if col not in data.columns:
                raise ValueError(f"Missing required column: {col}")
        
        self.portfolio_data = data.copy()
        self._preprocess_data()
        
    def _preprocess_data(self):
        """Preprocess portfolio data for analysis."""
        # Convert categorical variables to numeric
        categorical_cols = ['sector', 'strategy', 'market_conditions']
        for col in categorical_cols:
            if col in self.portfolio_data.columns:
                self.portfolio_data[col] = pd.Categorical(self.portfolio_data[col]).codes
        
        # Create interaction terms
        self.portfolio_data['vintage_strategy'] = (
            self.portfolio_data['vintage_year'] * self.portfolio_data['strategy']
        )
        
    def fit_survival_models(self):
        """Fit Kaplan-Meier and Cox proportional hazards models."""
        if self.portfolio_data is None:
            raise ValueError("Portfolio data not loaded. Call load_portfolio_data() first.")
        
        # Kaplan-Meier model for overall survival
        self.kmf.fit(
            durations=self.portfolio_data['time_to_exit'],
            event_observed=self.portfolio_data['exited']
        )
        self.survival_models['kaplan_meier'] = self.kmf
        
        # Cox PH model with covariates
        covariate_cols = [
            'vintage_year', 'sector', 'strategy', 'fund_size', 'market_conditions'
        ]
        
        # Prepare data for Cox model
        cox_data = self.portfolio_data[covariate_cols + ['time_to_exit', 'exited']].copy()
        
        # Handle missing values
        cox_data = cox_data.dropna()
        
        if len(cox_data) > 0:
            self.cph.fit(
                cox_data,
                duration_col='time_to_exit',
                event_col='exited'
            )
            self.survival_models['cox_ph'] = self.cph
    
    def sample_from_survival(self, asset_characteristics: Dict = None) -> float:
        """
        Sample exit time from survival distribution.
        
        Args:
            asset_characteristics: Dictionary of asset characteristics for Cox model
            
        Returns:
            Sampled exit time in years
        """
        if 'kaplan_meier' not in self.survival_models:
            raise ValueError("Survival models not fitted. Call fit_survival_models() first.")
        
        # Use Kaplan-Meier for baseline sampling
        kmf = self.survival_models['kaplan_meier']
        
        # Get survival probabilities at different time points
        time_points = np.linspace(0, 15, 100)  # 15-year horizon
        survival_probs = kmf.survival_function_at_times(time_points).values
        
        # Sample from survival distribution
        cumulative_probs = 1 - survival_probs
        cumulative_probs = cumulative_probs / cumulative_probs[-1]  # Normalize
        
        sampled_idx = np.random.choice(len(time_points), p=np.diff(np.concatenate([[0], cumulative_probs])))
        exit_time = time_points[sampled_idx]
        
        # Adjust for asset characteristics if Cox model is available
        if 'cox_ph' in self.survival_models and asset_characteristics:
            exit_time = self._adjust_exit_time_for_characteristics(exit_time, asset_characteristics)
        
        return exit_time
    
    def _adjust_exit_time_for_characteristics(self, base_exit_time: float, characteristics: Dict) -> float:
        """Adjust exit time based on asset characteristics using Cox model."""
        # This is a simplified adjustment - in practice, you'd use the Cox model properly
        adjustment_factor = 1.0
        
        # Example adjustments based on characteristics
        if 'vintage_year' in characteristics:
            vintage_effect = 1.0 + 0.02 * (characteristics['vintage_year'] - 2010)
            adjustment_factor *= vintage_effect
        
        if 'fund_size' in characteristics:
            size_effect = 1.0 + 0.1 * np.log(characteristics['fund_size'] / 1e9)  # Log of fund size in billions
            adjustment_factor *= size_effect
        
        return base_exit_time * adjustment_factor
    
    def generate_cashflows(self, exit_time: float, initial_investment: float = 1e6) -> Dict:
        """
        Generate cash flows for a given exit time.
        
        Args:
            exit_time: Time to exit in years
            initial_investment: Initial investment amount
            
        Returns:
            Dictionary with cash flow timeline
        """
        # Capital calls typically occur in first 3-5 years
        capital_call_periods = np.random.uniform(0, min(5, exit_time * 0.8), size=np.random.randint(1, 4))
        capital_calls = []
        
        for period in sorted(capital_call_periods):
            # Capital calls decrease over time
            call_amount = initial_investment * np.random.uniform(0.1, 0.4) * np.exp(-0.2 * period)
            capital_calls.append({'time': period, 'amount': -call_amount, 'type': 'capital_call'})
        
        # Distributions occur closer to exit
        distribution_periods = np.random.uniform(exit_time * 0.6, exit_time, size=np.random.randint(2, 6))
        distributions = []
        
        for period in sorted(distribution_periods):
            # Distributions increase towards exit
            dist_amount = initial_investment * np.random.uniform(0.5, 2.0) * (period / exit_time)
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
    
    def run_simulation(self, n_simulations: int = 10000) -> pd.DataFrame:
        """
        Run Monte Carlo simulation of liquidity scenarios.
        
        Args:
            n_simulations: Number of simulation iterations
            
        Returns:
            DataFrame with simulation results
        """
        if self.portfolio_data is None:
            raise ValueError("Portfolio data not loaded. Call load_portfolio_data() first.")
        
        print(f"Running {n_simulations} simulations...")
        
        simulation_results = []
        
        for sim in range(n_simulations):
            # Sample random asset from portfolio
            asset = self.portfolio_data.sample(1).iloc[0]
            
            # Get asset characteristics
            asset_characteristics = {
                'vintage_year': asset['vintage_year'],
                'sector': asset['sector'],
                'strategy': asset['strategy'],
                'fund_size': asset['fund_size'],
                'market_conditions': asset['market_conditions']
            }
            
            # Sample exit time and generate cash flows
            exit_time = self.sample_from_survival(asset_characteristics)
            cashflows = self.generate_cashflows(exit_time)
            
            # Store results
            result = {
                'simulation_id': sim,
                'asset_id': asset['asset_id'],
                'vintage_year': asset['vintage_year'],
                'sector': asset['sector'],
                'strategy': asset['strategy'],
                'exit_time': exit_time,
                'total_invested': cashflows['total_invested'],
                'total_distributed': cashflows['total_distributed'],
                'multiple': cashflows['multiple'],
                'cashflows': cashflows['cashflows']
            }
            
            simulation_results.append(result)
            
            if (sim + 1) % 1000 == 0:
                print(f"Completed {sim + 1}/{n_simulations} simulations")
        
        self.simulation_results = pd.DataFrame(simulation_results)
        return self.simulation_results
    
    def calculate_liquidity_scores(self) -> Dict:
        """
        Calculate asset-level liquidity scores.
        
        Returns:
            Dictionary of liquidity scores by asset
        """
        if self.simulation_results is None:
            raise ValueError("Simulation not run. Call run_simulation() first.")
        
        # Calculate liquidity metrics for each asset
        asset_metrics = self.simulation_results.groupby('asset_id').agg({
            'exit_time': ['mean', 'std'],
            'multiple': ['mean', 'std'],
            'total_distributed': 'sum',
            'simulation_id': 'count'
        }).round(2)
        
        asset_metrics.columns = ['avg_exit_time', 'std_exit_time', 'avg_multiple', 
                                'std_multiple', 'total_distributed', 'simulation_count']
        
        # Calculate liquidity score (0-100, higher = more liquid)
        asset_metrics['liquidity_score'] = (
            (100 - asset_metrics['avg_exit_time'] * 5) +  # Faster exit = higher score
            (asset_metrics['avg_multiple'] * 20) +  # Higher multiple = higher score
            (100 / (1 + asset_metrics['std_exit_time']))  # Lower volatility = higher score
        ).clip(0, 100).round(2)
        
        self.liquidity_scores = asset_metrics.to_dict('index')
        return self.liquidity_scores
    
    def calculate_portfolio_stress_metrics(self) -> Dict:
        """
        Calculate portfolio-level stress metrics.
        
        Returns:
            Dictionary of portfolio stress metrics
        """
        if self.simulation_results is None:
            raise ValueError("Simulation not run. Call run_simulation() first.")
        
        # Calculate portfolio-level metrics
        stress_metrics = {
            'avg_exit_time': self.simulation_results['exit_time'].mean(),
            'exit_time_volatility': self.simulation_results['exit_time'].std(),
            'avg_multiple': self.simulation_results['multiple'].mean(),
            'multiple_volatility': self.simulation_results['multiple'].std(),
            'percent_losers': (self.simulation_results['multiple'] < 1.0).mean() * 100,
            'percent_big_winners': (self.simulation_results['multiple'] > 3.0).mean() * 100,
            'capital_at_risk_5th': self.simulation_results['multiple'].quantile(0.05),
            'capital_at_risk_1st': self.simulation_results['multiple'].quantile(0.01),
        }
        
        # Add stress scenarios
        stress_scenarios = {
            'recession_exit_time': stress_metrics['avg_exit_time'] * 1.5,
            'recession_multiple': stress_metrics['avg_multiple'] * 0.7,
            'boom_exit_time': stress_metrics['avg_exit_time'] * 0.8,
            'boom_multiple': stress_metrics['avg_multiple'] * 1.3
        }
        
        stress_metrics['stress_scenarios'] = stress_scenarios
        
        return stress_metrics


# Example usage and testing
if __name__ == "__main__":
    # Create sample data for demonstration
    np.random.seed(42)
    
    # Generate sample portfolio data
    n_assets = 100
    sample_data = pd.DataFrame({
        'asset_id': [f'Asset_{i:03d}' for i in range(n_assets)],
        'vintage_year': np.random.choice(range(2005, 2023), n_assets),
        'sector': np.random.choice(['Tech', 'Healthcare', 'Finance', 'Energy', 'Consumer'], n_assets),
        'strategy': np.random.choice(['VC', 'Buyout', 'Growth', 'Distressed'], n_assets),
        'fund_size': np.random.uniform(100e6, 5e9, n_assets),
        'time_to_exit': np.random.exponential(7, n_assets),  # Exponential distribution with mean 7 years
        'exited': np.random.choice([0, 1], n_assets, p=[0.3, 0.7]),  # 70% have exited
        'market_conditions': np.random.choice(['Good', 'Average', 'Poor'], n_assets)
    })
    
    # Initialize framework
    framework = LiquidityForecastingFramework(random_seed=42)
    
    # Load data and fit models
    framework.load_portfolio_data(sample_data)
    framework.fit_survival_models()
    
    # Run simulation
    results = framework.run_simulation(n_simulations=1000)  # Using 1000 for demo, use 10000 for production
    
    # Calculate metrics
    liquidity_scores = framework.calculate_liquidity_scores()
    stress_metrics = framework.calculate_portfolio_stress_metrics()
    
    print("Liquidity Forecasting Framework initialized successfully!")
    print(f"Simulated {len(results)} scenarios")
    print(f"Average exit time: {stress_metrics['avg_exit_time']:.2f} years")
    print(f"Average multiple: {stress_metrics['avg_multiple']:.2f}x")
