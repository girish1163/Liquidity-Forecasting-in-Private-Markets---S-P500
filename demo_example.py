"""
Demo Example for Liquidity Forecasting Framework
This script demonstrates how to use the framework with sample data.
"""

import numpy as np
import pandas as pd
from liquidity_forecasting_framework import LiquidityForecastingFramework
from visualization_dashboard import LiquidityVisualizationDashboard

def generate_sample_portfolio_data(n_assets=150):
    """
    Generate realistic sample portfolio data for demonstration.
    
    Args:
        n_assets: Number of assets to generate
        
    Returns:
        DataFrame with portfolio data
    """
    np.random.seed(42)
    
    # Generate realistic portfolio data
    data = pd.DataFrame({
        'asset_id': [f'Asset_{i:03d}' for i in range(n_assets)],
        'vintage_year': np.random.choice(range(2005, 2023), n_assets),
        'sector': np.random.choice(['Technology', 'Healthcare', 'Financial Services', 'Consumer', 'Industrial', 'Energy'], 
                                 n_assets, p=[0.25, 0.20, 0.15, 0.15, 0.15, 0.10]),
        'strategy': np.random.choice(['Venture Capital', 'Buyout', 'Growth Equity', 'Distressed'], 
                                   n_assets, p=[0.35, 0.35, 0.20, 0.10]),
        'fund_size': np.random.lognormal(20, 1, n_assets),  # Log-normal distribution for fund size
        'time_to_exit': np.random.exponential(7, n_assets),  # Exponential with mean 7 years
        'exited': np.random.choice([0, 1], n_assets, p=[0.35, 0.65]),  # 65% have exited
        'market_conditions': np.random.choice(['Favorable', 'Neutral', 'Challenging'], 
                                           n_assets, p=[0.4, 0.35, 0.25])
    })
    
    # Add some realistic correlations
    # Older vintages more likely to have exited
    data.loc[data['vintage_year'] < 2010, 'exited'] = np.random.choice([0, 1], 
                                                                      size=len(data[data['vintage_year'] < 2010]), 
                                                                      p=[0.1, 0.9])
    
    # Newer vintages less likely to have exited
    data.loc[data['vintage_year'] > 2020, 'exited'] = np.random.choice([0, 1], 
                                                                      size=len(data[data['vintage_year'] > 2020]), 
                                                                      p=[0.8, 0.2])
    
    # Adjust time_to_exit based on strategy
    data.loc[data['strategy'] == 'Venture Capital', 'time_to_exit'] *= 1.3
    data.loc[data['strategy'] == 'Buyout', 'time_to_exit'] *= 0.8
    data.loc[data['strategy'] == 'Distressed', 'time_to_exit'] *= 1.1
    
    return data

def run_complete_demo():
    """
    Run a complete demonstration of the liquidity forecasting framework.
    """
    print("🚀 Starting Liquidity Forecasting Framework Demo")
    print("=" * 60)
    
    # Step 1: Generate sample data
    print("📊 Generating sample portfolio data...")
    portfolio_data = generate_sample_portfolio_data(n_assets=150)
    print(f"Generated {len(portfolio_data)} assets")
    print(f"Vintage years: {portfolio_data['vintage_year'].min()} - {portfolio_data['vintage_year'].max()}")
    print(f"Sectors: {', '.join(portfolio_data['sector'].unique())}")
    print(f"Strategies: {', '.join(portfolio_data['strategy'].unique())}")
    print()
    
    # Step 2: Initialize framework
    print("🔧 Initializing liquidity forecasting framework...")
    framework = LiquidityForecastingFramework(random_seed=42)
    print("Framework initialized successfully")
    print()
    
    # Step 3: Load data and fit models
    print("📈 Loading data and fitting survival models...")
    framework.load_portfolio_data(portfolio_data)
    framework.fit_survival_models()
    print("Survival models fitted successfully")
    print()
    
    # Step 4: Run simulation
    print("🎯 Running Monte Carlo simulation...")
    print("This may take a moment for 10,000 iterations...")
    simulation_results = framework.run_simulation(n_simulations=10000)
    print(f"Simulation completed: {len(simulation_results)} scenarios generated")
    print()
    
    # Step 5: Calculate metrics
    print("📊 Calculating liquidity scores and stress metrics...")
    liquidity_scores = framework.calculate_liquidity_scores()
    stress_metrics = framework.calculate_portfolio_stress_metrics()
    
    print(f"Calculated liquidity scores for {len(liquidity_scores)} assets")
    print("Portfolio stress metrics calculated")
    print()
    
    # Step 6: Display key results
    print("📋 KEY RESULTS")
    print("=" * 40)
    print(f"Average Exit Time: {stress_metrics['avg_exit_time']:.2f} years")
    print(f"Exit Time Volatility: {stress_metrics['exit_time_volatility']:.2f} years")
    print(f"Average Multiple: {stress_metrics['avg_multiple']:.2f}x")
    print(f"Multiple Volatility: {stress_metrics['multiple_volatility']:.2f}x")
    print(f"Percentage of Losers (<1x): {stress_metrics['percent_losers']:.1f}%")
    print(f"Percentage of Big Winners (>3x): {stress_metrics['percent_big_winners']:.1f}%")
    print(f"5th Percentile Multiple: {stress_metrics['capital_at_risk_5th']:.2f}x")
    print()
    
    # Step 7: Display stress scenarios
    print("🌪️ STRESS SCENARIOS")
    print("=" * 40)
    scenarios = stress_metrics['stress_scenarios']
    print(f"Recession Scenario - Exit Time: {scenarios['recession_exit_time']:.2f} years")
    print(f"Recession Scenario - Multiple: {scenarios['recession_multiple']:.2f}x")
    print(f"Boom Scenario - Exit Time: {scenarios['boom_exit_time']:.2f} years")
    print(f"Boom Scenario - Multiple: {scenarios['boom_multiple']:.2f}x")
    print()
    
    # Step 8: Display top liquidity scores
    print("🏆 TOP 10 LIQUIDITY SCORES")
    print("=" * 40)
    sorted_scores = sorted(liquidity_scores.items(), key=lambda x: x[1]['liquidity_score'], reverse=True)
    for i, (asset_id, scores) in enumerate(sorted_scores[:10]):
        print(f"{i+1:2d}. {asset_id}: {scores['liquidity_score']:.1f} "
              f"(Exit: {scores['avg_exit_time']:.1f}y, Multiple: {scores['avg_multiple']:.2f}x)")
    print()
    
    # Step 9: Create visualizations
    print("📊 Creating visualizations...")
    dashboard = LiquidityVisualizationDashboard(framework)
    
    # Generate all key visualizations
    print("  - Creating liquidity heatmap...")
    heatmap = dashboard.create_liquidity_heatmap('liquidity_heatmap.html')
    
    print("  - Creating survival curves...")
    survival_curves = dashboard.create_survival_curves_by_strategy('survival_curves.html')
    
    print("  - Creating cashflow fan chart...")
    fan_chart = dashboard.create_cashflow_fan_chart('cashflow_fan_chart.html')
    
    print("  - Creating early warning indicators...")
    warnings = dashboard.create_early_warning_indicators('early_warnings.html')
    
    print("  - Creating comprehensive dashboard...")
    comprehensive = dashboard.create_comprehensive_dashboard('comprehensive_dashboard.html')
    
    print("✅ All visualizations created successfully!")
    print("Files saved:")
    print("  - liquidity_heatmap.html")
    print("  - survival_curves.html") 
    print("  - cashflow_fan_chart.html")
    print("  - early_warnings.html")
    print("  - comprehensive_dashboard.html")
    print()
    
    # Step 10: Summary
    print("🎉 DEMO COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print("The liquidity forecasting framework has processed your portfolio data")
    print("and generated comprehensive liquidity analytics and visualizations.")
    print()
    print("Next steps:")
    print("1. Open the HTML files to explore interactive visualizations")
    print("2. Replace sample data with your actual portfolio data")
    print("3. Adjust parameters based on your specific requirements")
    print("4. Integrate with your existing workflow and reporting systems")
    
    return framework, dashboard, simulation_results, liquidity_scores, stress_metrics

if __name__ == "__main__":
    # Run the complete demo
    framework, dashboard, results, scores, metrics = run_complete_demo()
