"""
Enhanced Demo with Automatic Graph Display
This script runs the complete enhanced liquidity forecasting framework 
with automatic popup of all graphs and comprehensive covariate integration.
"""

import numpy as np
import pandas as pd
from enhanced_framework import EnhancedLiquidityFramework

def generate_realistic_portfolio_data(n_assets=200):
    """
    Generate realistic portfolio data with all required covariates.
    
    Args:
        n_assets: Number of assets to generate
        
    Returns:
        DataFrame with comprehensive portfolio data
    """
    np.random.seed(42)
    
    print(f"📊 Generating realistic portfolio data with {n_assets} assets...")
    
    # Generate realistic portfolio data with proper correlations
    data = pd.DataFrame({
        'asset_id': [f'Asset_{i:03d}' for i in range(n_assets)],
        'vintage_year': np.random.choice(range(2005, 2023), n_assets),
        'sector': np.random.choice([
            'Technology', 'Healthcare', 'Financial Services', 
            'Consumer', 'Industrial', 'Energy', 'Real Estate'
        ], n_assets, p=[0.25, 0.18, 0.15, 0.15, 0.12, 0.10, 0.05]),
        'strategy': np.random.choice([
            'Venture Capital', 'Buyout', 'Growth Equity', 'Distressed', 'Secondaries'
        ], n_assets, p=[0.30, 0.30, 0.20, 0.15, 0.05]),
        'fund_size': np.random.lognormal(21, 0.8, n_assets),  # More realistic fund sizes
        'time_to_exit': np.random.exponential(7, n_assets),  # Exponential with mean 7 years
        'exited': np.random.choice([0, 1], n_assets, p=[0.35, 0.65]),  # 65% have exited
        'market_conditions': np.random.choice([
            'Favorable', 'Neutral', 'Challenging', 'Volatile'
        ], n_assets, p=[0.35, 0.35, 0.20, 0.10])
    })
    
    # Add realistic correlations and adjustments
    
    # Older vintages more likely to have exited
    data.loc[data['vintage_year'] < 2010, 'exited'] = np.random.choice([0, 1], 
                                                                      size=len(data[data['vintage_year'] < 2010]), 
                                                                      p=[0.05, 0.95])
    
    # Newer vintages less likely to have exited
    data.loc[data['vintage_year'] > 2020, 'exited'] = np.random.choice([0, 1], 
                                                                      size=len(data[data['vintage_year'] > 2020]), 
                                                                      p=[0.85, 0.15])
    
    # Adjust time_to_exit based on strategy
    data.loc[data['strategy'] == 'Venture Capital', 'time_to_exit'] *= 1.4
    data.loc[data['strategy'] == 'Buyout', 'time_to_exit'] *= 0.8
    data.loc[data['strategy'] == 'Distressed', 'time_to_exit'] *= 1.2
    data.loc[data['strategy'] == 'Secondaries', 'time_to_exit'] *= 0.6
    
    # Adjust time_to_exit based on market conditions
    data.loc[data['market_conditions'] == 'Favorable', 'time_to_exit'] *= 0.8
    data.loc[data['market_conditions'] == 'Challenging', 'time_to_exit'] *= 1.3
    data.loc[data['market_conditions'] == 'Volatile', 'time_to_exit'] *= 1.1
    
    # Add some sector-specific effects
    data.loc[data['sector'] == 'Technology', 'time_to_exit'] *= 1.2
    data.loc[data['sector'] == 'Healthcare', 'time_to_exit'] *= 1.1
    data.loc[data['sector'] == 'Financial Services', 'time_to_exit'] *= 0.9
    
    # Ensure reasonable bounds
    data['time_to_exit'] = data['time_to_exit'].clip(1, 20)
    
    print(f"✅ Generated {len(data)} assets")
    print(f"   Vintage years: {data['vintage_year'].min()} - {data['vintage_year'].max()}")
    print(f"   Sectors: {', '.join(data['sector'].unique())}")
    print(f"   Strategies: {', '.join(data['strategy'].unique())}")
    print(f"   Market conditions: {', '.join(data['market_conditions'].unique())}")
    print(f"   Exit rate: {data['exited'].mean():.1%}")
    
    return data

def run_enhanced_complete_demo():
    """
    Run complete enhanced demo with automatic graph display.
    """
    print("🚀 Starting Enhanced Liquidity Forecasting Framework Demo")
    print("=" * 70)
    print("This demo includes:")
    print("  ✅ All key covariates: Vintage Year, Sector, Market Conditions, Fund Size, Strategy")
    print("  ✅ Automatic graph popup in browser")
    print("  ✅ Enhanced survival analysis with Cox model")
    print("  ✅ Comprehensive Monte Carlo simulation")
    print("  ✅ Interactive visualizations")
    print("=" * 70)
    
    # Step 1: Generate realistic data
    portfolio_data = generate_realistic_portfolio_data(n_assets=200)
    
    # Step 2: Initialize enhanced framework
    print("\n🔧 Initializing Enhanced Liquidity Framework...")
    framework = EnhancedLiquidityFramework(random_seed=42, auto_display=True)
    print("✅ Framework initialized with automatic graph display")
    
    # Step 3: Load data and run complete analysis
    print("\n📈 Loading data and running complete enhanced analysis...")
    framework.load_portfolio_data(portfolio_data)
    
    # Run the complete analysis (this will automatically display graphs)
    framework.run_complete_analysis(n_simulations=10000)
    
    print("\n🎉 ENHANCED DEMO COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    print("📊 Generated Files:")
    print("  - enhanced_survival_curves.html (Comprehensive survival analysis)")
    print("  - enhanced_comprehensive_dashboard.html (Complete results dashboard)")
    print()
    print("🌐 Graphs should have opened automatically in your browser.")
    print("If not, please open the HTML files manually.")
    print()
    print("🔍 Key Features Demonstrated:")
    print("  ✅ Kaplan-Meier survival curves by all covariates")
    print("  ✅ Cox proportional hazards model with covariate importance")
    print("  ✅ 10,000 Monte Carlo simulations with covariate-aware sampling")
    print("  ✅ Asset-level liquidity scoring")
    print("  ✅ Portfolio-level stress metrics")
    print("  ✅ Interactive visualizations with automatic popup")
    print()
    print("📈 Key Covariates Integrated:")
    print("  ✅ Vintage Year - Affects exit timing and survival")
    print("  ✅ Sector - Industry-specific exit patterns")
    print("  ✅ Market Conditions - Macro environment impact")
    print("  ✅ Fund Size - Scale effects on performance")
    print("  ✅ Strategy - Investment approach differences")
    
    return framework

if __name__ == "__main__":
    # Run the enhanced demo
    framework = run_enhanced_complete_demo()
    
    print("\n💡 Next Steps:")
    print("1. Explore the interactive graphs in your browser")
    print("2. Replace sample data with your actual portfolio data")
    print("3. Adjust simulation parameters as needed")
    print("4. Integrate with your existing workflow and reporting systems")
    print("\n📞 For questions or customization, refer to the documentation.")
