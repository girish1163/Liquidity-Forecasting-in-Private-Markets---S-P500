# Liquidity Forecasting Framework for Private Market Portfolios

A comprehensive framework for modeling liquidity in private market portfolios using survival analysis and Monte Carlo simulations. This system provides asset-level liquidity scores and portfolio-level stress metrics for LP capital planning and secondary pricing.

## 🚀 Features

### Core Analytics
- **Survival Analysis**: Kaplan-Meier and Cox proportional hazards models for time-to-exit modeling
- **Monte Carlo Simulation**: 10,000+ iterations for robust cashflow forecasting
- **Liquidity Scoring**: Asset-level liquidity scores (0-100 scale)
- **Stress Testing**: Portfolio-level stress metrics and scenario analysis

### Must-Have Visualizations
- **Liquidity Heatmap**: Asset performance by vintage year analysis
- **Survival Curves**: Strategy-specific exit probability curves
- **Net Cashflow Fan Chart**: Distribution of cashflow outcomes over time
- **Early Warning Indicators**: Real-time risk monitoring dashboard

### Key Metrics
- Time-to-exit predictions with confidence intervals
- Capital call and distribution timing
- Multiple on investment (MoI) projections
- Portfolio liquidity stress metrics
- Early warning risk indicators

## 📊 Methodology

### Survival Analysis
The framework uses proven survival analysis techniques:

```python
from lifelines import KaplanMeierFitter
kmf = KaplanMeierFitter()
kmf.fit(durations=time_to_exit, event_observed=exit_flag)
kmf.plot_survival_function()

from lifelines import CoxPHFitter
cph = CoxPHFitter()
cph.fit(df, duration_col="time_to_exit", event_col="exited")
cph.print_summary()
```

### Key Covariates
- **Vintage Year**: Fund investment year
- **Sector**: Industry classification
- **Market Conditions**: Economic environment at investment
- **Fund Size**: Total fund capital
- **Strategy**: Investment approach (VC, Buyout, Growth, etc.)

### Monte Carlo Simulation
```python
for sim in range(10000):
    exit_time = sample_from_survival()
    cashflows = generate_cashflows(exit_time)
    portfolio_cf.append(cashflows)
```

## 🛠️ Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd "Liquidity Forecasting in Private Markets -Quant Fund"
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Verify installation**
```python
import liquidity_forecasting_framework
import visualization_dashboard
print("Framework installed successfully!")
```

## 📈 Quick Start

### Basic Usage

```python
import pandas as pd
from liquidity_forecasting_framework import LiquidityForecastingFramework
from visualization_dashboard import LiquidityVisualizationDashboard

# Load your portfolio data
data = pd.read_csv('your_portfolio_data.csv')

# Initialize framework
framework = LiquidityForecastingFramework(random_seed=42)

# Load data and fit models
framework.load_portfolio_data(data)
framework.fit_survival_models()

# Run simulation
results = framework.run_simulation(n_simulations=10000)

# Calculate metrics
liquidity_scores = framework.calculate_liquidity_scores()
stress_metrics = framework.calculate_portfolio_stress_metrics()

# Create visualizations
dashboard = LiquidityVisualizationDashboard(framework)

# Generate key visualizations
heatmap = dashboard.create_liquidity_heatmap()
survival_curves = dashboard.create_survival_curves_by_strategy()
fan_chart = dashboard.create_cashflow_fan_chart()
warnings = dashboard.create_early_warning_indicators()
```

### Data Requirements

Your portfolio data must include these columns:
- `asset_id`: Unique identifier for each asset
- `vintage_year`: Year of investment
- `sector`: Sector classification
- `strategy`: Investment strategy
- `fund_size`: Size of the fund
- `time_to_exit`: Time to exit (in years)
- `exited`: Binary flag (1=exited, 0=censored)
- `market_conditions`: Market condition indicators

## 📊 Output Examples

### Liquidity Scores
```python
# Asset-level liquidity scores (0-100, higher = more liquid)
{
    'Asset_001': {
        'liquidity_score': 78.5,
        'avg_exit_time': 6.2,
        'avg_multiple': 2.8,
        'std_exit_time': 1.8
    },
    ...
}
```

### Portfolio Stress Metrics
```python
{
    'avg_exit_time': 7.3,
    'exit_time_volatility': 2.1,
    'avg_multiple': 2.4,
    'percent_losers': 15.2,
    'capital_at_risk_5th': 0.8,
    'stress_scenarios': {
        'recession_multiple': 1.68,
        'boom_multiple': 3.12
    }
}
```

## 🎯 Use Cases

### For Limited Partners (LPs)
- **Capital Planning**: Forecast future capital calls and distributions
- **Liquidity Management**: Plan for secondary market transactions
- **Risk Assessment**: Portfolio stress testing and scenario analysis
- **Performance Monitoring**: Track fund performance against benchmarks

### For General Partners (GPs)
- **Portfolio Construction**: Optimize vintage year diversification
- **Exit Strategy Planning**: Model optimal exit timing
- **Investor Reporting**: Provide sophisticated liquidity analytics
- **Fundraising**: Demonstrate sophisticated risk management

### For Secondary Market Participants
- **Pricing Models**: Estimate fair value for secondary transactions
- **Risk Assessment**: Evaluate liquidity risk of portfolio positions
- **Market Timing**: Identify optimal entry/exit points

## 🔧 Advanced Features

### Custom Scenarios
```python
# Custom stress scenarios
framework.add_stress_scenario('severe_recession', {
    'exit_time_multiplier': 2.0,
    'multiple_multiplier': 0.5,
    'market_condition_shift': 'poor'
})
```

### Custom Visualizations
```python
# Create custom dashboard
custom_dashboard = dashboard.create_comprehensive_dashboard(
    save_path='custom_dashboard.html'
)
```

### Integration with Market Data
The framework can integrate with the S&P 500 data provided in `archive-2/` for market condition analysis and correlation studies.

## 📋 Dependencies

- **Python 3.8+**
- **NumPy**: Numerical computing
- **Pandas**: Data manipulation
- **Lifelines**: Survival analysis
- **Plotly**: Interactive visualizations
- **Scikit-learn**: Machine learning utilities
- **Matplotlib/Seaborn**: Statistical plotting

## 🧪 Testing

Run the test suite:
```bash
pytest tests/
```

## 📚 Documentation

- **API Reference**: Detailed function documentation
- **Methodology Guide**: Statistical methods and assumptions
- **Best Practices**: Implementation guidelines
- **Case Studies**: Real-world application examples

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 📞 Support

For questions and support:
- **Documentation**: Check the comprehensive docs
- **Issues**: Submit GitHub issues for bugs
- **Discussions**: Use GitHub Discussions for questions

## 🎯 Roadmap

- [ ] Enhanced market condition modeling
- [ ] Real-time data integration
- [ ] Advanced machine learning models
- [ ] Web-based dashboard interface
- [ ] API for integration with other systems

---

**Built for sophisticated private market liquidity analysis and risk management.**
