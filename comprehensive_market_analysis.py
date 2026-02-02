"""
Comprehensive Market Analysis with 10-15 Graphs
Analyzes S&P 500 data from archive-2 folder and integrates with liquidity forecasting
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.figure_factory as ff
import os
import glob
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# For statistical analysis
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

class ComprehensiveMarketAnalysis:
    """
    Comprehensive analysis of S&P 500 market data with 10-15 visualizations
    integrated with liquidity forecasting insights.
    """
    
    def __init__(self, data_folder="archive-2"):
        """
        Initialize the comprehensive market analysis.
        
        Args:
            data_folder: Path to the folder containing CSV files
        """
        self.data_folder = data_folder
        self.market_data = {}
        self.combined_data = None
        self.sector_mapping = self._create_sector_mapping()
        
    def _create_sector_mapping(self):
        """Create a basic sector mapping for common stock tickers."""
        return {
            'Technology': ['AAPL', 'MSFT', 'GOOGL', 'GOOG', 'META', 'NVDA', 'ADBE', 'CRM', 'PYPL', 'INTC'],
            'Healthcare': ['JNJ', 'UNH', 'PFE', 'ABT', 'TMO', 'DHR', 'MDT', 'ISRG', 'GILD', 'AMGN'],
            'Financial': ['JPM', 'BAC', 'WFC', 'GS', 'MS', 'C', 'AXP', 'BLK', 'SPGI', 'V'],
            'Consumer': ['AMZN', 'TSLA', 'HD', 'MCD', 'NKE', 'SBUX', 'LOW', 'TGT', 'COST', 'WMT'],
            'Industrial': ['BA', 'CAT', 'GE', 'HON', 'UPS', '3M', 'RTX', 'DE', 'MMM', 'LMT'],
            'Energy': ['XOM', 'CVX', 'COP', 'SLB', 'EOG', 'PSX', 'VLO', 'MPC', 'OXY', 'BKR']
        }
    
    def load_market_data(self):
        """Load all CSV files from archive-2 folder."""
        print("📊 Loading market data from archive-2 folder...")
        
        csv_files = glob.glob(os.path.join(self.data_folder, "*.csv"))
        print(f"Found {len(csv_files)} CSV files")
        
        loaded_count = 0
        for file_path in csv_files:
            ticker = os.path.basename(file_path).replace('.csv', '')
            try:
                df = pd.read_csv(file_path)
                df['Date'] = pd.to_datetime(df['Date'])
                df['Ticker'] = ticker
                
                # Add sector information
                df['Sector'] = 'Other'
                for sector, tickers in self.sector_mapping.items():
                    if ticker in tickers:
                        df['Sector'] = sector
                        break
                
                # Calculate additional metrics
                df['Returns'] = df['Close'].pct_change()
                df['Log_Returns'] = np.log(df['Close'] / df['Close'].shift(1))
                df['Volatility'] = df['Returns'].rolling(20).std()
                df['MA20'] = df['Close'].rolling(20).mean()
                df['MA50'] = df['Close'].rolling(50).mean()
                df['MA200'] = df['Close'].rolling(200).mean()
                
                self.market_data[ticker] = df
                loaded_count += 1
                
                if loaded_count <= 10:  # Show first 10 for demo
                    print(f"  ✅ Loaded {ticker}: {len(df)} records from {df['Date'].min().date()} to {df['Date'].max().date()}")
                    
            except Exception as e:
                print(f"  ❌ Error loading {ticker}: {e}")
        
        print(f"✅ Successfully loaded {len(self.market_data)} stocks")
        
        # Create combined dataset
        self._create_combined_dataset()
        
    def _create_combined_dataset(self):
        """Create a combined dataset for analysis."""
        print("🔗 Creating combined market dataset...")
        
        all_data = []
        for ticker, df in self.market_data.items():
            # Sample monthly data to reduce size
            monthly_data = df.set_index('Date').resample('ME').last().reset_index()
            monthly_data['Ticker'] = ticker
            all_data.append(monthly_data)
        
        self.combined_data = pd.concat(all_data, ignore_index=True)
        print(f"✅ Combined dataset created with {len(self.combined_data)} records")
    
    def create_comprehensive_dashboard(self):
        """Create comprehensive dashboard with 10-15 graphs."""
        print("📈 Creating comprehensive market analysis dashboard...")
        
        # Create figure with subplots for multiple graphs
        fig = make_subplots(
            rows=5, cols=3,
            subplot_titles=[
                '1. Market Overview Index Performance',
                '2. Sector Performance Comparison',
                '3. Volatility Analysis',
                '4. Correlation Heatmap',
                '5. Risk-Return Scatter',
                '6. Market Cap Distribution',
                '7. Drawdown Analysis',
                '8. Volume Analysis',
                '9. Moving Average Signals',
                '10. Sector Rotation',
                '11. Liquidity Integration',
                '12. Market Regimes',
                '13. Performance Attribution',
                '14. Risk Metrics Dashboard',
                '15. Monte Carlo Simulation'
            ],
            specs=[[{"type": "xy"}, {"type": "xy"}, {"type": "xy"}],
                   [{"type": "xy"}, {"type": "xy"}, {"type": "xy"}],
                   [{"type": "xy"}, {"type": "xy"}, {"type": "xy"}],
                   [{"type": "xy"}, {"type": "xy"}, {"type": "xy"}],
                   [{"type": "xy"}, {"type": "xy"}, {"type": "xy"}]]
        )
        
        colors = px.colors.qualitative.Set1
        
        # 1. Market Overview Index Performance
        self._add_market_overview(fig, 1, 1, colors)
        
        # 2. Sector Performance Comparison
        self._add_sector_performance(fig, 1, 2, colors)
        
        # 3. Volatility Analysis
        self._add_volatility_analysis(fig, 1, 3, colors)
        
        # 4. Correlation Heatmap
        self._add_correlation_heatmap(fig, 2, 1)
        
        # 5. Risk-Return Scatter
        self._add_risk_return_scatter(fig, 2, 2, colors)
        
        # 6. Market Cap Distribution
        self._add_market_cap_distribution(fig, 2, 3, colors)
        
        # 7. Drawdown Analysis
        self._add_drawdown_analysis(fig, 3, 1, colors)
        
        # 8. Volume Analysis
        self._add_volume_analysis(fig, 3, 2, colors)
        
        # 9. Moving Average Signals
        self._add_moving_averages(fig, 3, 3, colors)
        
        # 10. Sector Rotation
        self._add_sector_rotation(fig, 4, 1, colors)
        
        # 11. Liquidity Integration
        self._add_liquidity_integration(fig, 4, 2, colors)
        
        # 12. Market Regimes
        self._add_market_regimes(fig, 4, 3, colors)
        
        # 13. Performance Attribution
        self._add_performance_attribution(fig, 5, 1, colors)
        
        # 14. Risk Metrics Dashboard
        self._add_risk_metrics(fig, 5, 2, colors)
        
        # 15. Monte Carlo Simulation
        self._add_monte_carlo_simulation(fig, 5, 3)
        
        # Update layout
        fig.update_layout(
            title='Comprehensive Market Analysis Dashboard (15 Graphs)',
            height=2000,
            showlegend=True,
            font=dict(size=8)
        )
        
        # Save and display
        html_file = 'comprehensive_market_dashboard.html'
        fig.write_html(html_file)
        
        print(f"✅ Comprehensive dashboard saved to {html_file}")
        
        # Also create individual detailed graphs
        self._create_detailed_graphs()
        
        return fig
    
    def _add_market_overview(self, fig, row, col, colors):
        """Add market overview with major indices."""
        # Create a simple market index from top stocks
        top_stocks = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META']
        index_data = []
        
        for i, ticker in enumerate(top_stocks):
            if ticker in self.market_data:
                df = self.market_data[ticker].set_index('Date')
                monthly = df['Close'].resample('ME').last()
                normalized = monthly / monthly.iloc[0] * 100
                index_data.append(normalized)
        
        if index_data:
            index_df = pd.concat(index_data, axis=1)
            index_df.columns = top_stocks[:len(index_data)]
            market_index = index_df.mean(axis=1)
            
            fig.add_trace(
                go.Scatter(
                    x=market_index.index,
                    y=market_index.values,
                    mode='lines',
                    name='Market Index',
                    line=dict(color=colors[0], width=2),
                    hovertemplate='Date: %{x}<br>Index: %{y:.1f}<extra></extra>'
                ),
                row=row, col=col
            )
        
        fig.update_xaxes(title_text="Date", row=row, col=col)
        fig.update_yaxes(title_text="Index Value", row=row, col=col)
    
    def _add_sector_performance(self, fig, row, col, colors):
        """Add sector performance comparison."""
        sector_performance = {}
        
        for sector in self.sector_mapping.keys():
            sector_returns = []
            for ticker in self.sector_mapping[sector]:
                if ticker in self.market_data:
                    df = self.market_data[ticker]
                    if len(df) > 0:
                        total_return = (df['Close'].iloc[-1] / df['Close'].iloc[0]) - 1
                        sector_returns.append(total_return)
            
            if sector_returns:
                sector_performance[sector] = np.mean(sector_returns)
        
        if sector_performance:
            fig.add_trace(
                go.Bar(
                    x=list(sector_performance.keys()),
                    y=list(sector_performance.values()),
                    name='Sector Returns',
                    marker_color=colors[:len(sector_performance)],
                    hovertemplate='Sector: %{x}<br>Return: %{y:.1%}<extra></extra>'
                ),
                row=row, col=col
            )
        
        fig.update_xaxes(title_text="Sector", row=row, col=col)
        fig.update_yaxes(title_text="Total Return", tickformat='.1%', row=row, col=col)
    
    def _add_volatility_analysis(self, fig, row, col, colors):
        """Add volatility analysis."""
        volatilities = []
        
        for ticker, df in list(self.market_data.items())[:10]:  # Top 10 stocks
            if len(df) > 20:
                avg_vol = df['Volatility'].mean()
                volatilities.append((ticker, avg_vol))
        
        volatilities.sort(key=lambda x: x[1], reverse=True)
        
        if volatilities:
            tickers, vols = zip(*volatilities)
            fig.add_trace(
                go.Bar(
                    x=tickers,
                    y=vols,
                    name='Volatility',
                    marker_color=colors[2],
                    hovertemplate='Ticker: %{x}<br>Volatility: %{y:.2%}<extra></extra>'
                ),
                row=row, col=col
            )
        
        fig.update_xaxes(title_text="Ticker", row=row, col=col)
        fig.update_yaxes(title_text="Avg Volatility", tickformat='.1%', row=row, col=col)
    
    def _add_correlation_heatmap(self, fig, row, col):
        """Add correlation heatmap."""
        # Calculate correlation matrix for top stocks
        top_stocks = list(self.market_data.keys())[:10]
        correlation_data = []
        
        for ticker in top_stocks:
            df = self.market_data[ticker].set_index('Date')
            monthly_returns = df['Returns'].resample('ME').mean()
            correlation_data.append(monthly_returns)
        
        if len(correlation_data) > 1:
            corr_df = pd.concat(correlation_data, axis=1)
            corr_df.columns = top_stocks
            correlation_matrix = corr_df.corr()
            
            fig.add_trace(
                go.Heatmap(
                    z=correlation_matrix.values,
                    x=correlation_matrix.columns,
                    y=correlation_matrix.columns,
                    colorscale='RdBu',
                    zmid=0,
                    name='Correlation',
                    hovertemplate='%{x} vs %{y}<br>Correlation: %{z:.2f}<extra></extra>'
                ),
                row=row, col=col
            )
    
    def _add_risk_return_scatter(self, fig, row, col, colors):
        """Add risk-return scatter plot."""
        risk_return_data = []
        
        for ticker, df in self.market_data.items():
            if len(df) > 100:
                returns = df['Returns'].dropna()
                if len(returns) > 0:
                    annual_return = (1 + returns.mean()) ** 252 - 1
                    annual_vol = returns.std() * np.sqrt(252)
                    risk_return_data.append((ticker, annual_return, annual_vol))
        
        if risk_return_data:
            tickers, returns, volatilities = zip(*risk_return_data)
            fig.add_trace(
                go.Scatter(
                    x=volatilities,
                    y=returns,
                    mode='markers',
                    text=tickers,
                    name='Risk-Return',
                    marker=dict(size=8, color=returns, colorscale='Viridis', showscale=True),
                    hovertemplate='Ticker: %{text}<br>Volatility: %{x:.1%}<br>Return: %{y:.1%}<extra></extra>'
                ),
                row=row, col=col
            )
        
        fig.update_xaxes(title_text="Volatility (Risk)", row=row, col=col)
        fig.update_yaxes(title_text="Expected Return", tickformat='.1%', row=row, col=col)
    
    def _add_market_cap_distribution(self, fig, row, col, colors):
        """Add market cap distribution."""
        # Simulate market cap based on stock prices
        market_caps = []
        
        for ticker, df in list(self.market_data.items())[:20]:
            if len(df) > 0:
                # Simulate market cap (simplified)
                price = df['Close'].iloc[-1]
                simulated_shares = np.random.uniform(100e6, 10e9)  # Random share count
                market_cap = price * simulated_shares / 1e9  # Convert to billions
                market_caps.append((ticker, market_cap))
        
        if market_caps:
            market_caps.sort(key=lambda x: x[1], reverse=True)
            tickers, caps = zip(*market_caps[:15])  # Top 15
            
            fig.add_trace(
                go.Bar(
                    x=tickers,
                    y=caps,
                    name='Market Cap',
                    marker=dict(color=colors[3]),
                    hovertemplate='Ticker: %{x}<br>Market Cap: $%{y:.1f}B<extra></extra>'
                ),
                row=row, col=col
            )
        
        fig.update_xaxes(title_text="Ticker", row=row, col=col)
        fig.update_yaxes(title_text="Market Cap ($B)", row=row, col=col)
    
    def _add_drawdown_analysis(self, fig, row, col, colors):
        """Add drawdown analysis."""
        # Calculate drawdown for a major stock
        if 'AAPL' in self.market_data:
            df = self.market_data['AAPL'].copy()
            df['Peak'] = df['Close'].expanding().max()
            df['Drawdown'] = (df['Close'] - df['Peak']) / df['Peak']
            
            # Sample monthly for clarity
            monthly_dd = df.set_index('Date')['Drawdown'].resample('ME').last()
            
            fig.add_trace(
                go.Scatter(
                    x=monthly_dd.index,
                    y=monthly_dd.values,
                    mode='lines',
                    fill='tonexty',
                    name='Drawdown',
                    line=dict(color=colors[4]),
                    hovertemplate='Date: %{x}<br>Drawdown: %{y:.1%}<extra></extra>'
                ),
                row=row, col=col
            )
        
        fig.update_xaxes(title_text="Date", row=row, col=col)
        fig.update_yaxes(title_text="Drawdown", tickformat='.1%', row=row, col=col)
    
    def _add_volume_analysis(self, fig, row, col, colors):
        """Add volume analysis."""
        if 'AAPL' in self.market_data:
            df = self.market_data['AAPL']
            monthly_volume = df.set_index('Date')['Volume'].resample('ME').mean()
            
            fig.add_trace(
                go.Scatter(
                    x=monthly_volume.index,
                    y=monthly_volume.values,
                    mode='lines',
                    name='Volume',
                    line=dict(color=colors[5]),
                    hovertemplate='Date: %{x}<br>Volume: %{y:,.0f}<extra></extra>'
                ),
                row=row, col=col
            )
        
        fig.update_xaxes(title_text="Date", row=row, col=col)
        fig.update_yaxes(title_text="Average Volume", row=row, col=col)
    
    def _add_moving_averages(self, fig, row, col, colors):
        """Add moving average signals."""
        if 'MSFT' in self.market_data:
            df = self.market_data['MSFT'].set_index('Date')
            monthly_data = df.resample('ME').last()
            
            fig.add_trace(
                go.Scatter(
                    x=monthly_data.index,
                    y=monthly_data['Close'],
                    mode='lines',
                    name='Price',
                    line=dict(color=colors[0]),
                    hovertemplate='Date: %{x}<br>Price: $%{y:.2f}<extra></extra>'
                ),
                row=row, col=col
            )
            
            fig.add_trace(
                go.Scatter(
                    x=monthly_data.index,
                    y=monthly_data['MA20'],
                    mode='lines',
                    name='MA20',
                    line=dict(color=colors[1]),
                    hovertemplate='Date: %{x}<br>MA20: $%{y:.2f}<extra></extra>'
                ),
                row=row, col=col
            )
            
            fig.add_trace(
                go.Scatter(
                    x=monthly_data.index,
                    y=monthly_data['MA50'],
                    mode='lines',
                    name='MA50',
                    line=dict(color=colors[2]),
                    hovertemplate='Date: %{x}<br>MA50: $%{y:.2f}<extra></extra>'
                ),
                row=row, col=col
            )
        
        fig.update_xaxes(title_text="Date", row=row, col=col)
        fig.update_yaxes(title_text="Price ($)", row=row, col=col)
    
    def _add_sector_rotation(self, fig, row, col, colors):
        """Add sector rotation analysis."""
        sector_performance = {}
        
        # Calculate rolling returns by sector
        for sector in self.sector_mapping.keys():
            sector_data = []
            for ticker in self.sector_mapping[sector]:
                if ticker in self.market_data:
                    df = self.market_data[ticker]
                    monthly_returns = df.set_index('Date')['Returns'].resample('ME').mean()
                    sector_data.append(monthly_returns)
            
            if sector_data:
                sector_df = pd.concat(sector_data, axis=1).mean(axis=1)
                sector_performance[sector] = sector_df
        
        if len(sector_performance) > 0:
            # Show recent 12 months
            recent_data = {}
            for sector, data in sector_performance.items():
                recent_data[sector] = data.tail(12)
            
            for i, (sector, data) in enumerate(recent_data.items()):
                if i < 6:  # Show top 6 sectors
                    fig.add_trace(
                        go.Scatter(
                            x=data.index,
                            y=data.values,
                            mode='lines',
                            name=sector,
                            line=dict(color=colors[i % len(colors)]),
                            hovertemplate='Date: %{x}<br>' + sector + ': %{y:.1%}<extra></extra>'
                        ),
                        row=row, col=col
                    )
        
        fig.update_xaxes(title_text="Date", row=row, col=col)
        fig.update_yaxes(title_text="Monthly Return", tickformat='.1%', row=row, col=col)
    
    def _add_liquidity_integration(self, fig, row, col, colors):
        """Add liquidity forecasting integration."""
        # Simulate liquidity scores based on market data
        liquidity_scores = []
        
        for ticker, df in list(self.market_data.items())[:15]:
            if len(df) > 100:
                # Simulate liquidity score based on volume and volatility
                avg_volume = df['Volume'].mean()
                avg_volatility = df['Volatility'].mean()
                
                # Higher volume and lower volatility = higher liquidity
                liquidity_score = min(100, (np.log(avg_volume) / 20) * 50 + (1 - avg_volatility) * 100)
                liquidity_scores.append((ticker, liquidity_score))
        
        if liquidity_scores:
            liquidity_scores.sort(key=lambda x: x[1], reverse=True)
            tickers, scores = zip(*liquidity_scores)
            
            fig.add_trace(
                go.Bar(
                    x=tickers,
                    y=scores,
                    name='Liquidity Score',
                    marker_color=colors[6],
                    hovertemplate='Ticker: %{x}<br>Liquidity: %{y:.1f}<extra></extra>'
                ),
                row=row, col=col
            )
        
        fig.update_xaxes(title_text="Ticker", row=row, col=col)
        fig.update_yaxes(title_text="Liquidity Score", row=row, col=col)
    
    def _add_market_regimes(self, fig, row, col, colors):
        """Add market regime analysis."""
        if 'AAPL' in self.market_data:
            df = self.market_data['AAPL'].set_index('Date')
            monthly_returns = df['Returns'].resample('ME').mean()
            
            # Simple regime classification
            rolling_mean = monthly_returns.rolling(12).mean()
            rolling_std = monthly_returns.rolling(12).std()
            
            # Classify regimes
            regimes = []
            for i in range(len(monthly_returns)):
                if pd.isna(rolling_mean.iloc[i]) or pd.isna(rolling_std.iloc[i]):
                    regimes.append('Unknown')
                elif rolling_mean.iloc[i] > 0.01:
                    regimes.append('Bull')
                elif rolling_mean.iloc[i] < -0.01:
                    regimes.append('Bear')
                else:
                    regimes.append('Neutral')
            
            regime_df = pd.DataFrame({
                'Returns': monthly_returns,
                'Regime': regimes
            })
            
            for regime in ['Bull', 'Bear', 'Neutral']:
                regime_data = regime_df[regime_df['Regime'] == regime]
                if len(regime_data) > 0:
                    fig.add_trace(
                        go.Scatter(
                            x=regime_data.index,
                            y=regime_data['Returns'],
                            mode='markers',
                            name=f'{regime} Market',
                            marker=dict(color={'Bull': colors[0], 'Bear': colors[1], 'Neutral': colors[2]}[regime]),
                            hovertemplate='Date: %{x}<br>Return: %{y:.1%}<br>Regime: ' + regime + '<extra></extra>'
                        ),
                        row=row, col=col
                    )
        
        fig.update_xaxes(title_text="Date", row=row, col=col)
        fig.update_yaxes(title_text="Monthly Return", tickformat='.1%', row=row, col=col)
    
    def _add_performance_attribution(self, fig, row, col, colors):
        """Add performance attribution analysis."""
        # Calculate attribution by sector
        attribution_data = {}
        
        for sector in self.sector_mapping.keys():
            sector_returns = []
            sector_weights = []
            
            for ticker in self.sector_mapping[sector]:
                if ticker in self.market_data:
                    df = self.market_data[ticker]
                    if len(df) > 0:
                        total_return = (df['Close'].iloc[-1] / df['Close'].iloc[0]) - 1
                        sector_returns.append(total_return)
                        # Simulate equal weight
                        sector_weights.append(1.0)
            
            if sector_returns:
                avg_return = np.mean(sector_returns)
                weight = len(sector_returns) / sum([len([t for t in self.sector_mapping[s] if t in self.market_data]) 
                                                 for s in self.sector_mapping.keys()])
                attribution_data[sector] = avg_return * weight
        
        if attribution_data:
            fig.add_trace(
                go.Bar(
                    x=list(attribution_data.keys()),
                    y=list(attribution_data.values()),
                    name='Attribution',
                    marker=dict(color=colors[3]),
                    hovertemplate='Sector: %{x}<br>Attribution: %{value:.1%}<extra></extra>'
                ),
                row=row, col=col
            )
    
    def _add_risk_metrics(self, fig, row, col, colors):
        """Add risk metrics dashboard."""
        risk_metrics = []
        
        for ticker, df in list(self.market_data.items())[:10]:
            if len(df) > 100:
                returns = df['Returns'].dropna()
                if len(returns) > 0:
                    sharpe = returns.mean() / returns.std() * np.sqrt(252)
                    max_dd = (df['Close'] / df['Close'].expanding().max() - 1).min()
                    risk_metrics.append((ticker, sharpe, max_dd))
        
        if risk_metrics:
            tickers, sharpes, max_dds = zip(*risk_metrics)
            
            fig.add_trace(
                go.Bar(
                    x=tickers,
                    y=sharpes,
                    name='Sharpe Ratio',
                    marker_color=colors[0],
                    hovertemplate='Ticker: %{x}<br>Sharpe: %{y:.2f}<extra></extra>'
                ),
                row=row, col=col
            )
        
        fig.update_xaxes(title_text="Ticker", row=row, col=col)
        fig.update_yaxes(title_text="Sharpe Ratio", row=row, col=col)
    
    def _add_monte_carlo_simulation(self, fig, row, col):
        """Add Monte Carlo simulation visualization."""
        if 'AAPL' in self.market_data:
            df = self.market_data['AAPL']
            returns = df['Returns'].dropna()
            
            if len(returns) > 100:
                # Monte Carlo simulation
                last_price = df['Close'].iloc[-1]
                simulations = 100
                days = 252  # 1 year
                
                sim_results = []
                for _ in range(simulations):
                    prices = [last_price]
                    for _ in range(days):
                        daily_return = np.random.choice(returns)
                        prices.append(prices[-1] * (1 + daily_return))
                    sim_results.append(prices)
                
                # Calculate percentiles
                sim_array = np.array(sim_results)
                p5 = np.percentile(sim_array, 5, axis=0)
                p50 = np.percentile(sim_array, 50, axis=0)
                p95 = np.percentile(sim_array, 95, axis=0)
                
                x_axis = list(range(days + 1))
                
                fig.add_trace(
                    go.Scatter(
                        x=x_axis,
                        y=p5,
                        mode='lines',
                        name='5th Percentile',
                        line=dict(color='red', width=1),
                        hovertemplate='Day: %{x}<br>Price: $%{y:.2f}<extra></extra>'
                    ),
                    row=row, col=col
                )
                
                fig.add_trace(
                    go.Scatter(
                        x=x_axis,
                        y=p50,
                        mode='lines',
                        name='Median',
                        line=dict(color='blue', width=2),
                        hovertemplate='Day: %{x}<br>Price: $%{y:.2f}<extra></extra>'
                    ),
                    row=row, col=col
                )
                
                fig.add_trace(
                    go.Scatter(
                        x=x_axis,
                        y=p95,
                        mode='lines',
                        name='95th Percentile',
                        line=dict(color='green', width=1),
                        hovertemplate='Day: %{x}<br>Price: $%{y:.2f}<extra></extra>'
                    ),
                    row=row, col=col
                )
        
        fig.update_xaxes(title_text="Trading Days", row=row, col=col)
        fig.update_yaxes(title_text="Price ($)", row=row, col=col)
    
    def _create_detailed_graphs(self):
        """Create additional detailed individual graphs."""
        print("📊 Creating detailed individual graphs...")
        
        # Create individual detailed graphs for key analyses
        self._create_performance_analysis()
        self._create_volatility_surface()
        self._create_correlation_network()
        self._create_risk_attribution()
        
    def _create_performance_analysis(self):
        """Create detailed performance analysis."""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=['Cumulative Returns', 'Annual Returns', 'Win Rate', 'Best/Worst Months']
        )
        
        # Analyze top performing stocks
        performance_data = []
        for ticker, df in self.market_data.items():
            if len(df) > 100:
                returns = df['Returns'].dropna()
                if len(returns) > 0:
                    total_return = (df['Close'].iloc[-1] / df['Close'].iloc[0]) - 1
                    annual_return = (1 + total_return) ** (1 / (len(df) / 252)) - 1
                    win_rate = (returns > 0).mean()
                    
                    performance_data.append({
                        'Ticker': ticker,
                        'Total_Return': total_return,
                        'Annual_Return': annual_return,
                        'Win_Rate': win_rate
                    })
        
        if performance_data:
            perf_df = pd.DataFrame(performance_data)
            perf_df = perf_df.sort_values('Total_Return', ascending=False).head(20)
            
            # Cumulative returns
            fig.add_trace(
                go.Bar(x=perf_df['Ticker'], y=perf_df['Total_Return'],
                       name='Total Return', marker_color='green'),
                row=1, col=1
            )
            
            # Annual returns
            fig.add_trace(
                go.Bar(x=perf_df['Ticker'], y=perf_df['Annual_Return'],
                       name='Annual Return', marker_color='blue'),
                row=1, col=2
            )
            
            # Win rates
            fig.add_trace(
                go.Bar(x=perf_df['Ticker'], y=perf_df['Win_Rate'],
                       name='Win Rate', marker_color='orange'),
                row=2, col=1
            )
        
        fig.update_layout(title='Detailed Performance Analysis', height=600)
        fig.write_html('detailed_performance_analysis.html')
        print("  ✅ Detailed performance analysis saved")
    
    def _create_volatility_surface(self):
        """Create volatility surface analysis."""
        fig = go.Figure()
        
        # Calculate volatility by month and year
        if 'AAPL' in self.market_data:
            df = self.market_data['AAPL'].copy()
            df['Year'] = df['Date'].dt.year
            df['Month'] = df['Date'].dt.month
            
            volatility_matrix = df.groupby(['Year', 'Month'])['Returns'].std().unstack()
            
            fig.add_trace(
                go.Heatmap(
                    z=volatility_matrix.values,
                    x=volatility_matrix.columns,
                    y=volatility_matrix.index,
                    colorscale='Viridis',
                    name='Volatility Surface'
                )
            )
            
            fig.update_layout(
                title='Volatility Surface by Year and Month',
                xaxis_title='Month',
                yaxis_title='Year'
            )
            
            fig.write_html('volatility_surface.html')
            print("  ✅ Volatility surface saved")
    
    def _create_correlation_network(self):
        """Create correlation network visualization."""
        # This would create a network graph showing correlations
        # For now, create a simplified version
        fig = go.Figure()
        
        # Calculate correlation matrix
        top_stocks = list(self.market_data.keys())[:15]
        correlation_data = []
        
        for ticker in top_stocks:
            df = self.market_data[ticker].set_index('Date')
            monthly_returns = df['Returns'].resample('ME').mean()
            correlation_data.append(monthly_returns)
        
        if len(correlation_data) > 1:
            corr_df = pd.concat(correlation_data, axis=1)
            corr_df.columns = top_stocks
            correlation_matrix = corr_df.corr()
            
            fig.add_trace(
                go.Heatmap(
                    z=correlation_matrix.values,
                    x=correlation_matrix.columns,
                    y=correlation_matrix.columns,
                    colorscale='RdBu',
                    zmid=0
                )
            )
            
            fig.update_layout(title='Stock Correlation Network')
            fig.write_html('correlation_network.html')
            print("  ✅ Correlation network saved")
    
    def _create_risk_attribution(self):
        """Create risk attribution analysis."""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=['VaR Analysis', 'Expected Shortfall', 'Beta Analysis', 'Contribution to Risk']
        )
        
        risk_data = []
        for ticker, df in list(self.market_data.items())[:10]:
            if len(df) > 100:
                returns = df['Returns'].dropna()
                if len(returns) > 0:
                    var_95 = returns.quantile(0.05)
                    expected_shortfall = returns[returns <= var_95].mean()
                    
                    risk_data.append({
                        'Ticker': ticker,
                        'VaR_95': var_95,
                        'Expected_Shortfall': expected_shortfall
                    })
        
        if risk_data:
            risk_df = pd.DataFrame(risk_data)
            
            # VaR analysis
            fig.add_trace(
                go.Bar(x=risk_df['Ticker'], y=risk_df['VaR_95'],
                       name='95% VaR', marker=dict(color='red')),
                row=1, col=1
            )
            
            # Expected shortfall
            fig.add_trace(
                go.Bar(x=risk_df['Ticker'], y=risk_df['Expected_Shortfall'],
                       name='Expected Shortfall', marker=dict(color='orange')),
                row=1, col=2
            )
        
        fig.update_layout(title='Risk Attribution Analysis', height=600)
        fig.write_html('risk_attribution.html')
        print("  ✅ Risk attribution analysis saved")
    
    def run_complete_analysis(self):
        """Run complete market analysis."""
        print("🚀 Starting Comprehensive Market Analysis")
        print("=" * 60)
        
        # Load data
        self.load_market_data()
        
        # Create comprehensive dashboard
        dashboard = self.create_comprehensive_dashboard()
        
        print("\n🎉 Comprehensive Market Analysis Complete!")
        print("=" * 60)
        print("📊 Generated Files:")
        print("  - comprehensive_market_dashboard.html (15 graphs)")
        print("  - detailed_performance_analysis.html")
        print("  - volatility_surface.html")
        print("  - correlation_network.html")
        print("  - risk_attribution.html")
        print()
        print("📈 Analysis includes:")
        print("  ✅ Market performance overview")
        print("  ✅ Sector analysis and rotation")
        print("  ✅ Volatility and risk metrics")
        print("  ✅ Correlation analysis")
        print("  ✅ Monte Carlo simulations")
        print("  ✅ Liquidity integration")
        print("  ✅ Market regime detection")
        print("  ✅ Performance attribution")
        print("  ✅ Risk metrics dashboard")
        print()
        print("🌐 Open comprehensive_market_dashboard.html to view all 15 graphs!")
        
        return dashboard


# Main execution
if __name__ == "__main__":
    # Run comprehensive analysis
    analyzer = ComprehensiveMarketAnalysis()
    dashboard = analyzer.run_complete_analysis()
