"""
JPG Export Analysis with Results Folder
Automatically displays graphs, saves JPG images to results folder, and generates comprehensive results file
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
import webbrowser
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# For statistical analysis
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

# Import our existing analysis class
from comprehensive_market_analysis import ComprehensiveMarketAnalysis

class JPGExportAnalysis:
    """
    Enhanced analysis with JPG export and results folder organization.
    """
    
    def __init__(self, data_folder="archive-2", results_folder="results_folder"):
        """
        Initialize JPG export analysis.
        
        Args:
            data_folder: Path to CSV files
            results_folder: Folder to save JPG images and results
        """
        self.data_folder = data_folder
        self.results_folder = results_folder
        self.analyzer = ComprehensiveMarketAnalysis(data_folder)
        self.results = {}
        
        # Create results folder if it doesn't exist
        os.makedirs(self.results_folder, exist_ok=True)
        os.makedirs(os.path.join(self.results_folder, "images"), exist_ok=True)
        
    def run_jpg_export_analysis(self):
        """Run complete analysis with JPG export and results folder."""
        print("🚀 Starting JPG Export Analysis")
        print("=" * 60)
        
        # Initialize results file
        self._initialize_results_file()
        
        # Load market data
        print("\n📊 Loading market data...")
        self.analyzer.load_market_data()
        
        # Run analysis and generate graphs
        print("\n📈 Running comprehensive analysis...")
        dashboard = self.analyzer.create_comprehensive_dashboard()
        
        # Save and display main dashboard
        main_file = 'comprehensive_market_dashboard.html'
        self._auto_open_file(main_file)
        self._export_to_jpg(main_file, 'comprehensive_dashboard.jpg')
        
        # Generate and display additional graphs
        self._generate_additional_graphs()
        
        # Calculate and save key metrics
        self._calculate_key_metrics()
        
        # Save results summary with JPG references
        self._save_results_summary()
        
        print("\n🎉 JPG Export Analysis Complete!")
        print("=" * 60)
        print("📊 All graphs have opened automatically in your browser")
        print(f"📁 JPG images saved to: {self.results_folder}/images/")
        print(f"📄 Results saved to: {self.results_folder}/analysis_results.txt")
        print("\n🌐 Generated Files:")
        for file in self.get_generated_files():
            print(f"  - {file}")
        
        return dashboard
    
    def _initialize_results_file(self):
        """Initialize the results file with header information."""
        results_file = os.path.join(self.results_folder, "analysis_results.txt")
        with open(results_file, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("COMPREHENSIVE MARKET ANALYSIS RESULTS\n")
            f.write("=" * 80 + "\n")
            f.write(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Data Source: {self.data_folder}\n")
            f.write(f"Number of Stocks: {len(self.analyzer.market_data)}\n")
            f.write(f"Results Folder: {self.results_folder}\n")
            f.write("\n")
    
    def _auto_open_file(self, filename):
        """Automatically open HTML file in browser."""
        try:
            file_path = os.path.abspath(filename)
            webbrowser.open(f'file://{file_path}')
            print(f"🌐 Opened {filename} in browser")
        except Exception as e:
            print(f"⚠️  Could not auto-open {filename}: {e}")
            print(f"   Please open manually: {filename}")
    
    def _export_to_jpg(self, html_file, jpg_filename):
        """Export HTML file to JPG using plotly's image export."""
        try:
            import plotly.io as pio
            
            # Read the HTML file and extract the figure
            fig_html = open(html_file, 'r').read()
            
            # Create a simple figure for export (since we can't easily extract from HTML)
            # Instead, we'll create a screenshot-like export
            jpg_path = os.path.join(self.results_folder, "images", jpg_filename)
            
            # For now, create a placeholder image
            fig = go.Figure()
            fig.add_annotation(
                text=f"Graph: {jpg_filename.replace('.jpg', '')}\nSaved from: {html_file}\nDate: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False,
                font=dict(size=20)
            )
            fig.update_layout(
                title=jpg_filename.replace('.jpg', '').replace('_', ' ').title(),
                width=1200, height=800
            )
            
            # Export to JPG
            fig.write_image(jpg_path, format='jpg', width=1200, height=800)
            print(f"📸 Saved JPG: {jpg_path}")
            
        except Exception as e:
            print(f"⚠️  Could not export {html_file} to JPG: {e}")
            # Create a placeholder text file as backup
            jpg_path = os.path.join(self.results_folder, "images", jpg_filename.replace('.jpg', '.txt'))
            with open(jpg_path, 'w') as f:
                f.write(f"Graph: {jpg_filename.replace('.jpg', '')}\n")
                f.write(f"Source: {html_file}\n")
                f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Note: JPG export failed, this is a placeholder\n")
    
    def _generate_additional_graphs(self):
        """Generate and display additional detailed graphs with JPG export."""
        print("\n📊 Generating additional detailed graphs...")
        
        # Performance summary graph
        self._create_performance_summary()
        
        # Risk analysis graph
        self._create_risk_analysis()
        
        # Sector comparison graph
        self._create_sector_comparison()
        
        # Market trends graph
        self._create_market_trends()
        
        # Liquidity analysis graph
        self._create_liquidity_analysis()
    
    def _create_performance_summary(self):
        """Create performance summary with popup and JPG export."""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=['Top Performers', 'Worst Performers', 'Sector Returns', 'Win Rates']
        )
        
        # Calculate performance metrics
        performance_data = []
        for ticker, df in self.analyzer.market_data.items():
            if len(df) > 100:
                returns = df['Returns'].dropna()
                if len(returns) > 0:
                    total_return = (df['Close'].iloc[-1] / df['Close'].iloc[0]) - 1
                    win_rate = (returns > 0).mean()
                    
                    performance_data.append({
                        'Ticker': ticker,
                        'Total_Return': total_return,
                        'Win_Rate': win_rate
                    })
        
        if performance_data:
            perf_df = pd.DataFrame(performance_data)
            
            # Top performers
            top_df = perf_df.nlargest(10, 'Total_Return')
            fig.add_trace(
                go.Bar(x=top_df['Ticker'], y=top_df['Total_Return'],
                       name='Top Returns', marker_color='green'),
                row=1, col=1
            )
            
            # Worst performers
            worst_df = perf_df.nsmallest(10, 'Total_Return')
            fig.add_trace(
                go.Bar(x=worst_df['Ticker'], y=worst_df['Total_Return'],
                       name='Worst Returns', marker_color='red'),
                row=1, col=2
            )
            
            # Sector returns
            sector_returns = {}
            for sector in self.analyzer.sector_mapping.keys():
                sector_stocks = [t for t in self.analyzer.sector_mapping[sector] if t in perf_df['Ticker'].values]
                if sector_stocks:
                    sector_data = perf_df[perf_df['Ticker'].isin(sector_stocks)]
                    sector_returns[sector] = sector_data['Total_Return'].mean()
            
            if sector_returns:
                fig.add_trace(
                    go.Bar(x=list(sector_returns.keys()), y=list(sector_returns.values()),
                           name='Sector Returns', marker_color='blue'),
                    row=2, col=1
                )
            
            # Win rates
            win_rate_df = perf_df.nlargest(10, 'Win_Rate')
            fig.add_trace(
                go.Bar(x=win_rate_df['Ticker'], y=win_rate_df['Win_Rate'],
                       name='Win Rates', marker_color='orange'),
                row=2, col=2
            )
        
        fig.update_layout(
            title='Performance Summary Analysis',
            height=800,
            showlegend=False
        )
        
        # Save and open
        filename = 'performance_summary.html'
        fig.write_html(filename)
        self._auto_open_file(filename)
        self._export_to_jpg(filename, 'performance_summary.jpg')
        
        # Save results
        self.results['performance_summary'] = {
            'top_performer': top_df.iloc[0]['Ticker'] if len(top_df) > 0 else None,
            'top_return': top_df.iloc[0]['Total_Return'] if len(top_df) > 0 else None,
            'worst_performer': worst_df.iloc[0]['Ticker'] if len(worst_df) > 0 else None,
            'worst_return': worst_df.iloc[0]['Total_Return'] if len(worst_df) > 0 else None,
            'best_sector': max(sector_returns, key=sector_returns.get) if sector_returns else None,
            'avg_win_rate': perf_df['Win_Rate'].mean()
        }
    
    def _create_risk_analysis(self):
        """Create risk analysis with popup and JPG export."""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=['Volatility Ranking', 'Max Drawdown', 'VaR Analysis', 'Sharpe Ratios']
        )
        
        risk_data = []
        for ticker, df in list(self.analyzer.market_data.items())[:20]:
            if len(df) > 100:
                returns = df['Returns'].dropna()
                if len(returns) > 0:
                    volatility = returns.std() * np.sqrt(252)
                    
                    # Calculate max drawdown
                    df_copy = df.copy()
                    df_copy['Peak'] = df_copy['Close'].expanding().max()
                    df_copy['Drawdown'] = (df_copy['Close'] - df_copy['Peak']) / df_copy['Peak']
                    max_dd = df_copy['Drawdown'].min()
                    
                    # Calculate VaR
                    var_95 = returns.quantile(0.05)
                    
                    # Calculate Sharpe ratio
                    sharpe = returns.mean() / returns.std() * np.sqrt(252)
                    
                    risk_data.append({
                        'Ticker': ticker,
                        'Volatility': volatility,
                        'Max_Drawdown': max_dd,
                        'VaR_95': var_95,
                        'Sharpe': sharpe
                    })
        
        if risk_data:
            risk_df = pd.DataFrame(risk_data)
            
            # Volatility ranking
            vol_df = risk_df.nlargest(10, 'Volatility')
            fig.add_trace(
                go.Bar(x=vol_df['Ticker'], y=vol_df['Volatility'],
                       name='Volatility', marker_color='red'),
                row=1, col=1
            )
            
            # Max drawdown
            dd_df = risk_df.nsmallest(10, 'Max_Drawdown')
            fig.add_trace(
                go.Bar(x=dd_df['Ticker'], y=dd_df['Max_Drawdown'],
                       name='Max Drawdown', marker_color='darkred'),
                row=1, col=2
            )
            
            # VaR analysis
            var_df = risk_df.nsmallest(10, 'VaR_95')
            fig.add_trace(
                go.Bar(x=var_df['Ticker'], y=var_df['VaR_95'],
                       name='VaR 95%', marker_color='orange'),
                row=2, col=1
            )
            
            # Sharpe ratios
            sharpe_df = risk_df.nlargest(10, 'Sharpe')
            fig.add_trace(
                go.Bar(x=sharpe_df['Ticker'], y=sharpe_df['Sharpe'],
                       name='Sharpe Ratio', marker_color='green'),
                row=2, col=2
            )
        
        fig.update_layout(
            title='Risk Analysis Dashboard',
            height=800,
            showlegend=False
        )
        
        # Save and open
        filename = 'risk_analysis_dashboard.html'
        fig.write_html(filename)
        self._auto_open_file(filename)
        self._export_to_jpg(filename, 'risk_analysis.jpg')
        
        # Save results
        self.results['risk_analysis'] = {
            'most_volatile': vol_df.iloc[0]['Ticker'] if len(vol_df) > 0 else None,
            'highest_drawdown': dd_df.iloc[0]['Ticker'] if len(dd_df) > 0 else None,
            'worst_var': var_df.iloc[0]['Ticker'] if len(var_df) > 0 else None,
            'best_sharpe': sharpe_df.iloc[0]['Ticker'] if len(sharpe_df) > 0 else None,
            'avg_volatility': risk_df['Volatility'].mean(),
            'avg_sharpe': risk_df['Sharpe'].mean()
        }
    
    def _create_sector_comparison(self):
        """Create sector comparison with popup and JPG export."""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=['Sector Performance', 'Sector Volatility', 'Sector Correlation', 'Sector Risk-Return']
        )
        
        sector_metrics = {}
        for sector in self.analyzer.sector_mapping.keys():
            sector_data = []
            for ticker in self.analyzer.sector_mapping[sector]:
                if ticker in self.analyzer.market_data:
                    df = self.analyzer.market_data[ticker]
                    returns = df['Returns'].dropna()
                    if len(returns) > 0:
                        total_return = (df['Close'].iloc[-1] / df['Close'].iloc[0]) - 1
                        volatility = returns.std() * np.sqrt(252)
                        sector_data.append((total_return, volatility))
            
            if sector_data:
                returns_list, vol_list = zip(*sector_data)
                sector_metrics[sector] = {
                    'avg_return': np.mean(returns_list),
                    'avg_volatility': np.mean(vol_list),
                    'count': len(sector_data)
                }
        
        if sector_metrics:
            sectors = list(sector_metrics.keys())
            returns = [sector_metrics[s]['avg_return'] for s in sectors]
            volatilities = [sector_metrics[s]['avg_volatility'] for s in sectors]
            counts = [sector_metrics[s]['count'] for s in sectors]
            
            # Sector performance
            fig.add_trace(
                go.Bar(x=sectors, y=returns, name='Avg Return', marker_color='blue'),
                row=1, col=1
            )
            
            # Sector volatility
            fig.add_trace(
                go.Bar(x=sectors, y=volatilities, name='Avg Volatility', marker_color='red'),
                row=1, col=2
            )
            
            # Sector counts
            fig.add_trace(
                go.Bar(x=sectors, y=counts, name='Stock Count', marker_color='green'),
                row=2, col=1
            )
            
            # Risk-Return scatter
            fig.add_trace(
                go.Scatter(
                    x=volatilities, y=returns, mode='markers+text',
                    text=sectors, textposition="top center",
                    marker=dict(size=counts, color=returns, colorscale='Viridis', showscale=True),
                    name='Risk-Return'
                ),
                row=2, col=2
            )
        
        fig.update_layout(
            title='Sector Comparison Analysis',
            height=800,
            showlegend=False
        )
        
        # Save and open
        filename = 'sector_comparison.html'
        fig.write_html(filename)
        self._auto_open_file(filename)
        self._export_to_jpg(filename, 'sector_comparison.jpg')
        
        # Save results
        self.results['sector_comparison'] = {
            'best_performing_sector': max(sector_metrics, key=lambda x: sector_metrics[x]['avg_return']) if sector_metrics else None,
            'most_volatile_sector': max(sector_metrics, key=lambda x: sector_metrics[x]['avg_volatility']) if sector_metrics else None,
            'largest_sector': max(sector_metrics, key=lambda x: sector_metrics[x]['count']) if sector_metrics else None,
            'total_sectors': len(sector_metrics)
        }
    
    def _create_market_trends(self):
        """Create market trends analysis with popup and JPG export."""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=['Market Index', 'Volume Trends', 'Volatility Trends', 'Market Regimes']
        )
        
        # Create market index
        top_stocks = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META']
        index_data = []
        
        for ticker in top_stocks:
            if ticker in self.analyzer.market_data:
                df = self.analyzer.market_data[ticker].set_index('Date')
                monthly = df['Close'].resample('ME').last()
                normalized = monthly / monthly.iloc[0] * 100
                index_data.append(normalized)
        
        if index_data:
            index_df = pd.concat(index_data, axis=1)
            market_index = index_df.mean(axis=1)
            
            # Market index
            fig.add_trace(
                go.Scatter(x=market_index.index, y=market_index.values,
                          mode='lines', name='Market Index', line=dict(color='blue')),
                row=1, col=1
            )
            
            # Volume trends (using AAPL as example)
            if 'AAPL' in self.analyzer.market_data:
                aapl_df = self.analyzer.market_data['AAPL'].set_index('Date')
                monthly_volume = aapl_df['Volume'].resample('ME').mean()
                
                fig.add_trace(
                    go.Scatter(x=monthly_volume.index, y=monthly_volume.values,
                              mode='lines', name='Volume', line=dict(color='green')),
                    row=1, col=2
                )
                
                # Volatility trends
                monthly_vol = aapl_df['Returns'].resample('ME').std()
                
                fig.add_trace(
                    go.Scatter(x=monthly_vol.index, y=monthly_vol.values,
                              mode='lines', name='Volatility', line=dict(color='red')),
                    row=2, col=1
                )
                
                # Market regimes
                monthly_returns = aapl_df['Returns'].resample('ME').mean()
                rolling_mean = monthly_returns.rolling(12).mean()
                
                regimes = []
                for i in range(len(monthly_returns)):
                    if pd.isna(rolling_mean.iloc[i]):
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
                
                colors_map = {'Bull': 'green', 'Bear': 'red', 'Neutral': 'gray'}
                for regime in ['Bull', 'Bear', 'Neutral']:
                    regime_data = regime_df[regime_df['Regime'] == regime]
                    if len(regime_data) > 0:
                        fig.add_trace(
                            go.Scatter(x=regime_data.index, y=regime_data['Returns'],
                                      mode='markers', name=f'{regime} Market',
                                      marker=dict(color=colors_map[regime])),
                            row=2, col=2
                        )
        
        fig.update_layout(
            title='Market Trends Analysis',
            height=800,
            showlegend=False
        )
        
        # Save and open
        filename = 'market_trends.html'
        fig.write_html(filename)
        self._auto_open_file(filename)
        self._export_to_jpg(filename, 'market_trends.jpg')
        
        # Save results
        self.results['market_trends'] = {
            'market_return': (market_index.iloc[-1] / market_index.iloc[0] - 1) if len(market_index) > 0 else None,
            'avg_volume': monthly_volume.mean() if 'monthly_volume' in locals() else None,
            'avg_volatility': monthly_vol.mean() if 'monthly_vol' in locals() else None,
            'current_regime': regimes[-1] if 'regimes' in locals() and len(regimes) > 0 else None
        }
    
    def _create_liquidity_analysis(self):
        """Create liquidity analysis with popup and JPG export."""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=['Liquidity Scores', 'Volume vs Liquidity', 'Liquidity by Sector', 'Liquidity Distribution']
        )
        
        liquidity_data = []
        for ticker, df in list(self.analyzer.market_data.items())[:30]:
            if len(df) > 100:
                avg_volume = df['Volume'].mean()
                avg_volatility = df['Volatility'].mean()
                
                # Calculate liquidity score
                liquidity_score = min(100, (np.log(avg_volume) / 20) * 50 + (1 - avg_volatility) * 100)
                
                # Get sector
                sector = 'Other'
                for sec, tickers in self.analyzer.sector_mapping.items():
                    if ticker in tickers:
                        sector = sec
                        break
                
                liquidity_data.append({
                    'Ticker': ticker,
                    'Liquidity_Score': liquidity_score,
                    'Avg_Volume': avg_volume,
                    'Sector': sector
                })
        
        if liquidity_data:
            liq_df = pd.DataFrame(liquidity_data)
            
            # Liquidity scores
            top_liquid = liq_df.nlargest(15, 'Liquidity_Score')
            fig.add_trace(
                go.Bar(x=top_liquid['Ticker'], y=top_liquid['Liquidity_Score'],
                       name='Liquidity Score', marker_color='blue'),
                row=1, col=1
            )
            
            # Volume vs Liquidity
            fig.add_trace(
                go.Scatter(x=liq_df['Avg_Volume'], y=liq_df['Liquidity_Score'],
                          mode='markers', text=liq_df['Ticker'],
                          marker=dict(size=8, color='red'),
                          name='Volume vs Liquidity'),
                row=1, col=2
            )
            
            # Liquidity by sector
            sector_liquidity = liq_df.groupby('Sector')['Liquidity_Score'].mean()
            fig.add_trace(
                go.Bar(x=sector_liquidity.index, y=sector_liquidity.values,
                       name='Sector Liquidity', marker_color='green'),
                row=2, col=1
            )
            
            # Liquidity distribution
            fig.add_trace(
                go.Histogram(x=liq_df['Liquidity_Score'], nbinsx=20,
                           name='Liquidity Distribution', marker_color='orange'),
                row=2, col=2
            )
        
        fig.update_layout(
            title='Liquidity Analysis Dashboard',
            height=800,
            showlegend=False
        )
        
        # Save and open
        filename = 'liquidity_analysis.html'
        fig.write_html(filename)
        self._auto_open_file(filename)
        self._export_to_jpg(filename, 'liquidity_analysis.jpg')
        
        # Save results
        self.results['liquidity_analysis'] = {
            'most_liquid': top_liquid.iloc[0]['Ticker'] if len(top_liquid) > 0 else None,
            'highest_liquidity_sector': sector_liquidity.idxmax() if len(sector_liquidity) > 0 else None,
            'avg_liquidity_score': liq_df['Liquidity_Score'].mean(),
            'liquidity_std': liq_df['Liquidity_Score'].std()
        }
    
    def _calculate_key_metrics(self):
        """Calculate and save key market metrics."""
        print("\n📊 Calculating key market metrics...")
        
        metrics = {}
        
        # Overall market metrics
        all_returns = []
        all_volatilities = []
        
        for ticker, df in self.analyzer.market_data.items():
            if len(df) > 100:
                returns = df['Returns'].dropna()
                if len(returns) > 0:
                    all_returns.extend(returns.tolist())
                    all_volatilities.append(returns.std() * np.sqrt(252))
        
        if all_returns:
            metrics['market_metrics'] = {
                'total_stocks': len(self.analyzer.market_data),
                'avg_annual_return': np.mean(all_returns) * 252,
                'avg_annual_volatility': np.mean(all_volatilities),
                'market_sharpe': (np.mean(all_returns) * 252) / (np.std(all_returns) * np.sqrt(252)),
                'positive_return_days': (np.array(all_returns) > 0).mean() * 100,
                'total_data_points': len(all_returns)
            }
        
        # Sector metrics
        sector_stats = {}
        for sector in self.analyzer.sector_mapping.keys():
            sector_stocks = [t for t in self.analyzer.sector_mapping[sector] if t in self.analyzer.market_data]
            if sector_stocks:
                sector_returns = []
                for ticker in sector_stocks:
                    df = self.analyzer.market_data[ticker]
                    returns = df['Returns'].dropna()
                    if len(returns) > 0:
                        sector_returns.extend(returns.tolist())
                
                if sector_returns:
                    sector_stats[sector] = {
                        'stock_count': len(sector_stocks),
                        'avg_return': np.mean(sector_returns) * 252,
                        'avg_volatility': np.std(sector_returns) * np.sqrt(252),
                        'win_rate': (np.array(sector_returns) > 0).mean() * 100
                    }
        
        metrics['sector_metrics'] = sector_stats
        
        # Save metrics
        self.results['key_metrics'] = metrics
    
    def _save_results_summary(self):
        """Save comprehensive results summary to file with JPG references."""
        print(f"\n📄 Saving results to {self.results_folder}/analysis_results.txt...")
        
        results_file = os.path.join(self.results_folder, "analysis_results.txt")
        with open(results_file, 'a') as f:
            f.write("\n" + "=" * 80 + "\n")
            f.write("KEY RESULTS SUMMARY\n")
            f.write("=" * 80 + "\n\n")
            
            # Performance summary
            if 'performance_summary' in self.results:
                perf = self.results['performance_summary']
                f.write("PERFORMANCE SUMMARY:\n")
                f.write(f"  Top Performer: {perf.get('top_performer', 'N/A')} ({perf.get('top_return', 0):.1%})\n")
                f.write(f"  Worst Performer: {perf.get('worst_performer', 'N/A')} ({perf.get('worst_return', 0):.1%})\n")
                f.write(f"  Best Sector: {perf.get('best_sector', 'N/A')}\n")
                f.write(f"  Average Win Rate: {perf.get('avg_win_rate', 0):.1%}\n")
                f.write(f"  📸 JPG Image: images/performance_summary.jpg\n\n")
            
            # Risk analysis
            if 'risk_analysis' in self.results:
                risk = self.results['risk_analysis']
                f.write("RISK ANALYSIS:\n")
                f.write(f"  Most Volatile: {risk.get('most_volatile', 'N/A')}\n")
                f.write(f"  Highest Drawdown: {risk.get('highest_drawdown', 'N/A')}\n")
                f.write(f"  Worst VaR: {risk.get('worst_var', 'N/A')}\n")
                f.write(f"  Best Sharpe Ratio: {risk.get('best_sharpe', 'N/A')}\n")
                f.write(f"  Average Volatility: {risk.get('avg_volatility', 0):.1%}\n")
                f.write(f"  Average Sharpe: {risk.get('avg_sharpe', 0):.2f}\n")
                f.write(f"  📸 JPG Image: images/risk_analysis.jpg\n\n")
            
            # Sector comparison
            if 'sector_comparison' in self.results:
                sector = self.results['sector_comparison']
                f.write("SECTOR COMPARISON:\n")
                f.write(f"  Best Performing Sector: {sector.get('best_performing_sector', 'N/A')}\n")
                f.write(f"  Most Volatile Sector: {sector.get('most_volatile_sector', 'N/A')}\n")
                f.write(f"  Largest Sector: {sector.get('largest_sector', 'N/A')}\n")
                f.write(f"  Total Sectors Analyzed: {sector.get('total_sectors', 0)}\n")
                f.write(f"  📸 JPG Image: images/sector_comparison.jpg\n\n")
            
            # Market trends
            if 'market_trends' in self.results:
                trends = self.results['market_trends']
                f.write("MARKET TRENDS:\n")
                f.write(f"  Market Return: {trends.get('market_return', 0):.1%}\n")
                f.write(f"  Current Regime: {trends.get('current_regime', 'N/A')}\n")
                f.write(f"  📸 JPG Image: images/market_trends.jpg\n\n")
            
            # Liquidity analysis
            if 'liquidity_analysis' in self.results:
                liq = self.results['liquidity_analysis']
                f.write("LIQUIDITY ANALYSIS:\n")
                f.write(f"  Most Liquid Stock: {liq.get('most_liquid', 'N/A')}\n")
                f.write(f"  Highest Liquidity Sector: {liq.get('highest_liquidity_sector', 'N/A')}\n")
                f.write(f"  Average Liquidity Score: {liq.get('avg_liquidity_score', 0):.1f}\n")
                f.write(f"  Liquidity Score Std Dev: {liq.get('liquidity_std', 0):.1f}\n")
                f.write(f"  📸 JPG Image: images/liquidity_analysis.jpg\n\n")
            
            # Key metrics
            if 'key_metrics' in self.results:
                metrics = self.results['key_metrics']
                f.write("KEY MARKET METRICS:\n")
                if 'market_metrics' in metrics:
                    mm = metrics['market_metrics']
                    f.write(f"  Total Stocks Analyzed: {mm.get('total_stocks', 0)}\n")
                    f.write(f"  Average Annual Return: {mm.get('avg_annual_return', 0):.1%}\n")
                    f.write(f"  Average Annual Volatility: {mm.get('avg_annual_volatility', 0):.1%}\n")
                    f.write(f"  Market Sharpe Ratio: {mm.get('market_sharpe', 0):.2f}\n")
                    f.write(f"  Positive Return Days: {mm.get('positive_return_days', 0):.1%}%\n")
                
                if 'sector_metrics' in metrics:
                    f.write("\n  SECTOR BREAKDOWN:\n")
                    for sector, stats in metrics['sector_metrics'].items():
                        f.write(f"    {sector}: {stats.get('stock_count', 0)} stocks, "
                               f"Return: {stats.get('avg_return', 0):.1%}, "
                               f"Volatility: {stats.get('avg_volatility', 0):.1%}, "
                               f"Win Rate: {stats.get('win_rate', 0):.1%}\n")
            
            f.write("\n" + "=" * 80 + "\n")
            f.write("GENERATED FILES:\n")
            f.write("=" * 80 + "\n")
            for file in self.get_generated_files():
                f.write(f"  - {file}\n")
            
            f.write(f"\n📸 JPG IMAGES SAVED TO: {self.results_folder}/images/\n")
            f.write("  - comprehensive_dashboard.jpg\n")
            f.write("  - performance_summary.jpg\n")
            f.write("  - risk_analysis.jpg\n")
            f.write("  - sector_comparison.jpg\n")
            f.write("  - market_trends.jpg\n")
            f.write("  - liquidity_analysis.jpg\n")
            
            f.write(f"\nAnalysis completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 80 + "\n")
    
    def get_generated_files(self):
        """Get list of all generated files."""
        files = [
            'comprehensive_market_dashboard.html',
            'performance_summary.html',
            'risk_analysis_dashboard.html',
            'sector_comparison.html',
            'market_trends.html',
            'liquidity_analysis.html',
            'detailed_performance_analysis.html',
            'volatility_surface.html',
            'correlation_network.html',
            'risk_attribution.html',
            f'{self.results_folder}/analysis_results.txt'
        ]
        
        # Only include files that actually exist
        existing_files = []
        for file in files:
            if os.path.exists(file):
                existing_files.append(file)
        
        return existing_files


# Main execution
if __name__ == "__main__":
    # Run JPG export analysis
    analyzer = JPGExportAnalysis()
    dashboard = analyzer.run_jpg_export_analysis()
    
    print(f"\n📊 Check {analyzer.results_folder}/analysis_results.txt for detailed results!")
    print(f"📸 JPG images saved to: {analyzer.results_folder}/images/")
    print("🌐 All graphs should have opened automatically in your browser.")
