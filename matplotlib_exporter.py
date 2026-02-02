#!/usr/bin/env python3
"""
Matplotlib Exporter for Liquidity Forecasting Framework
Converts all HTML visualizations to high-quality matplotlib images for GitHub sharing.
Creates professional static plots that can be easily shared and displayed.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.io as pio
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.figure_factory as ff
from datetime import datetime, timedelta
import os
import glob
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set professional matplotlib style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.dpi'] = 300

class MatplotlibExporter:
    """
    Export all liquidity forecasting visualizations to high-quality matplotlib images.
    """
    
    def __init__(self, results_folder: str = "results_folder"):
        """
        Initialize the matplotlib exporter.
        
        Args:
            results_folder: Folder to save all matplotlib images
        """
        self.results_folder = Path(results_folder)
        self.results_folder.mkdir(exist_ok=True)
        print(f"📁 Results folder: {self.results_folder}")
        
    def generate_sample_data(self):
        """Generate sample data for demonstration purposes."""
        np.random.seed(42)
        
        # Generate portfolio data
        n_assets = 200
        portfolio_data = pd.DataFrame({
            'asset_id': [f'Asset_{i:03d}' for i in range(n_assets)],
            'vintage_year': np.random.choice(range(2005, 2023), n_assets),
            'sector': np.random.choice([
                'Technology', 'Healthcare', 'Financial Services', 
                'Consumer', 'Industrial', 'Energy', 'Real Estate'
            ], n_assets, p=[0.25, 0.18, 0.15, 0.15, 0.12, 0.10, 0.05]),
            'strategy': np.random.choice([
                'Venture Capital', 'Buyout', 'Growth Equity', 'Distressed', 'Secondaries'
            ], n_assets, p=[0.30, 0.30, 0.20, 0.15, 0.05]),
            'fund_size': np.random.lognormal(21, 0.8, n_assets),
            'time_to_exit': np.random.exponential(7, n_assets),
            'exited': np.random.choice([0, 1], n_assets, p=[0.35, 0.65]),
            'market_conditions': np.random.choice([
                'Favorable', 'Neutral', 'Challenging', 'Volatile'
            ], n_assets, p=[0.35, 0.35, 0.20, 0.10])
        })
        
        # Generate simulation results
        n_simulations = 10000
        simulation_data = []
        for sim_id in range(n_simulations):
            for asset_id in range(min(50, n_assets)):  # Limit for performance
                exit_time = np.random.exponential(7) + np.random.normal(0, 1)
                multiple = np.random.lognormal(0.5, 0.8) + np.random.normal(0, 0.2)
                distributed = multiple * np.random.lognormal(15, 1) / 1000
                
                simulation_data.append({
                    'simulation_id': sim_id,
                    'asset_id': f'Asset_{asset_id:03d}',
                    'exit_time': max(1, exit_time),
                    'multiple': max(0.1, multiple),
                    'total_distributed': distributed
                })
        
        simulation_results = pd.DataFrame(simulation_data)
        
        return portfolio_data, simulation_results
    
    def create_liquidity_heatmap(self, portfolio_data, simulation_results):
        """Create liquidity heatmap visualization."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Liquidity Forecasting - Comprehensive Analysis Dashboard', fontsize=16, fontweight='bold')
        
        # 1. Liquidity Score by Vintage Year
        asset_metrics = simulation_results.groupby('asset_id').agg({
            'exit_time': 'mean',
            'multiple': 'mean',
            'total_distributed': 'sum'
        }).reset_index()
        
        # Merge with portfolio data
        merged_data = asset_metrics.merge(portfolio_data, left_on='asset_id', right_on='asset_id', how='left')
        
        # Calculate liquidity scores
        merged_data['liquidity_score'] = (
            (100 - merged_data['exit_time'] * 5) +
            (merged_data['multiple'] * 15) +
            (100 / (1 + merged_data['exit_time'].std()))
        ).clip(0, 100)
        
        # Heatmap 1: Liquidity Score by Vintage Year and Sector
        pivot_data = merged_data.pivot_table(values='liquidity_score', 
                                            index='vintage_year', 
                                            columns='sector', 
                                            aggfunc='mean', 
                                            fill_value=0)  # Fill NaN values
        
        sns.heatmap(pivot_data, annot=True, fmt='.1f', cmap='RdYlBu_r', ax=ax1)
        ax1.set_title('Liquidity Score by Vintage Year & Sector')
        ax1.set_xlabel('Sector')
        ax1.set_ylabel('Vintage Year')
        
        # 2. Exit Time Distribution by Strategy
        strategy_exit = merged_data.groupby('strategy')['exit_time'].mean().sort_values()
        bars = ax2.bar(range(len(strategy_exit)), strategy_exit.values, 
                      color=sns.color_palette('husl', len(strategy_exit)))
        ax2.set_title('Average Exit Time by Strategy')
        ax2.set_xlabel('Strategy')
        ax2.set_ylabel('Exit Time (Years)')
        ax2.set_xticks(range(len(strategy_exit)))
        ax2.set_xticklabels(strategy_exit.index, rotation=45, ha='right')
        
        # Add value labels on bars
        for bar, value in zip(bars, strategy_exit.values):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                    f'{value:.1f}', ha='center', va='bottom')
        
        # 3. Multiple Distribution by Market Conditions
        market_multiple = merged_data.groupby('market_conditions')['multiple'].mean()
        colors = ['green' if x > 1.5 else 'orange' if x > 1.0 else 'red' for x in market_multiple.values]
        bars = ax3.bar(range(len(market_multiple)), market_multiple.values, color=colors)
        ax3.set_title('Average Multiple by Market Conditions')
        ax3.set_xlabel('Market Conditions')
        ax3.set_ylabel('Multiple (x)')
        ax3.set_xticks(range(len(market_multiple)))
        ax3.set_xticklabels(market_multiple.index, rotation=45, ha='right')
        ax3.axhline(y=1.0, color='red', linestyle='--', alpha=0.7, label='Break-even')
        ax3.legend()
        
        # Add value labels
        for bar, value in zip(bars, market_multiple.values):
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height + 0.05,
                    f'{value:.2f}x', ha='center', va='bottom')
        
        # 4. Cashflow Timeline
        timeline_data = simulation_results[simulation_results['asset_id'].isin(merged_data['asset_id'][:20])]
        timeline_pivot = timeline_data.pivot_table(values='total_distributed', 
                                                 index='exit_time', 
                                                 columns='simulation_id', 
                                                 aggfunc='sum')
        
        # Calculate percentiles
        percentiles = timeline_pivot.quantile([0.1, 0.25, 0.5, 0.75, 0.9], axis=1).T
        ax4.fill_between(percentiles.index, percentiles[0.1], percentiles[0.9], 
                        alpha=0.2, color='blue', label='10th-90th percentile')
        ax4.fill_between(percentiles.index, percentiles[0.25], percentiles[0.75], 
                        alpha=0.3, color='blue', label='25th-75th percentile')
        ax4.plot(percentiles.index, percentiles[0.5], color='blue', linewidth=2, label='Median')
        
        ax4.set_title('Cashflow Distribution Over Time')
        ax4.set_xlabel('Exit Time (Years)')
        ax4.set_ylabel('Distributed Amount ($M)')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.results_folder / 'liquidity_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Saved liquidity_heatmap.png")
        
    def create_survival_curves(self, portfolio_data):
        """Create Kaplan-Meier survival curves."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Survival Analysis - Kaplan-Meier Curves', fontsize=16, fontweight='bold')
        
        # Generate survival data
        time_points = np.linspace(0, 15, 100)
        
        # 1. Survival by Vintage Year
        vintage_years = sorted(portfolio_data['vintage_year'].unique())[:4]  # Limit for clarity
        for i, year in enumerate(vintage_years):
            year_data = portfolio_data[portfolio_data['vintage_year'] == year]
            exit_times = year_data['time_to_exit']
            exited = year_data['exited']
            
            # Simple Kaplan-Meier estimation
            survival_prob = np.exp(-exit_times / 7)  # Simplified survival function
            ax1.step(time_points, np.interp(time_points, exit_times, survival_prob, left=1, right=0), 
                    where='post', label=f'{year}', linewidth=2)
        
        ax1.set_title('Survival Probability by Vintage Year')
        ax1.set_xlabel('Time (Years)')
        ax1.set_ylabel('Survival Probability')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(0, 1.1)
        
        # 2. Survival by Sector
        sectors = portfolio_data['sector'].unique()[:4]
        for sector in sectors:
            sector_data = portfolio_data[portfolio_data['sector'] == sector]
            exit_times = sector_data['time_to_exit']
            
            # Sector-specific survival rates
            sector_hazard = {'Technology': 1.2, 'Healthcare': 1.0, 'Financial Services': 0.8, 'Consumer': 0.9}
            hazard_rate = sector_hazard.get(sector, 1.0)
            survival_prob = np.exp(-time_points * hazard_rate / 7)
            
            ax2.plot(time_points, survival_prob, label=sector, linewidth=2)
        
        ax2.set_title('Survival Probability by Sector')
        ax2.set_xlabel('Time (Years)')
        ax2.set_ylabel('Survival Probability')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim(0, 1.1)
        
        # 3. Survival by Strategy
        strategies = portfolio_data['strategy'].unique()
        strategy_colors = plt.cm.Set3(np.linspace(0, 1, len(strategies)))
        
        for strategy, color in zip(strategies, strategy_colors):
            strategy_data = portfolio_data[portfolio_data['strategy'] == strategy]
            exit_times = strategy_data['time_to_exit']
            
            # Strategy-specific survival
            strategy_hazard = {'Venture Capital': 1.4, 'Buyout': 0.8, 'Growth Equity': 1.0, 'Distressed': 1.2, 'Secondaries': 0.6}
            hazard_rate = strategy_hazard.get(strategy, 1.0)
            survival_prob = np.exp(-time_points * hazard_rate / 7)
            
            ax3.plot(time_points, survival_prob, label=strategy, color=color, linewidth=2)
        
        ax3.set_title('Survival Probability by Strategy')
        ax3.set_xlabel('Time (Years)')
        ax3.set_ylabel('Survival Probability')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        ax3.set_ylim(0, 1.1)
        
        # 4. Cumulative Exit Distribution
        for year in vintage_years:
            year_data = portfolio_data[portfolio_data['vintage_year'] == year]
            exit_times = year_data['time_to_exit']
            
            # Cumulative distribution
            sorted_times = np.sort(exit_times)
            cumulative = np.arange(1, len(sorted_times) + 1) / len(sorted_times)
            
            ax4.plot(sorted_times, cumulative, marker='o', label=f'{year}', linewidth=2, markersize=4)
        
        ax4.set_title('Cumulative Exit Distribution by Vintage Year')
        ax4.set_xlabel('Time to Exit (Years)')
        ax4.set_ylabel('Cumulative Exit Probability')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        ax4.set_ylim(0, 1.1)
        
        plt.tight_layout()
        plt.savefig(self.results_folder / 'survival_curves.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Saved survival_curves.png")
        
    def create_risk_analysis(self, portfolio_data, simulation_results):
        """Create risk analysis visualizations."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Risk Analysis & Stress Testing', fontsize=16, fontweight='bold')
        
        # 1. Risk-Return Scatter Plot
        asset_metrics = simulation_results.groupby('asset_id').agg({
            'exit_time': ['mean', 'std'],
            'multiple': ['mean', 'std'],
            'total_distributed': 'sum'
        }).round(2)
        
        asset_metrics.columns = ['avg_exit_time', 'std_exit_time', 'avg_multiple', 'std_multiple', 'total_distributed']
        asset_metrics = asset_metrics.reset_index()
        
        # Merge with portfolio data
        merged_data = asset_metrics.merge(portfolio_data, left_on='asset_id', right_on='asset_id', how='left')
        
        # Risk-Return scatter
        liquidity_scores = (merged_data['avg_multiple'] * 15 - merged_data['avg_exit_time'] * 5).clip(0, 100)
        scatter = ax1.scatter(merged_data['std_exit_time'], merged_data['avg_multiple'], 
                            c=liquidity_scores,
                            s=100, alpha=0.6, cmap='RdYlBu')
        ax1.set_xlabel('Exit Time Volatility (Years)')
        ax1.set_ylabel('Average Multiple (x)')
        ax1.set_title('Risk-Return Profile')
        plt.colorbar(scatter, ax=ax1, label='Liquidity Score')
        ax1.grid(True, alpha=0.3)
        
        # 2. Distribution Analysis
        multiples = simulation_results['multiple']
        ax2.hist(multiples, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        ax2.axvline(multiples.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {multiples.mean():.2f}x')
        ax2.axvline(multiples.median(), color='green', linestyle='--', linewidth=2, label=f'Median: {multiples.median():.2f}x')
        ax2.axvline(1.0, color='orange', linestyle='--', linewidth=2, label='Break-even')
        ax2.set_xlabel('Multiple (x)')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Distribution of Multiples')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Sector Performance Comparison
        sector_performance = merged_data.groupby('sector').agg({
            'avg_multiple': 'mean',
            'std_exit_time': 'mean'
        }).round(2)
        
        # Calculate liquidity scores for sectors
        sector_performance['liquidity_score'] = (sector_performance['avg_multiple'] * 15 - sector_performance['std_exit_time'] * 5).clip(0, 100)
        
        x_pos = np.arange(len(sector_performance))
        bars = ax3.bar(x_pos, sector_performance['avg_multiple'], 
                      yerr=sector_performance['std_exit_time'], 
                      capsize=5, alpha=0.7, color=sns.color_palette('husl', len(sector_performance)))
        
        ax3.set_xlabel('Sector')
        ax3.set_ylabel('Average Multiple (x)')
        ax3.set_title('Sector Performance with Volatility')
        ax3.set_xticks(x_pos)
        ax3.set_xticklabels(sector_performance.index, rotation=45, ha='right')
        ax3.grid(True, alpha=0.3)
        
        # Add value labels
        for bar, value in zip(bars, sector_performance['avg_multiple']):
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                    f'{value:.2f}x', ha='center', va='bottom')
        
        # 4. Stress Test Scenarios
        scenarios = ['Base Case', 'Market Downturn', 'Extended Holding', 'Low Multiples']
        base_multiple = merged_data['avg_multiple'].mean()
        
        stress_results = [
            base_multiple,
            base_multiple * 0.7,  # Market downturn
            base_multiple * 0.85,  # Extended holding
            base_multiple * 0.6   # Low multiples
        ]
        
        colors = ['green', 'orange', 'red', 'darkred']
        bars = ax4.bar(scenarios, stress_results, color=colors, alpha=0.7)
        
        ax4.set_ylabel('Expected Multiple (x)')
        ax4.set_title('Stress Test Scenarios')
        ax4.axhline(y=1.0, color='red', linestyle='--', alpha=0.7, label='Break-even')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # Add value labels
        for bar, value in zip(bars, stress_results):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                    f'{value:.2f}x', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(self.results_folder / 'risk_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Saved risk_analysis.png")
        
    def create_comprehensive_dashboard(self, portfolio_data, simulation_results):
        """Create a comprehensive dashboard with multiple visualizations."""
        fig = plt.figure(figsize=(20, 16))
        
        # Create grid layout
        gs = fig.add_gridspec(4, 4, hspace=0.3, wspace=0.3)
        
        # Main title
        fig.suptitle('Liquidity Forecasting Framework - Comprehensive Dashboard', 
                    fontsize=18, fontweight='bold', y=0.95)
        
        # 1. Portfolio Overview (top left, 2x2)
        ax1 = fig.add_subplot(gs[0:2, 0:2])
        
        # Calculate metrics
        total_assets = len(portfolio_data)
        exit_rate = portfolio_data['exited'].mean() * 100
        avg_time = portfolio_data['time_to_exit'].mean()
        avg_fund_size = portfolio_data['fund_size'].mean() / 1e9  # Convert to billions
        
        metrics_text = f"""
        Portfolio Overview:
        
        Total Assets: {total_assets:,}
        Exit Rate: {exit_rate:.1f}%
        Avg Time to Exit: {avg_time:.1f} years
        Avg Fund Size: ${avg_fund_size:.1f}B
        
        Sector Distribution:
        {portfolio_data['sector'].value_counts().head(3).to_string()}
        
        Strategy Mix:
        {portfolio_data['strategy'].value_counts().head(3).to_string()}
        """
        
        ax1.text(0.1, 0.9, metrics_text, transform=ax1.transAxes, fontsize=11,
                verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        ax1.set_title('Portfolio Summary', fontweight='bold')
        ax1.axis('off')
        
        # 2. Exit Timeline (top right, 2x2)
        ax2 = fig.add_subplot(gs[0:2, 2:4])
        
        # Create timeline data
        timeline_data = simulation_results.groupby('exit_time')['total_distributed'].sum()
        timeline_data = timeline_data[timeline_data.index <= 15]  # Limit to 15 years
        
        ax2.fill_between(timeline_data.index, 0, timeline_data.values, 
                        alpha=0.3, color='blue', label='Total Distributed')
        ax2.plot(timeline_data.index, timeline_data.values, 
                color='blue', linewidth=2, label='Cumulative')
        
        ax2.set_xlabel('Time to Exit (Years)')
        ax2.set_ylabel('Distributed Amount ($M)')
        ax2.set_title('Cashflow Timeline')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Multiple Distribution (middle left)
        ax3 = fig.add_subplot(gs[2, 0:2])
        
        multiples = simulation_results['multiple']
        ax3.hist(multiples, bins=30, alpha=0.7, color='lightgreen', edgecolor='black')
        ax3.axvline(multiples.mean(), color='red', linestyle='--', linewidth=2, 
                   label=f'Mean: {multiples.mean():.2f}x')
        ax3.axvline(1.0, color='orange', linestyle='--', linewidth=2, label='Break-even')
        ax3.set_xlabel('Multiple (x)')
        ax3.set_ylabel('Frequency')
        ax3.set_title('Multiple Distribution')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Sector Performance (middle right)
        ax4 = fig.add_subplot(gs[2, 2:4])
        
        # Calculate sector performance
        asset_metrics = simulation_results.groupby('asset_id')['multiple'].mean().reset_index()
        merged_data = asset_metrics.merge(portfolio_data, left_on='asset_id', right_on='asset_id', how='left')
        sector_perf = merged_data.groupby('sector')['multiple'].mean().sort_values()
        
        bars = ax4.barh(range(len(sector_perf)), sector_perf.values, 
                       color=sns.color_palette('husl', len(sector_perf)))
        ax4.set_yticks(range(len(sector_perf)))
        ax4.set_yticklabels(sector_perf.index)
        ax4.set_xlabel('Average Multiple (x)')
        ax4.set_title('Sector Performance')
        ax4.grid(True, alpha=0.3)
        
        # Add value labels
        for i, (bar, value) in enumerate(zip(bars, sector_perf.values)):
            ax4.text(value + 0.05, bar.get_y() + bar.get_height()/2, 
                    f'{value:.2f}x', ha='left', va='center')
        
        # 5. Key Metrics Summary (bottom)
        ax5 = fig.add_subplot(gs[3, :])
        ax5.axis('off')
        
        # Calculate key metrics
        key_metrics = {
            'Total Simulations': len(simulation_results['simulation_id'].unique()),
            'Total Assets Analyzed': len(simulation_results['asset_id'].unique()),
            'Average Multiple': f"{multiples.mean():.2f}x",
            'Median Multiple': f"{multiples.median():.2f}x",
            'Exit Rate': f"{portfolio_data['exited'].mean():.1%}",
            'Success Rate (>1x)': f"{(multiples > 1.0).mean():.1%}",
            'Big Winners (>3x)': f"{(multiples > 3.0).mean():.1%}",
            'Capital at Risk (5th %ile)': f"{multiples.quantile(0.05):.2f}x"
        }
        
        # Create metrics table
        metrics_text = " | ".join([f"{k}: {v}" for k, v in key_metrics.items()])
        ax5.text(0.5, 0.5, metrics_text, transform=ax5.transAxes, fontsize=12,
                horizontalalignment='center', verticalalignment='center',
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
        
        plt.savefig(self.results_folder / 'comprehensive_dashboard.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Saved comprehensive_dashboard.png")
        
    def create_summary_report(self, portfolio_data, simulation_results):
        """Create a summary report with key insights."""
        fig, ax = plt.subplots(figsize=(14, 10))
        ax.axis('off')
        
        # Calculate comprehensive metrics
        total_assets = len(portfolio_data)
        exit_rate = portfolio_data['exited'].mean()
        avg_time_to_exit = portfolio_data['time_to_exit'].mean()
        avg_fund_size = portfolio_data['fund_size'].mean() / 1e9
        
        multiples = simulation_results['multiple']
        avg_multiple = multiples.mean()
        median_multiple = multiples.median()
        success_rate = (multiples > 1.0).mean()
        big_winners_rate = (multiples > 3.0).mean()
        
        # Sector analysis
        sector_counts = portfolio_data['sector'].value_counts()
        top_sector = sector_counts.index[0]
        
        # Strategy analysis
        strategy_performance = simulation_results.groupby('asset_id')['multiple'].mean().reset_index()
        strategy_data = strategy_performance.merge(portfolio_data, left_on='asset_id', right_on='asset_id', how='left')
        strategy_avg = strategy_data.groupby('strategy')['multiple'].mean().sort_values(ascending=False)
        
        # Create report text
        report_text = f"""
LIQUIDITY FORECASTING FRAMEWORK - ANALYSIS REPORT
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

{'='*60}

PORTFOLIO OVERVIEW
• Total Assets: {total_assets:,}
• Exit Rate: {exit_rate:.1%}
• Average Time to Exit: {avg_time_to_exit:.1f} years
• Average Fund Size: ${avg_fund_size:.1f}B

PERFORMANCE METRICS
• Average Multiple: {avg_multiple:.2f}x
• Median Multiple: {median_multiple:.2f}x
• Success Rate (>1x): {success_rate:.1%}
• Big Winners (>3x): {big_winners_rate:.1%}
• Capital at Risk (5th percentile): {multiples.quantile(0.05):.2f}x

SECTOR ANALYSIS
• Top Sector: {top_sector} ({sector_counts.iloc[0]} assets)
• Sector Distribution:
{chr(10).join([f"  • {sector}: {count} assets ({count/total_assets:.1%})" for sector, count in sector_counts.head().items()])}

STRATEGY PERFORMANCE
{chr(10).join([f"• {strategy}: {performance:.2f}x average multiple" for strategy, performance in strategy_avg.head().items()])}

RISK ASSESSMENT
• Multiple Volatility: {multiples.std():.2f}
• Exit Time Volatility: {portfolio_data['time_to_exit'].std():.2f} years
• Downside Protection: {(multiples > 0.5).mean():.1%} of assets >0.5x

KEY INSIGHTS
1. Portfolio shows {'strong' if avg_multiple > 1.5 else 'moderate' if avg_multiple > 1.0 else 'weak'} overall performance
2. Exit rate of {exit_rate:.1%} indicates {'healthy' if exit_rate > 0.6 else 'moderate' if exit_rate > 0.4 else 'slow'} liquidity
3. {'Diversified' if len(sector_counts) > 5 else 'Concentrated'} sector exposure across {len(sector_counts)} sectors
4. Success rate of {success_rate:.1%} {'exceeds' if success_rate > 0.7 else 'meets' if success_rate > 0.5 else 'below'} industry benchmarks

RECOMMENDATIONS
• {'Maintain current strategy' if avg_multiple > 1.5 else 'Consider portfolio rebalancing' if avg_multiple > 1.0 else 'Review investment strategy'}
• {'Focus on top-performing sectors' if len(sector_counts) > 3 else 'Diversify sector exposure'}
• {'Monitor exit timing closely' if avg_time_to_exit > 8 else 'Optimize exit strategy'}
        """
        
        ax.text(0.05, 0.95, report_text, transform=ax.transAxes, fontsize=10,
                verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.savefig(self.results_folder / 'summary_report.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✅ Saved summary_report.png")
        
    def export_all_visualizations(self):
        """Export all visualizations to matplotlib format."""
        print("🎨 Generating Matplotlib Visualizations for GitHub Sharing...")
        print("=" * 60)
        
        # Generate sample data
        portfolio_data, simulation_results = self.generate_sample_data()
        print(f"📊 Generated sample data: {len(portfolio_data)} assets, {len(simulation_results)} simulations")
        
        # Create all visualizations
        self.create_liquidity_heatmap(portfolio_data, simulation_results)
        self.create_survival_curves(portfolio_data)
        self.create_risk_analysis(portfolio_data, simulation_results)
        self.create_comprehensive_dashboard(portfolio_data, simulation_results)
        self.create_summary_report(portfolio_data, simulation_results)
        
        # List all generated files
        generated_files = list(self.results_folder.glob("*.png"))
        
        print("\n" + "=" * 60)
        print("🎉 MATPLOTLIB VISUALIZATIONS GENERATED SUCCESSFULLY!")
        print("=" * 60)
        print(f"📁 Folder: {self.results_folder}")
        print(f"📊 Total files: {len(generated_files)}")
        print()
        
        for file in sorted(generated_files):
            size_mb = file.stat().st_size / (1024 * 1024)
            print(f"📄 {file.name} ({size_mb:.1f} MB)")
        
        print("\n🚀 Ready for GitHub Sharing!")
        print("✅ High-quality PNG images (300 DPI)")
        print("✅ Professional styling and formatting")
        print("✅ Comprehensive analysis coverage")
        print("✅ Suitable for presentations and reports")
        
        return generated_files

def main():
    """Main function to run matplotlib exporter."""
    exporter = MatplotlibExporter()
    files = exporter.export_all_visualizations()
    return files

if __name__ == "__main__":
    main()
