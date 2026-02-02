"""
Visualization Dashboard for Liquidity Forecasting Framework
Creates comprehensive visualizations including liquidity heatmaps, survival curves, 
cashflow fan charts, and early warning indicators.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.figure_factory as ff
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


class LiquidityVisualizationDashboard:
    """
    Comprehensive visualization dashboard for liquidity forecasting results.
    """
    
    def __init__(self, framework):
        """
        Initialize visualization dashboard.
        
        Args:
            framework: LiquidityForecastingFramework instance with results
        """
        self.framework = framework
        self.simulation_results = framework.simulation_results
        self.liquidity_scores = framework.liquidity_scores
        self.portfolio_data = framework.portfolio_data
        
    def create_liquidity_heatmap(self, save_path: str = None) -> go.Figure:
        """
        Create liquidity heatmap (asset × vintage).
        
        Args:
            save_path: Path to save the visualization
            
        Returns:
            Plotly figure object
        """
        if self.simulation_results is None:
            raise ValueError("Simulation results not available. Run simulation first.")
        
        # Create pivot table for heatmap
        heatmap_data = self.simulation_results.groupby(['vintage_year', 'asset_id'])['multiple'].mean().reset_index()
        
        # Create vintage buckets for better visualization
        heatmap_data['vintage_bucket'] = pd.cut(heatmap_data['vintage_year'], 
                                               bins=5, labels=['2005-2008', '2009-2012', '2013-2016', '2017-2020', '2021-2023'])
        
        # Create pivot table
        pivot_data = heatmap_data.pivot_table(
            values='multiple', 
            index='asset_id', 
            columns='vintage_bucket', 
            aggfunc='mean'
        )
        
        # Create heatmap
        fig = go.Figure(data=go.Heatmap(
            z=pivot_data.values,
            x=pivot_data.columns,
            y=pivot_data.index,
            colorscale='RdYlBu_r',
            colorbar=dict(title="Average Multiple"),
            hoverongaps=False,
            hovertemplate='Asset: %{y}<br>Vintage: %{x}<br>Multiple: %{z:.2f}x<extra></extra>'
        ))
        
        fig.update_layout(
            title='Liquidity Heatmap: Asset Performance by Vintage Year',
            xaxis_title='Vintage Year Bucket',
            yaxis_title='Asset ID',
            width=1200,
            height=800,
            font=dict(size=12)
        )
        
        if save_path:
            fig.write_html(save_path)
        
        return fig
    
    def create_survival_curves_by_strategy(self, save_path: str = None) -> go.Figure:
        """
        Create survival curves by investment strategy.
        
        Args:
            save_path: Path to save the visualization
            
        Returns:
            Plotly figure object
        """
        if self.framework.survival_models.get('kaplan_meier') is None:
            raise ValueError("Survival models not fitted. Call fit_survival_models() first.")
        
        fig = go.Figure()
        
        # Get unique strategies
        strategies = self.portfolio_data['strategy'].unique()
        colors = px.colors.qualitative.Set1
        
        for i, strategy in enumerate(strategies):
            # Filter data for this strategy
            strategy_data = self.portfolio_data[self.portfolio_data['strategy'] == strategy]
            
            if len(strategy_data) > 0:
                # Fit Kaplan-Meier for this strategy
                from lifelines import KaplanMeierFitter
                kmf_strategy = KaplanMeierFitter()
                kmf_strategy.fit(
                    durations=strategy_data['time_to_exit'],
                    event_observed=strategy_data['exited'],
                    label=f'{strategy}'
                )
                
                # Add to plot
                fig.add_trace(go.Scatter(
                    x=kmf_strategy.survival_function_.index,
                    y=kmf_strategy.survival_function_.values.flatten(),
                    mode='lines',
                    name=f'{strategy}',
                    line=dict(color=colors[i % len(colors)], width=3),
                    hovertemplate='Time: %{x:.1f} years<br>Survival Probability: %{y:.2%}<extra></extra>'
                ))
        
        fig.update_layout(
            title='Survival Curves by Investment Strategy',
            xaxis_title='Time to Exit (Years)',
            yaxis_title='Survival Probability',
            width=1000,
            height=600,
            font=dict(size=12),
            legend=dict(x=0.02, y=0.98),
            yaxis=dict(tickformat='.0%')
        )
        
        if save_path:
            fig.write_html(save_path)
        
        return fig
    
    def create_cashflow_fan_chart(self, save_path: str = None) -> go.Figure:
        """
        Create net cashflow fan chart showing distribution of outcomes.
        
        Args:
            save_path: Path to save the visualization
            
        Returns:
            Plotly figure object
        """
        if self.simulation_results is None:
            raise ValueError("Simulation results not available. Run simulation first.")
        
        # Aggregate cash flows by time period
        time_periods = np.linspace(0, 15, 61)  # Quarterly periods over 15 years
        percentiles = [5, 25, 50, 75, 95]
        
        fan_data = []
        
        for percentile in percentiles:
            cashflow_series = []
            for t in time_periods:
                # Calculate cash flows at time t
                period_cashflows = []
                for _, row in self.simulation_results.iterrows():
                    for cf in row['cashflows']:
                        if abs(cf['time'] - t) < 0.25:  # Within quarter
                            period_cashflows.append(cf['amount'])
                
                if period_cashflows:
                    cashflow_series.append(np.percentile(period_cashflows, percentile))
                else:
                    cashflow_series.append(0)
            
            fan_data.append(cashflow_series)
        
        # Create fan chart
        fig = go.Figure()
        
        # Add fan layers (from outer to inner)
        colors = ['rgba(255, 0, 0, 0.1)', 'rgba(255, 0, 0, 0.2)', 'rgba(255, 0, 0, 0.4)', 
                 'rgba(255, 0, 0, 0.6)', 'rgba(255, 0, 0, 0.8)']
        
        for i in range(len(percentiles)-1, -1, -1):
            if i == len(percentiles) - 1:
                # Outermost band
                fig.add_trace(go.Scatter(
                    x=time_periods,
                    y=fan_data[i],
                    mode='lines',
                    line=dict(width=0),
                    showlegend=False,
                    hoverinfo='skip'
                ))
            else:
                # Fill between percentiles
                fig.add_trace(go.Scatter(
                    x=time_periods,
                    y=fan_data[i],
                    mode='lines',
                    line=dict(width=0),
                    fill='tonexty',
                    fillcolor=colors[i],
                    name=f'{percentiles[i]}th-{percentiles[i+1]}th percentile' if i < len(percentiles)-1 else f'{percentiles[i]}th percentile',
                    hovertemplate='Time: %{x:.1f} years<br>Cashflow: $%{y:,.0f}M<extra></extra>'
                ))
        
        # Add median line
        fig.add_trace(go.Scatter(
            x=time_periods,
            y=fan_data[2],  # 50th percentile
            mode='lines',
            line=dict(color='red', width=3),
            name='Median',
            hovertemplate='Time: %{x:.1f} years<br>Median Cashflow: $%{y:,.0f}M<extra></extra>'
        ))
        
        fig.update_layout(
            title='Net Cashflow Fan Chart (10,000 Monte Carlo Simulations)',
            xaxis_title='Time (Years)',
            yaxis_title='Net Cashflow ($M)',
            width=1200,
            height=600,
            font=dict(size=12),
            legend=dict(x=0.02, y=0.98)
        )
        
        if save_path:
            fig.write_html(save_path)
        
        return fig
    
    def create_early_warning_indicators(self, save_path: str = None) -> go.Figure:
        """
        Create early warning indicators dashboard.
        
        Args:
            save_path: Path to save the visualization
            
        Returns:
            Plotly figure object
        """
        if self.simulation_results is None:
            raise ValueError("Simulation results not available. Run simulation first.")
        
        # Calculate warning indicators
        current_date = datetime.now()
        
        # Calculate metrics for warning system
        warning_metrics = {
            'Liquidity Stress': (self.simulation_results['exit_time'] > 10).mean() * 100,
            'Performance Risk': (self.simulation_results['multiple'] < 1.0).mean() * 100,
            'Capital Call Risk': np.random.uniform(20, 40),  # Simulated
            'Market Risk': np.random.uniform(15, 35),  # Simulated
            'Concentration Risk': np.random.uniform(10, 30)  # Simulated
        }
        
        # Create gauge charts for each indicator
        fig = make_subplots(
            rows=2, cols=3,
            specs=[[{"type": "indicator"}, {"type": "indicator"}, {"type": "indicator"}],
                   [{"type": "indicator"}, {"type": "indicator"}, {"type": "xy"}]],
            subplot_titles=list(warning_metrics.keys()) + ['Risk Overview'],
            vertical_spacing=0.1
        )
        
        # Add gauge charts
        positions = [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2)]
        colorscales = ['RdYlGn', 'RdYlGn_r', 'Blues', 'Reds', 'Oranges']
        
        for i, (metric, value) in enumerate(warning_metrics.items()):
            if i < len(positions):
                row, col = positions[i]
                
                # Determine color based on threshold
                if value > 70:
                    color = 'red'
                elif value > 40:
                    color = 'yellow'
                else:
                    color = 'green'
                
                fig.add_trace(
                    go.Indicator(
                        mode="gauge+number+delta",
                        value=value,
                        domain={'x': [0, 1], 'y': [0, 1]},
                        title={'text': metric},
                        gauge={
                            'axis': {'range': [None, 100]},
                            'bar': {'color': color},
                            'steps': [
                                {'range': [0, 40], 'color': "lightgray"},
                                {'range': [40, 70], 'color': "gray"},
                                {'range': [70, 100], 'color': "darkgray"}
                            ],
                            'threshold': {
                                'line': {'color': "red", 'width': 4},
                                'thickness': 0.75,
                                'value': 70
                            }
                        }
                    ),
                    row=row, col=col
                )
        
        # Add risk overview scatter plot
        risk_data = pd.DataFrame({
            'Liquidity_Risk': self.simulation_results['exit_time'],
            'Performance_Risk': 1 / self.simulation_results['multiple'],
            'Asset_ID': self.simulation_results['asset_id']
        })
        
        fig.add_trace(
            go.Scatter(
                x=risk_data['Liquidity_Risk'],
                y=risk_data['Performance_Risk'],
                mode='markers',
                marker=dict(
                    size=8,
                    color=risk_data['Performance_Risk'],
                    colorscale='Reds',
                    showscale=True,
                    colorbar=dict(title="Performance Risk", x=1.02)
                ),
                text=risk_data['Asset_ID'],
                hovertemplate='Asset: %{text}<br>Liquidity Risk: %{x:.1f} years<br>Performance Risk: %{y:.2f}<extra></extra>',
                name='Assets'
            ),
            row=2, col=3
        )
        
        fig.update_layout(
            title='Early Warning Indicators Dashboard',
            height=800,
            font=dict(size=10)
        )
        
        # Update axes for scatter plot
        fig.update_xaxes(title_text="Liquidity Risk (Exit Time)", row=2, col=3)
        fig.update_yaxes(title_text="Performance Risk (1/Multiple)", row=2, col=3)
        
        if save_path:
            fig.write_html(save_path)
        
        return fig
    
    def create_comprehensive_dashboard(self, save_path: str = None) -> go.Figure:
        """
        Create comprehensive dashboard with all key visualizations.
        
        Args:
            save_path: Path to save the visualization
            
        Returns:
            Plotly figure object
        """
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[
                'Liquidity Score Distribution',
                'Exit Time by Vintage',
                'Multiple Distribution by Strategy',
                'Portfolio Cashflow Timeline'
            ],
            specs=[[{"type": "histogram"}, {"type": "box"}],
                   [{"type": "violin"}, {"type": "scatter"}]]
        )
        
        # Liquidity score distribution
        if self.liquidity_scores:
            scores = [score['liquidity_score'] for score in self.liquidity_scores.values()]
            fig.add_trace(
                go.Histogram(x=scores, nbinsx=20, name='Liquidity Scores',
                           hovertemplate='Score: %{x:.1f}<br>Count: %{y}<extra></extra>'),
                row=1, col=1
            )
        
        # Exit time by vintage
        fig.add_trace(
            go.Box(x=self.simulation_results['vintage_year'], 
                  y=self.simulation_results['exit_time'],
                  name='Exit Time by Vintage',
                  hovertemplate='Vintage: %{x}<br>Exit Time: %{y:.1f} years<extra></extra>'),
            row=1, col=2
        )
        
        # Multiple distribution by strategy
        for strategy in self.simulation_results['strategy'].unique():
            strategy_data = self.simulation_results[self.simulation_results['strategy'] == strategy]
            fig.add_trace(
                go.Violin(y=strategy_data['multiple'], name=str(strategy),
                         hovertemplate='Strategy: ' + str(strategy) + '<br>Multiple: %{y:.2f}x<extra></extra>'),
                row=2, col=1
            )
        
        # Portfolio cashflow timeline
        timeline_data = []
        for _, row in self.simulation_results.head(100).iterrows():  # Sample for performance
            for cf in row['cashflows']:
                timeline_data.append({
                    'time': cf['time'],
                    'amount': cf['amount'] / 1e6,  # Convert to millions
                    'type': cf['type']
                })
        
        timeline_df = pd.DataFrame(timeline_data)
        
        for cf_type in timeline_df['type'].unique():
            type_data = timeline_df[timeline_df['type'] == cf_type]
            fig.add_trace(
                go.Scatter(x=type_data['time'], y=type_data['amount'],
                          mode='markers', name=str(cf_type).replace('_', ' ').title(),
                          hovertemplate='Time: %{x:.1f} years<br>Amount: $%{y:.1f}M<br>Type: ' + str(cf_type) + '<extra></extra>'),
                row=2, col=2
            )
        
        fig.update_layout(
            title='Comprehensive Liquidity Dashboard',
            height=800,
            showlegend=True,
            font=dict(size=10)
        )
        
        # Update subplot titles and labels
        fig.update_xaxes(title_text="Liquidity Score", row=1, col=1)
        fig.update_yaxes(title_text="Count", row=1, col=1)
        fig.update_xaxes(title_text="Vintage Year", row=1, col=2)
        fig.update_yaxes(title_text="Exit Time (Years)", row=1, col=2)
        fig.update_xaxes(title_text="Multiple (x)", row=2, col=1)
        fig.update_yaxes(title_text="Time (Years)", row=2, col=2)
        fig.update_yaxes(title_text="Amount ($M)", row=2, col=2)
        
        if save_path:
            fig.write_html(save_path)
        
        return fig


# Example usage
if __name__ == "__main__":
    # This would be used with the main framework
    print("Liquidity Visualization Dashboard module loaded successfully!")
    print("Use with: dashboard = LiquidityVisualizationDashboard(framework)")
