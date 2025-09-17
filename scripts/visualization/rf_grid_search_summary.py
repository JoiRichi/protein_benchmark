#!/usr/bin/env python3
"""
Generate RandomForest grid search results summary across all encoding methods.
"""
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
import json
import sys
import argparse
import glob
import os


def load_grid_search_results(results_dir):
    """Load grid search results from all encoding methods."""
    results = []
    
    # Find all grid search result files
    pattern = os.path.join(results_dir, "*", "cv", "best_params.json")
    param_files = glob.glob(pattern)
    
    for param_file in param_files:
        # Extract encoding name from path
        encoding = param_file.split(os.sep)[-3]
        
        try:
            with open(param_file, 'r') as f:
                best_params = json.load(f)
            
            # Load corresponding grid report if available
            report_file = param_file.replace("best_params.json", "grid_report.csv")
            if os.path.exists(report_file):
                grid_df = pd.read_csv(report_file)
                best_score = grid_df['mean_test_score'].max()
                best_std = grid_df.loc[grid_df['mean_test_score'].idxmax(), 'std_test_score']
            else:
                best_score = None
                best_std = None
            
            # Load CV metrics if available
            cv_metrics_file = param_file.replace("best_params.json", "metrics.json")
            if os.path.exists(cv_metrics_file):
                with open(cv_metrics_file, 'r') as f:
                    cv_metrics = json.load(f)
            else:
                cv_metrics = {}
            
            result = {
                'encoding': encoding,
                'best_score': best_score,
                'best_std': best_std,
                **best_params,
                **{k.replace('test_', 'cv_'): v for k, v in cv_metrics.items() if k.startswith('test_')}
            }
            results.append(result)
            
        except Exception as e:
            print(f"Warning: Could not load results for {encoding}: {e}")
            continue
    
    return pd.DataFrame(results)


def create_parameter_heatmap(df, param_name, output_dir):
    """Create heatmap showing parameter values across encodings."""
    if param_name not in df.columns:
        return
        
    # Create a simple bar chart for categorical/discrete parameters
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=df['encoding'],
        y=df[param_name],
        text=df[param_name],
        textposition='outside',
        marker_color='lightblue',
        hovertemplate='<b>%{x}</b><br>' +
                     f'{param_name}: %{{y}}<br>' +
                     '<extra></extra>'
    ))
    
    fig.update_layout(
        title=f'Best {param_name.replace("_", " ").title()} per Encoding Method',
        xaxis_title='Encoding Method',
        yaxis_title=param_name.replace("_", " ").title(),
        height=500,
        xaxis_tickangle=-45
    )
    
    # Save files
    html_file = output_dir / f"rf_param_{param_name}.html"
    png_file = output_dir / f"rf_param_{param_name}.png"
    
    fig.write_html(html_file)
    fig.write_image(png_file, width=1000, height=500)
    
    print(f"Saved: {html_file}")
    print(f"Saved: {png_file}")


def create_cv_performance_summary(df, output_dir):
    """Create comprehensive CV performance summary."""
    # Metrics to visualize
    cv_metrics = [col for col in df.columns if col.startswith('cv_')]
    
    if not cv_metrics:
        print("No CV metrics found")
        return
    
    # Create subplots for different metrics
    n_metrics = len(cv_metrics)
    n_cols = min(3, n_metrics)
    n_rows = (n_metrics + n_cols - 1) // n_cols
    
    fig = make_subplots(
        rows=n_rows, cols=n_cols,
        subplot_titles=[metric.replace('cv_', '').replace('_', ' ').title() for metric in cv_metrics],
        vertical_spacing=0.1,
        horizontal_spacing=0.1
    )
    
    colors = px.colors.qualitative.Set3
    
    for i, metric in enumerate(cv_metrics):
        row = (i // n_cols) + 1
        col = (i % n_cols) + 1
        
        # Sort by metric value for better visualization
        sorted_df = df.sort_values(metric, ascending=False)
        
        fig.add_trace(
            go.Bar(
                x=sorted_df['encoding'],
                y=sorted_df[metric],
                name=metric.replace('cv_', '').title(),
                marker_color=colors[i % len(colors)],
                showlegend=False,
                hovertemplate='<b>%{x}</b><br>' +
                             f'{metric.replace("cv_", "").replace("_", " ").title()}: %{{y:.3f}}<br>' +
                             '<extra></extra>'
            ),
            row=row, col=col
        )
    
    fig.update_layout(
        title='Cross-Validation Performance by Encoding Method',
        height=300 * n_rows,
        width=1200
    )
    
    # Update x-axis labels
    for i in range(1, n_rows + 1):
        for j in range(1, n_cols + 1):
            fig.update_xaxes(tickangle=-45, row=i, col=j)
    
    # Save files
    html_file = output_dir / "rf_cv_performance_summary.html"
    png_file = output_dir / "rf_cv_performance_summary.png"
    
    fig.write_html(html_file)
    fig.write_image(png_file, width=1200, height=300 * n_rows)
    
    print(f"Saved: {html_file}")
    print(f"Saved: {png_file}")


def create_parameter_summary_table(df, output_dir):
    """Create a comprehensive parameter summary table."""
    # Select relevant columns
    param_cols = [col for col in df.columns if col not in ['encoding', 'best_score', 'best_std'] and not col.startswith('cv_')]
    display_cols = ['encoding'] + param_cols + ['best_score', 'best_std']
    
    # Create table
    table_df = df[display_cols].copy()
    
    # Round numeric columns
    for col in table_df.columns:
        if table_df[col].dtype in ['float64', 'float32']:
            table_df[col] = table_df[col].round(4)
    
    # Create Plotly table
    fig = go.Figure(data=[go.Table(
        header=dict(
            values=[col.replace('_', ' ').title() for col in table_df.columns],
            fill_color='lightblue',
            align='center',
            font=dict(size=12, color='black')
        ),
        cells=dict(
            values=[table_df[col] for col in table_df.columns],
            fill_color='white',
            align='center',
            font=dict(size=11)
        )
    )])
    
    fig.update_layout(
        title='RandomForest Grid Search Results Summary',
        height=max(400, len(df) * 30 + 100)
    )
    
    # Save files
    html_file = output_dir / "rf_grid_search_table.html"
    png_file = output_dir / "rf_grid_search_table.png"
    csv_file = output_dir / "rf_grid_search_summary.csv"
    
    fig.write_html(html_file)
    fig.write_image(png_file, width=1200, height=max(400, len(df) * 30 + 100))
    table_df.to_csv(csv_file, index=False)
    
    print(f"Saved: {html_file}")
    print(f"Saved: {png_file}")
    print(f"Saved: {csv_file}")


def main():
    parser = argparse.ArgumentParser(description="Generate RandomForest grid search summary")
    parser.add_argument("--results-dir", required=True, help="Results directory containing encoding subdirs")
    parser.add_argument("--output-dir", required=True, help="Output directory for visualizations")
    args = parser.parse_args()

    results_dir = args.results_dir
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading grid search results from: {results_dir}")
    df = load_grid_search_results(results_dir)
    
    if df.empty:
        print("No grid search results found!")
        return
    
    print(f"Found results for {len(df)} encoding methods: {', '.join(df['encoding'].tolist())}")
    
    # Create comprehensive summary table
    create_parameter_summary_table(df, output_dir)
    
    # Create CV performance summary
    create_cv_performance_summary(df, output_dir)
    
    # Create parameter-specific visualizations
    param_cols = [col for col in df.columns if col not in ['encoding', 'best_score', 'best_std'] and not col.startswith('cv_')]
    for param in param_cols:
        create_parameter_heatmap(df, param, output_dir)
    
    print(f"\nGrid search summary complete!")
    print(f"Generated visualizations for {len(df)} encoding methods")
    
    # Print top performers
    if 'best_score' in df.columns:
        print(f"\nTop 5 performing encodings by grid search score:")
        top_df = df.sort_values('best_score', ascending=False).head()
        for i, row in top_df.iterrows():
            print(f"{row['encoding']}: {row['best_score']:.3f} ± {row.get('best_std', 0):.3f}")


if __name__ == "__main__":
    main()