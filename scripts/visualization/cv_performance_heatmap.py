#!/usr/bin/env python3
"""
Generate cross-validation performance heatmap ranked by mean performance.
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


def load_cv_results(results_dir):
    """Load cross-validation results from all encoding methods."""
    results = []
    
    # Find all CV metrics files
    pattern = os.path.join(results_dir, "*", "cv", "metrics.json")
    cv_files = glob.glob(pattern)
    
    for cv_file in cv_files:
        # Extract encoding name from path
        encoding = cv_file.split(os.sep)[-3]
        
        try:
            with open(cv_file, 'r') as f:
                cv_metrics = json.load(f)
            
            result = {
                'encoding': encoding,
                **{k.replace('test_', 'cv_'): v for k, v in cv_metrics.items() if k.startswith('test_')}
            }
            results.append(result)
            
        except Exception as e:
            print(f"Warning: Could not load CV results for {encoding}: {e}")
            continue
    
    return pd.DataFrame(results)


def create_cv_performance_heatmap(df, output_dir):
    """Create CV performance heatmap ranked by mean performance."""
    # Metrics to visualize (excluding any non-numeric columns)
    cv_metrics = [col for col in df.columns if col.startswith('cv_') and col != 'encoding']
    
    if not cv_metrics:
        print("No CV metrics found")
        return
    
    # Calculate mean performance across all metrics for ranking
    df['mean_performance'] = df[cv_metrics].mean(axis=1)
    df_sorted = df.sort_values('mean_performance', ascending=False).reset_index(drop=True)
    
    # Prepare data for heatmap
    plot_cols = cv_metrics
    z_data = df_sorted[plot_cols].values
    y_labels = df_sorted['encoding'].tolist()
    x_labels = [col.replace('cv_', '').replace('_', ' ').title() for col in plot_cols]
    
    # Create interactive heatmap
    fig = go.Figure(data=go.Heatmap(
        z=z_data,
        x=x_labels,
        y=y_labels,
        colorscale='Viridis',
        colorbar=dict(title="CV Performance Score"),
        hoverongaps=False,
        hovertemplate='<b>%{y}</b><br>' +
                     '%{x}: %{z:.3f}<br>' +
                     '<extra></extra>'
    ))
    
    fig.update_layout(
        title={
            'text': "Cross-Validation Performance by Encoding Method<br><sub>Ranked from best to worst mean CV performance</sub>",
            'x': 0.5,
            'xanchor': 'center'
        },
        xaxis_title="CV Metric",
        yaxis_title="Encoding Method",
        height=max(400, len(y_labels) * 35 + 200),
        width=max(800, len(x_labels) * 120 + 200),
        font=dict(size=12)
    )
    
    # Reverse y-axis to show best performers at top
    fig.update_yaxes(autorange="reversed")
    
    # Save files
    html_file = output_dir / "cv_performance_heatmap.html"
    png_file = output_dir / "cv_performance_heatmap.png"
    csv_file = output_dir / "cv_performance_ranking.csv"
    
    fig.write_html(html_file)
    fig.write_image(png_file, width=max(800, len(x_labels) * 120 + 200), 
                   height=max(400, len(y_labels) * 35 + 200))
    
    # Save ranking CSV
    ranking_df = df_sorted[['encoding'] + cv_metrics + ['mean_performance']].copy()
    for col in cv_metrics + ['mean_performance']:
        ranking_df[col] = ranking_df[col].round(4)
    ranking_df.to_csv(csv_file, index=False)
    
    print(f"Saved: {html_file}")
    print(f"Saved: {png_file}")
    print(f"Saved: {csv_file}")
    
    # Create bar chart for better comparison
    fig_bar = go.Figure()
    
    # Color palette for different metrics
    colors = px.colors.qualitative.Set3
    
    # Add bars for each metric
    for i, (col_name, display_name) in enumerate(zip(cv_metrics, x_labels)):
        fig_bar.add_trace(go.Bar(
            name=display_name,
            x=y_labels,
            y=df_sorted[col_name],
            marker_color=colors[i % len(colors)],
            hovertemplate='<b>%{x}</b><br>' +
                         f'{display_name}: %{{y:.3f}}<br>' +
                         '<extra></extra>'
        ))
    
    fig_bar.update_layout(
        title={
            'text': "Cross-Validation Performance Comparison (Bar Chart)",
            'x': 0.5,
            'xanchor': 'center'
        },
        xaxis_title="Encoding Method",
        yaxis_title="CV Performance Score",
        barmode='group',
        height=600,
        width=1200,
        xaxis_tickangle=-45,
        font=dict(size=10),
        legend=dict(
            orientation="v",
            yanchor="top",
            y=1,
            xanchor="left",
            x=1.02
        )
    )
    
    # Save bar chart
    bar_html_file = output_dir / "cv_performance_bars.html"
    bar_png_file = output_dir / "cv_performance_bars.png"
    
    fig_bar.write_html(bar_html_file)
    fig_bar.write_image(bar_png_file, width=1200, height=600)
    
    print(f"Saved: {bar_html_file}")
    print(f"Saved: {bar_png_file}")
    
    # Print top 5 performers
    print(f"\nTop 5 Cross-Validation Performers:")
    for i, row in df_sorted.head().iterrows():
        metrics_str = []
        for col in cv_metrics:
            metric_name = col.replace('cv_', '').replace('_', ' ').title()
            metrics_str.append(f"{row[col]:.3f} {metric_name}")
        
        print(f"{i+1}. {row['encoding']}: {', '.join(metrics_str)} (Mean: {row['mean_performance']:.3f})")


def main():
    parser = argparse.ArgumentParser(description="Generate CV performance heatmap")
    parser.add_argument("--results-dir", required=True, help="Results directory containing encoding subdirs")
    parser.add_argument("--output-dir", required=True, help="Output directory for visualizations")
    args = parser.parse_args()

    results_dir = args.results_dir
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading CV results from: {results_dir}")
    df = load_cv_results(results_dir)
    
    if df.empty:
        print("No CV results found!")
        return
    
    print(f"Found CV results for {len(df)} encoding methods: {', '.join(df['encoding'].tolist())}")
    
    # Create CV performance heatmap
    create_cv_performance_heatmap(df, output_dir)
    
    print(f"\nCV performance heatmap complete!")


if __name__ == "__main__":
    main()