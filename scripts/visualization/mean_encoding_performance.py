#!/usr/bin/env python3
"""
Generate mean encoding performance visualization and ranking using Plotly.
"""
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
import sys
import argparse


def main():
    parser = argparse.ArgumentParser(description="Generate mean encoding performance visualization")
    parser.add_argument("--input", required=True, help="Input CSV file")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument("--acc-col", default="accuracy", help="Accuracy column name")
    parser.add_argument("--f1-col", default="f1_macro", help="F1 column name")
    parser.add_argument("--precision-col", default="precision_macro", help="Precision column name")
    parser.add_argument("--recall-col", default="recall_macro", help="Recall column name")
    parser.add_argument("--balanced-acc-col", default="balanced_accuracy", help="Balanced accuracy column name")
    parser.add_argument("--mcc-col", default="mcc", help="Matthews correlation coefficient column name")
    args = parser.parse_args()

    csv_path = args.input
    out_dir = Path(args.output_dir)
    acc_col = args.acc_col
    f1_col = args.f1_col
    precision_col = args.precision_col
    recall_col = args.recall_col
    balanced_acc_col = args.balanced_acc_col
    mcc_col = args.mcc_col
    
    out_dir.mkdir(parents=True, exist_ok=True)
    out_html = out_dir / "encoding_mean_performance_heatmap.html"
    out_png = out_dir / "encoding_mean_performance_heatmap.png"
    out_csv = out_dir / "encoding_rank_mean_performance.csv"

    df = pd.read_csv(csv_path)

    # Find encoding column
    enc_col = None
    for c in df.columns:
        if c.lower() == "encoding" or "encod" in c.lower():
            enc_col = c
            break
    if enc_col is None:
        raise ValueError("Couldn't find an encoding column (looked for 'encoding' or '*encod*').")

    # Coerce numerics
    metric_cols = [acc_col, f1_col, precision_col, recall_col, balanced_acc_col, mcc_col]
    for col in metric_cols:
        if col and col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Aggregate means per encoding
    agg_dict = {}
    for col in metric_cols:
        if col and col in df.columns:
            agg_dict[col] = "mean"
    
    agg = df.groupby(enc_col, dropna=True).agg(agg_dict).reset_index()
    agg = agg.rename(columns={enc_col: "encoding"})
    
    # Rename columns to have mean_ prefix
    for col in agg.columns:
        if col != "encoding":
            agg = agg.rename(columns={col: f"mean_{col}"})

    # Rank by mean accuracy desc, then other metrics
    sort_cols = []
    for col in [acc_col, balanced_acc_col, f1_col, mcc_col, precision_col, recall_col]:
        mean_col = f"mean_{col}"
        if mean_col in agg.columns:
            sort_cols.append(mean_col)
    
    agg_sorted = agg.sort_values(by=sort_cols, ascending=False).reset_index(drop=True)

    # Save ranking
    agg_sorted.to_csv(out_csv, index=False)

    # Prepare data for heatmap
    plot_cols = [col for col in agg_sorted.columns if col.startswith("mean_")]
    if not plot_cols:
        print("No mean columns found for plotting")
        return
        
    # Create heatmap data
    z_data = agg_sorted.set_index("encoding")[plot_cols].values
    y_labels = agg_sorted["encoding"].tolist()
    x_labels = [col.replace("mean_", "").replace("test_", "").title() for col in plot_cols]
    
    # Create interactive heatmap
    fig = go.Figure(data=go.Heatmap(
        z=z_data,
        x=x_labels,
        y=y_labels,
        colorscale='Viridis',
        colorbar=dict(title="Performance Score"),
        hoverongaps=False,
        hovertemplate='<b>%{y}</b><br>' +
                     '%{x}: %{z:.3f}<br>' +
                     '<extra></extra>'
    ))
    
    fig.update_layout(
        title={
            'text': "Mean Performance by Encoding Method<br><sub>Ranked from best to worst performance</sub>",
            'x': 0.5,
            'xanchor': 'center'
        },
        xaxis_title="Metric",
        yaxis_title="Encoding Method",
        height=max(400, len(y_labels) * 30 + 200),
        width=max(600, len(x_labels) * 150 + 200),
        font=dict(size=12)
    )
    
    # Reverse y-axis to show best performers at top
    fig.update_yaxes(autorange="reversed")
    
    # Save interactive HTML
    fig.write_html(out_html)
    
    # Save static PNG
    fig.write_image(out_png, width=800, height=max(400, len(y_labels) * 30 + 200))

    print(f"Saved: {out_html}")
    print(f"Saved: {out_png}")
    print(f"Saved: {out_csv}")
    
    # Print top 5 encodings
    print("\nTop 5 Encoding Methods:")
    for i, row in agg_sorted.head().iterrows():
        metrics_str = []
        for col in [acc_col, f1_col, precision_col, recall_col, balanced_acc_col, mcc_col]:
            mean_col = f"mean_{col}"
            if mean_col in row:
                metric_name = col.replace("_macro", "").replace("_", " ").title()
                metrics_str.append(f"{row[mean_col]:.3f} {metric_name}")
        
        print(f"{i+1}. {row['encoding']}: {', '.join(metrics_str)}")
    
    # Create bar chart for better comparison
    fig_bar = go.Figure()
    
    # Color palette for different metrics
    colors = ['lightblue', 'lightcoral', 'lightgreen', 'lightyellow', 'lightpink', 'lightgray']
    
    # Add bars for each available metric
    for i, (col_name, display_name) in enumerate(zip(plot_cols, x_labels)):
        if col_name in agg_sorted.columns:
            fig_bar.add_trace(go.Bar(
                name=display_name,
                x=y_labels,
                y=agg_sorted[col_name],
                marker_color=colors[i % len(colors)],
                hovertemplate='<b>%{x}</b><br>' +
                             f'{display_name}: %{{y:.3f}}<br>' +
                             '<extra></extra>'
            ))
    
    fig_bar.update_layout(
        title={
            'text': "Mean Performance by Encoding Method (Bar Chart)",
            'x': 0.5,
            'xanchor': 'center'
        },
        xaxis_title="Encoding Method",
        yaxis_title="Performance Score",
        barmode='group',
        height=500,
        xaxis_tickangle=-45,
        font=dict(size=10)
    )
    
    # Save bar chart
    out_bar_html = out_dir / "encoding_mean_performance_bars.html"
    out_bar_png = out_dir / "encoding_mean_performance_bars.png"
    fig_bar.write_html(out_bar_html)
    fig_bar.write_image(out_bar_png, width=1000, height=500)
    
    print(f"Saved: {out_bar_html}")
    print(f"Saved: {out_bar_png}")


if __name__ == "__main__":
    main()