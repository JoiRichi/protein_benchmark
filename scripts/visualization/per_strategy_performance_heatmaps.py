#!/usr/bin/env python3
"""
Generate per-strategy performance heatmaps showing robustness to missing data using Plotly.
"""
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
import sys
import argparse


def make_heatmap_for_metric(sub: pd.DataFrame, enc_col: str, percent_col: str, 
                           value_col: str, tag: str, out_dir: Path, 
                           rank_exclude_baseline: bool = True):
    """Create interactive heatmap for a specific metric and strategy."""
    # Pivot encodings x percent with mean value
    piv = pd.pivot_table(sub, index=enc_col, columns=percent_col, values=value_col, aggfunc="mean")
    if piv.empty:
        return
    piv = piv.reindex(sorted(piv.columns), axis=1)

    # Rank encodings by mean performance (optionally excluding baseline column)
    base_col = None
    if 0.0 in piv.columns:
        base_col = 0.0
    elif len(piv.columns) > 0:
        base_col = min(piv.columns)

    if rank_exclude_baseline and base_col in piv.columns and len(piv.columns) > 1:
        rank_cols = [c for c in piv.columns if c != base_col]
    else:
        rank_cols = list(piv.columns)

    rank_scores = piv[rank_cols].mean(axis=1)
    piv_ranked = piv.loc[rank_scores.sort_values(ascending=False).index]

    # Save CSV
    csv_path = out_dir / f"performance_heatmap_{tag}.csv"
    piv_ranked.to_csv(csv_path)

    # Prepare data for heatmap
    z_data = piv_ranked.values
    y_labels = piv_ranked.index.tolist()
    x_labels = [f"{int(c)}%" if float(c).is_integer() else f"{c}%" for c in piv_ranked.columns]
    
    # Create interactive heatmap
    fig = go.Figure(data=go.Heatmap(
        z=z_data,
        x=x_labels,
        y=y_labels,
        colorscale='Viridis',
        colorbar=dict(title=value_col.replace("test_", "").replace("_", " ").title()),
        hoverongaps=False,
        hovertemplate='<b>%{y}</b><br>' +
                     'Missing Data: %{x}<br>' +
                     f'{value_col.replace("test_", "").replace("_", " ").title()}: %{{z:.3f}}<br>' +
                     '<extra></extra>'
    ))
    
    strategy_name = tag.split('_', 1)[1] if '_' in tag else tag
    metric_name = value_col.replace("test_", "").replace("_", " ").title()
    
    fig.update_layout(
        title={
            'text': f"{metric_name} - {strategy_name.title()} Missing Data Strategy<br>" +
                   f"<sub>Rows ranked by mean performance (excluding baseline)</sub>",
            'x': 0.5,
            'xanchor': 'center'
        },
        xaxis_title="Missing Data Percentage",
        yaxis_title="Encoding Method",
        height=max(400, len(y_labels) * 25 + 200),
        width=max(600, len(x_labels) * 60 + 200),
        font=dict(size=11)
    )
    
    # Reverse y-axis to show best performers at top
    fig.update_yaxes(autorange="reversed")
    
    # Save files
    html_path = out_dir / f"performance_heatmap_{tag}.html"
    png_path = out_dir / f"performance_heatmap_{tag}.png"
    
    fig.write_html(html_path)
    fig.write_image(png_path, width=800, height=max(400, len(y_labels) * 25 + 200))
    
    print(f"Saved: {html_path}")
    print(f"Saved: {png_path}")
    print(f"Saved: {csv_path}")
    
    # Create line plot showing robustness trends
    fig_lines = go.Figure()
    
    # Add a line for each encoding method
    colors = px.colors.qualitative.Set3
    for i, encoding in enumerate(y_labels[:10]):  # Limit to top 10 for readability
        y_vals = piv_ranked.loc[encoding].values
        fig_lines.add_trace(go.Scatter(
            x=x_labels,
            y=y_vals,
            mode='lines+markers',
            name=encoding,
            line=dict(color=colors[i % len(colors)]),
            hovertemplate=f'<b>{encoding}</b><br>' +
                         'Missing Data: %{x}<br>' +
                         f'{metric_name}: %{{y:.3f}}<br>' +
                         '<extra></extra>'
        ))
    
    fig_lines.update_layout(
        title={
            'text': f"{metric_name} Robustness - {strategy_name.title()} Strategy<br>" +
                   f"<sub>Top 10 encoding methods</sub>",
            'x': 0.5,
            'xanchor': 'center'
        },
        xaxis_title="Missing Data Percentage",
        yaxis_title=metric_name,
        height=500,
        width=800,
        legend=dict(
            orientation="v",
            yanchor="top",
            y=1,
            xanchor="left",
            x=1.02
        )
    )
    
    # Save line plot
    lines_html_path = out_dir / f"robustness_lines_{tag}.html"
    lines_png_path = out_dir / f"robustness_lines_{tag}.png"
    
    fig_lines.write_html(lines_html_path)
    fig_lines.write_image(lines_png_path, width=1000, height=500)
    
    print(f"Saved: {lines_html_path}")
    print(f"Saved: {lines_png_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate per-strategy performance heatmaps")
    parser.add_argument("--input", required=True, help="Input CSV file")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument("--strategy-col", default="strategy", help="Strategy column name")
    parser.add_argument("--percent-col", default="percent", help="Percent column name")
    parser.add_argument("--acc-col", default="accuracy", help="Accuracy column name")
    parser.add_argument("--f1-col", default="f1_macro", help="F1 column name")
    parser.add_argument("--precision-col", default="precision_macro", help="Precision column name")
    parser.add_argument("--recall-col", default="recall_macro", help="Recall column name")
    parser.add_argument("--balanced-acc-col", default="balanced_accuracy", help="Balanced accuracy column name")
    parser.add_argument("--mcc-col", default="mcc", help="Matthews correlation coefficient column name")
    parser.add_argument("--rank-exclude-baseline", action="store_true", 
                       help="Exclude baseline (0%%) when ranking encodings")
    args = parser.parse_args()

    csv_path = args.input
    out_dir = Path(args.output_dir)
    strategy_col = args.strategy_col
    percent_col = args.percent_col
    acc_col = args.acc_col
    f1_col = args.f1_col
    precision_col = args.precision_col
    recall_col = args.recall_col
    balanced_acc_col = args.balanced_acc_col
    mcc_col = args.mcc_col
    rank_exclude_baseline = args.rank_exclude_baseline

    df = pd.read_csv(csv_path)

    # Detect encoding column
    enc_col = None
    for c in df.columns:
        if c.lower() == "encoding" or "encod" in c.lower():
            enc_col = c
            break
    if enc_col is None:
        raise ValueError("Couldn't find an encoding column (looked for 'encoding' or '*encod*').")

    # Check required columns
    need = {strategy_col, percent_col}
    if acc_col: 
        need.add(acc_col)
    if not need.issubset(df.columns):
        raise ValueError(f"Missing required columns: {need - set(df.columns)}")

    # Coerce numerics
    df[percent_col] = pd.to_numeric(df[percent_col], errors="coerce")
    metric_cols = [acc_col, f1_col, precision_col, recall_col, balanced_acc_col, mcc_col]
    for col in metric_cols:
        if col and col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Strategy order (optional)
    preferred = ["center", "left", "random", "right"]
    strategies = df[strategy_col].dropna().unique().tolist()
    ordered_strats = ([s for s in preferred if s in strategies] + 
                     [s for s in sorted(strategies) if s not in preferred])

    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Found strategies: {ordered_strats}")
    print(f"Generating interactive heatmaps for {len(ordered_strats)} strategies...")

    for strat in ordered_strats:
        sub = df[df[strategy_col] == strat].dropna(subset=[percent_col])
        if sub.empty:
            print(f"No data for strategy: {strat}")
            continue
            
        tag_base = f"{strat}"
        
        # Generate heatmaps for all available metrics
        metric_info = [
            (acc_col, "accuracy"),
            (f1_col, "f1"),
            (precision_col, "precision"),
            (recall_col, "recall"),
            (balanced_acc_col, "balanced_accuracy"),
            (mcc_col, "mcc")
        ]
        
        for col, tag_prefix in metric_info:
            if col and col in df.columns and not sub[col].isna().all():
                make_heatmap_for_metric(sub, enc_col, percent_col, col, 
                                      f"{tag_prefix}_{tag_base}", out_dir, rank_exclude_baseline)

    print("Interactive heatmap generation complete!")
    
    # Create summary dashboard
    create_summary_dashboard(df, enc_col, strategy_col, percent_col, acc_col, f1_col, out_dir)


def create_summary_dashboard(df, enc_col, strategy_col, percent_col, acc_col, f1_col, out_dir):
    """Create a summary dashboard with all strategies."""
    from plotly.subplots import make_subplots
    
    strategies = df[strategy_col].dropna().unique()
    
    # Create subplot for accuracy across all strategies
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=[f"{s.title()} Strategy" for s in sorted(strategies)[:4]],
        shared_xaxes=True,
        shared_yaxes=True,
        vertical_spacing=0.1,
        horizontal_spacing=0.1
    )
    
    colors = px.colors.qualitative.Set1
    
    for i, strategy in enumerate(sorted(strategies)[:4]):
        row = (i // 2) + 1
        col = (i % 2) + 1
        
        sub = df[df[strategy_col] == strategy]
        
        # Get top 5 encodings for this strategy
        strategy_means = sub.groupby(enc_col)[acc_col].mean().sort_values(ascending=False)
        top_encodings = strategy_means.head(5).index
        
        for j, encoding in enumerate(top_encodings):
            enc_data = sub[sub[enc_col] == encoding].sort_values(percent_col)
            
            fig.add_trace(
                go.Scatter(
                    x=[f"{int(p)}%" for p in enc_data[percent_col]],
                    y=enc_data[acc_col],
                    mode='lines+markers',
                    name=encoding,
                    line=dict(color=colors[j % len(colors)]),
                    showlegend=(i == 0),  # Only show legend for first subplot
                    hovertemplate=f'<b>{encoding}</b><br>' +
                                 'Missing: %{x}<br>' +
                                 'Accuracy: %{y:.3f}<br>' +
                                 '<extra></extra>'
                ),
                row=row, col=col
            )
    
    fig.update_layout(
        title={
            'text': "Robustness Comparison Across Missing Data Strategies<br>" +
                   "<sub>Top 5 encoding methods per strategy</sub>",
            'x': 0.5,
            'xanchor': 'center'
        },
        height=800,
        width=1200,
        legend=dict(
            orientation="v",
            yanchor="top",
            y=1,
            xanchor="left",
            x=1.02
        )
    )
    
    fig.update_xaxes(title_text="Missing Data Percentage")
    fig.update_yaxes(title_text="Accuracy")
    
    # Save dashboard
    dashboard_html = out_dir / "robustness_dashboard.html"
    dashboard_png = out_dir / "robustness_dashboard.png"
    
    fig.write_html(dashboard_html)
    fig.write_image(dashboard_png, width=1200, height=800)
    
    print(f"Saved: {dashboard_html}")
    print(f"Saved: {dashboard_png}")


if __name__ == "__main__":
    main()