# Protein Sequence Robustness Analysis Pipeline

A Snakemake workflow for analyzing protein sequence encoding robustness using ProFeatX.

## Requirements

- Python 3.8+
- Snakemake 7.0+
- Required Python packages (see requirements.txt)
- C++ compiler (for ProFeatX)

## Quick Start

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Prepare your data:
   - Place aligned protein sequences in FASTA format in `data/`
   - Place corresponding labels in CSV format in `data/`
   - Update `config.yaml` with your file paths

3. Run the analysis:
   ```bash
   snakemake -s run_experiment.smk results/analysis_complete.done -j4
   ```

## Configuration

Edit `config.yaml` to specify:
- Input files (alignment_fasta, labels_csv)
- Encoding methods to test
- Missing data strategies and percentages
- Model parameters

## Outputs

Results will be generated in:
- `results/aggregate/summary.csv` - Main results summary
- `results/visualizations/` - Interactive plots and heatmaps
- `results/{encoding}/` - Per-encoding detailed results

## Encoding Methods

Supports 12 protein encoding methods via ProFeatX:
- onehot, CKSAAP, CT, KSCT, DPC, CTDT, TPC, CTDD, AAC, APAAC, CTDC, PAAC

## Data Format

- FASTA: Aligned protein sequences with unique IDs
- CSV: Two columns - 'id' (matching FASTA IDs) and 'label' (classification target)
