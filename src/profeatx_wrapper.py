import os
import shutil
import subprocess
import tempfile
from pathlib import Path
import argparse
import json
from typing import Dict, List

import numpy as np
import pandas as pd
from Bio import SeqIO

CACHE_DIR = Path(os.environ.get("PROFEATX_CACHE", Path.home() / ".cache" / "profeatx-wrapper"))
BIN_PATH = CACHE_DIR / "profeatx"
SRC_URL = "https://github.com/usubioinfo/profeatx.git"

def _brew_prefix(pkg: str) -> str:
    try:
        out = subprocess.check_output(["brew", "--prefix", pkg], text=True).strip()
        return out
    except Exception:
        return ""

def ensure_built(verbose: bool = False) -> Path:
    """
    Ensure profeatx binary exists & is executable.
    Returns BIN_PATH.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if BIN_PATH.exists() and os.access(BIN_PATH, os.X_OK):
        if verbose: print(f"[profeatx-wrapper] Using cached binary: {BIN_PATH}")
        return BIN_PATH

    # Toolchain discovery
    llvm_prefix = _brew_prefix("llvm")
    libomp_prefix = _brew_prefix("libomp")
    if not llvm_prefix or not libomp_prefix:
        raise RuntimeError(
            "Homebrew llvm/libomp not found. Install them first:\n  brew install llvm libomp"
        )

    clangpp = Path(llvm_prefix) / "bin" / "clang++"
    include = Path(libomp_prefix) / "include"
    lib = Path(libomp_prefix) / "lib"

    # Clone & build
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        if verbose: print("[profeatx-wrapper] Cloning ProFeatX source…")
        subprocess.check_call(["git", "clone", "--depth=1", SRC_URL, str(td / "src")])
        src = td / "src"
        
        # Find main.cpp specifically
        main_cpp = src / "main.cpp"
        if not main_cpp.exists():
            raise RuntimeError("main.cpp not found in ProFeatX repository.")

        env = os.environ.copy()
        cmd = [
            str(clangpp),
            str(main_cpp),
            "-o", str(BIN_PATH),
            "-std=c++11",
            "-O3",
            f"-I{include}",
            f"-L{lib}",
            "-fopenmp=libomp",
            "-lomp"
        ]
        if verbose:
            print("[profeatx-wrapper] Compile cmd:\n ", " ".join(cmd))
        subprocess.check_call(cmd, cwd=str(src), env=env)

    BIN_PATH.chmod(0o755)
    if verbose: print(f"[profeatx-wrapper] Built binary at: {BIN_PATH}")
    return BIN_PATH


def run_profeatx(input_fasta: str, output_file: str, encoding: str, verbose: bool = False) -> None:
    """
    Run ProFeatX binary with specified parameters.
    """
    binary = ensure_built(verbose=verbose)
    
    # Build command with method-specific parameters
    cmd = [str(binary), "-i", input_fasta, "-o", output_file, "-e", encoding]
    
    # Add default parameters for methods that require them
    if encoding in ["Moran", "Geary", "NMB"]:
        cmd.extend(["--lag", "30"])  # Default lag parameter
    elif encoding in ["CKSAAP", "CKSAAGP"]:
        cmd.extend(["--gap", "5"])   # Default gap parameter
    elif encoding in ["EAAC", "EGAAC"]:
        cmd.extend(["--window", "5"]) # Default window parameter
    elif encoding == "EBGW":
        cmd.extend(["--k", "20"])    # Default k parameter
    elif encoding == "KSCT":
        cmd.extend(["--k", "1"])     # Default k parameter for KSCT
    elif encoding == "QSO":
        cmd.extend(["--lag", "30", "--weight", "0.1"])  # Default QSO parameters
    elif encoding == "SOCN":
        cmd.extend(["--lag", "30"])  # Default lag parameter
    elif encoding in ["PAAC", "APAAC"]:
        cmd.extend(["--lag", "30", "--weight", "0.05"])  # Default PAAC parameters
    elif encoding in ["AAI", "BLOSUM62", "ZS", "Binary", "TVD", "EAAC", "EGAAC"]:
        # These methods require all sequences to have the same length
        # Add --crop flag to automatically crop to shortest sequence
        # Note: This may cause feature dimension mismatches with missing data
        cmd.extend(["--crop"])
    
    if verbose:
        print(f"[profeatx-wrapper] Running: {' '.join(cmd)}")
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ProFeatX failed with return code {result.returncode}:\n"
                          f"STDOUT: {result.stdout}\n"
                          f"STDERR: {result.stderr}")


def parse_profeatx_output(output_file: str) -> tuple[np.ndarray, List[str]]:
    """
    Parse ProFeatX output file and return feature matrix and sequence IDs.
    """
    # Check if file exists and has content
    if not os.path.exists(output_file):
        raise FileNotFoundError(f"ProFeatX output file not found: {output_file}")
    
    if os.path.getsize(output_file) == 0:
        raise ValueError(f"ProFeatX output file is empty: {output_file}")
    
    try:
        # ProFeatX outputs tab-separated values with headers
        # First column is sequence name, rest are feature values
        df = pd.read_csv(output_file, sep='\t')
        
        if df.empty:
            raise ValueError(f"ProFeatX output file contains no data: {output_file}")
        
        # Extract IDs (first column) and features (remaining columns)
        ids = df.iloc[:, 0].astype(str).tolist()
        features = df.iloc[:, 1:].values.astype(np.float32)
        
        return features, ids
    
    except pd.errors.EmptyDataError as e:
        # Read the file content to debug
        with open(output_file, 'r') as f:
            content = f.read()
        raise ValueError(f"Failed to parse ProFeatX output file {output_file}. Content:\n{content[:500]}") from e


def main():
    parser = argparse.ArgumentParser(description="ProFeatX wrapper for protein sequence encoding")
    parser.add_argument("--fasta", required=True, help="Input FASTA file")
    parser.add_argument("--labels", required=True, help="Labels CSV file")
    parser.add_argument("--method", required=True, help="Encoding method")
    parser.add_argument("--fmap", default="{}", help="Feature mapping (JSON)")
    parser.add_argument("--outdir", required=True, help="Output directory for matrix")
    parser.add_argument("--y", required=True, help="Output file for labels")
    parser.add_argument("--ids", required=True, help="Output file for IDs")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.outdir, exist_ok=True)
    
    # Create parent directories for output files if they have directories
    y_dir = os.path.dirname(args.y)
    if y_dir:
        os.makedirs(y_dir, exist_ok=True)
    
    ids_dir = os.path.dirname(args.ids)
    if ids_dir:
        os.makedirs(ids_dir, exist_ok=True)
    
    # Parse feature mapping
    try:
        fmap = json.loads(args.fmap)
    except json.JSONDecodeError:
        fmap = {}
    
    # Map method name if needed
    profeatx_method = fmap.get(args.method, args.method)
    
    # Create temporary output file for ProFeatX
    import tempfile
    import time
    
    tmp_output = tempfile.mktemp(suffix='.txt')
    
    try:
        # Run ProFeatX
        run_profeatx(args.fasta, tmp_output, profeatx_method, verbose=args.verbose)
        
        # Wait a moment for file system to sync
        time.sleep(0.1)
        
        # Parse output
        features, seq_ids = parse_profeatx_output(tmp_output)
        
        # Load labels and align with sequences
        labels_df = pd.read_csv(args.labels)
        # Normalize column names
        if 'ID' in labels_df.columns:
            labels_df = labels_df.rename(columns={'ID': 'id'})
        if 'Lineage' in labels_df.columns:
            labels_df = labels_df.rename(columns={'Lineage': 'label'})
        
        # Create lookup for labels
        label_dict = dict(zip(labels_df['id'].astype(str), labels_df['label'].astype(str)))
        
        # Align labels with sequence order
        aligned_labels = []
        aligned_features = []
        aligned_ids = []
        
        for i, seq_id in enumerate(seq_ids):
            if seq_id in label_dict:
                aligned_labels.append(label_dict[seq_id])
                aligned_features.append(features[i])
                aligned_ids.append(seq_id)
        
        if not aligned_labels:
            raise ValueError("No matching sequences found between FASTA and labels")
        
        # Convert to arrays
        X = np.array(aligned_features)
        y = np.array(aligned_labels, dtype=np.str_)
        
        # Save outputs
        np.save(os.path.join(args.outdir, "matrix.npy"), X)
        np.save(args.y, y)
        
        with open(args.ids, 'w') as f:
            for seq_id in aligned_ids:
                f.write(f"{seq_id}\n")
        
        if args.verbose:
            print(f"[profeatx-wrapper] Saved {X.shape[0]} sequences with {X.shape[1]} features")
            print(f"[profeatx-wrapper] Feature matrix: {os.path.join(args.outdir, 'matrix.npy')}")
            print(f"[profeatx-wrapper] Labels: {args.y}")
            print(f"[profeatx-wrapper] IDs: {args.ids}")
    
    finally:
        # Clean up temporary file
        if os.path.exists(tmp_output):
            os.unlink(tmp_output)


if __name__ == "__main__":
    main()