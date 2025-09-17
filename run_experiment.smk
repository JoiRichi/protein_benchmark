configfile: "config.yaml"

import os
from collections import OrderedDict

# Prefer dedicated one-hot rules over generic profeatx rules
ruleorder: encode_onehot_experiment > encode_profeatx_experiment
ruleorder: encode_onehot_train > encode_profeatx_train

ENCODINGS = config["encodings"]
ROBUST = config["missing_strategies"]
PCTS = [int(pct) for pct in config["missing_percents"]]

# --------- RULE ALL ---------
rule all:
    input:
        # CV reports for each encoding
        expand("results/{enc}/cv/metrics.json", enc=ENCODINGS),
        # Final models
        expand("results/{enc}/model/model.pkl", enc=ENCODINGS),
        # Robustness metrics
        expand("results/{enc}/robust/{strategy}/{pct}/metrics.json",
               enc=ENCODINGS, strategy=ROBUST, pct=PCTS),
        "results/aggregate/summary.csv"

# --------- DATA SPLIT ---------
rule split_data:
    input:
        fasta=config["alignment_fasta"],
        labels=config["labels_csv"],
    output:
        train_fasta="work/train/aln.fasta",
        exp_fasta="work/experiment/aln.fasta",
        train_labels="work/train/labels.csv",
        exp_labels="work/experiment/labels.csv"
    params:
        exp_frac=lambda wc: float(config.get("experiment_size", 0.20)),
        seed=lambda wc: int(config.get("random_seed", 42))
    run:
        import pandas as pd
        import numpy as np
        from Bio import SeqIO
        import hashlib

        # ---- Load data
        labels = pd.read_csv(input.labels)
        required_cols = {"ID", "Lineage"}
        missing = required_cols - set(labels.columns)
        if missing:
            raise ValueError(f"labels_csv must contain columns {required_cols}, missing: {missing}")

        # Read FASTA and index by record.id
        records = list(SeqIO.parse(input.fasta, "fasta"))
        if not records:
            raise ValueError("Input FASTA appears to be empty.")
        seq_by_id = {rec.id: rec for rec in records}

        # Ensure ID types are strings for consistent matching
        labels["ID"] = labels["ID"].astype(str)

        # Keep only rows whose IDs exist in FASTA
        labels_in_fasta = labels[labels["ID"].isin(seq_by_id.keys())].copy()
        if labels_in_fasta.empty:
            raise ValueError("No IDs in labels_csv match IDs in the FASTA.")

        # Optionally warn if there are mismatches
        n_missing_labels = labels.shape[0] - labels_in_fasta.shape[0]
        n_missing_fasta = len(seq_by_id) - labels_in_fasta["ID"].nunique()
        if n_missing_labels:
            print(f"[split_data] Warning: {n_missing_labels} label rows had IDs not found in FASTA and were dropped.")
        if n_missing_fasta:
            print(f"[split_data] Warning: {n_missing_fasta} FASTA sequences have no label and were dropped.")

        # ---- Stratified split by Lineage
        rng = np.random.RandomState(params.seed)
        exp_ids = []
        train_ids = []

        for lineage, df_grp in labels_in_fasta.groupby("Lineage"):
            idx = df_grp.index.to_numpy()
            n = len(idx)

            if n == 1:
                # With a singleton class, keep it in train to avoid empty-train class.
                train_ids.extend(df_grp["ID"].tolist())
                continue

            # Number to send to experiment set (at least 1, at most n-1)
            n_exp = int(round(n * params.exp_frac))
            n_exp = max(1, min(n - 1, n_exp))

            chosen = set(rng.choice(idx, size=n_exp, replace=False))
            exp_ids.extend(labels_in_fasta.loc[list(chosen), "ID"].tolist())
            remaining = set(idx) - chosen
            train_ids.extend(labels_in_fasta.loc[list(remaining), "ID"].tolist())

        # Deduplicate and build DataFrames
        exp_ids = list(OrderedDict.fromkeys(exp_ids))
        train_ids = list(OrderedDict.fromkeys(train_ids))

        train_df = labels_in_fasta[labels_in_fasta["ID"].isin(train_ids)].copy()
        exp_df = labels_in_fasta[labels_in_fasta["ID"].isin(exp_ids)].copy()

        # Sort for reproducibility
        train_df = train_df.sort_values(["Lineage", "ID"])
        exp_df = exp_df.sort_values(["Lineage", "ID"])

        # ---- Write FASTAs
        train_recs = [seq_by_id[i] for i in train_df["ID"]]
        exp_recs = [seq_by_id[i] for i in exp_df["ID"]]

        # Create output directories
        os.makedirs(os.path.dirname(output.train_fasta), exist_ok=True)
        os.makedirs(os.path.dirname(output.exp_fasta), exist_ok=True)
        
        SeqIO.write(train_recs, output.train_fasta, "fasta")
        SeqIO.write(exp_recs, output.exp_fasta, "fasta")

        # ---- Write label CSVs
        train_df.to_csv(output.train_labels, index=False)
        exp_df.to_csv(output.exp_labels, index=False)

        # Final sanity prints
        print(f"[split_data] Train: {len(train_recs)} seqs, {train_df['Lineage'].nunique()} lineages.")
        print(f"[split_data] Experiment: {len(exp_recs)} seqs, {exp_df['Lineage'].nunique()} lineages.")


rule encode_onehot_train:
    input:
        fasta="work/train/aln.fasta",
        labels="work/train/labels.csv"
    output:
        X="work/train/encodings/onehot/X.npy",
        y="work/train/encodings/onehot/y.npy",
        ids="work/train/encodings/onehot/ids.txt"
    params:
        alphabet=lambda wc: config.get("aa_alphabet", list("ACDEFGHIKLMNPQRSTVWY"))
    run:
        import numpy as np
        import pandas as pd
        from Bio import AlignIO
        import os

        # AA alphabet including gaps. Unknowns -> zero vector.
        alphabet = [a.upper() for a in params.alphabet]
        L = len(alphabet)

        # --- Mapping: AA -> one-hot vector of length L
        eye = np.eye(L, dtype=np.float32)
        mapping = {aa: eye[i] for i, aa in enumerate(alphabet)}
        zero_vec = np.zeros(L, dtype=np.float32)

        def onehot_alignment_aa(alignment_path):
            aln = AlignIO.read(alignment_path, "fasta")
            aln_len = aln.get_alignment_length()

            def encode_seq(seq):
                seq_array = list(str(seq).upper())

                # Safely find first/last non-gap
                start_idx = next((i for i, aa in enumerate(seq_array) if aa != '-'), None)
                end_off = next((i for i, aa in enumerate(reversed(seq_array)) if aa != '-'), None)
                end_idx = None if end_off is None else len(seq_array) - end_off

                # Convert leading/trailing gaps to sentinel 'X' (will map to zero_vec)
                if start_idx is not None and start_idx > 0:
                    seq_array[:start_idx] = ['X'] * start_idx
                if end_idx is not None and end_idx < len(seq_array):
                    seq_array[end_idx:] = ['X'] * (len(seq_array) - end_idx)

                # Map characters; unknowns & '-' -> zero_vec
                rows = [mapping.get(aa, zero_vec) for aa in seq_array]
                mat = np.vstack(rows)              # (aln_len, L)
                return mat.reshape(-1)             # flatten (pos-major)

            ids = []
            encoded = []
            for rec in aln:
                ids.append(rec.id)
                encoded.append(encode_seq(rec.seq))

            X = np.vstack(encoded)                 # (n_seq, aln_len*L)
            return ids, X, aln_len

        # --- Load data
        labels = pd.read_csv(input.labels)
        if not {"ID", "Lineage"}.issubset(labels.columns):
            raise ValueError("labels.csv must contain columns: ID, Lineage")

        labels["ID"] = labels["ID"].astype(str)

        fasta_ids, X_all, aln_len = onehot_alignment_aa(input.fasta)
        fasta_ids = [str(i) for i in fasta_ids]

        # Build index for FASTA encodings
        idx_by_id = {i: k for k, i in enumerate(fasta_ids)}

        # Keep only IDs present in FASTA, preserve labels order
        mask = labels["ID"].isin(idx_by_id)
        if not mask.any():
            raise ValueError("No IDs from labels.csv are present in the FASTA.")
        dropped = (~mask).sum()
        if dropped:
            print(f"[encode_onehot_train] Warning: {dropped} label rows dropped (ID not in FASTA).")

        labels = labels.loc[mask].copy()
        order = [idx_by_id[i] for i in labels["ID"]]
        X = X_all[np.array(order), :]
        ids_ordered = labels["ID"].tolist()
        y = labels["Lineage"].astype(str).to_numpy()

        # --- Sanity checks
        expected_width = aln_len * L
        if X.shape[1] != expected_width:
            raise ValueError(f"Encoded width {X.shape[1]} != expected {expected_width} "
                             f"(aln_len={aln_len}, alphabet={L}).")

        # --- Ensure output dirs exist
        os.makedirs(os.path.dirname(output.X), exist_ok=True)

        # --- Save outputs
        np.save(output.X, X.astype(np.float32))
        np.save(output.y, np.asarray(y, dtype=np.str_))  # ensure non-object string dtype
        with open(output.ids, "w") as fh:
            fh.write("\n".join(ids_ordered) + "\n")

        print(f"[encode_onehot_train] Saved X: {X.shape}, y: {y.shape}, ids: {len(ids_ordered)}")

rule remove_gaps_train:
    input: "work/train/aln.fasta"
    output: "work/train/ungapped.fasta"
    run:
        from Bio import SeqIO
        import os

        os.makedirs(os.path.dirname(output[0]), exist_ok=True)
        
        with open(output[0], "w") as oh:
            for rec in SeqIO.parse(input[0], "fasta"):
                # make a shallow copy to avoid mutating the parsed object
                new_rec = rec[:]
                ungapped = "".join(ch for ch in str(rec.seq) if ch != '-')
                new_rec.seq = type(rec.seq)(ungapped)
                SeqIO.write(new_rec, oh, "fasta")

rule encode_profeatx_train:
    wildcard_constraints:
        enc="(?!onehot).*"
    input:
        fasta="work/train/ungapped.fasta",
        labels="work/train/labels.csv"
    output:
        X=directory("work/train/encodings/{enc}/X"),
        y="work/train/encodings/{enc}/y.npy",
        ids="work/train/encodings/{enc}/ids.txt"
    params:
        method=lambda wc: wc.enc,
        fmap=lambda wc: config.get("profeatx_map", {})
    run:
        import os
        os.makedirs(os.path.dirname(output.y), exist_ok=True)
        
        shell(
            "python src/profeatx_wrapper.py --fasta {input.fasta} "
            "--labels {input.labels} --method {params.method} "
            "--fmap '{params.fmap}' --outdir {output.X} --y {output.y} --ids {output.ids} --verbose"
        )

# Tie onehot into the same path shape for modeling convenience
rule symlink_onehot_train:
    input:
        X="work/train/encodings/onehot/X.npy",
        y="work/train/encodings/onehot/y.npy",
        ids="work/train/encodings/onehot/ids.txt"
    output:
        Xdir=directory("work/train/encodings/onehot/X")
    shell:
        """
        mkdir -p {output.Xdir}
        ln -sf $(realpath {input.X}) {output.Xdir}/matrix.npy
        # y.npy and ids.txt are already produced; do not duplicate as outputs
        """

# --------- MODEL: GRID SEARCH + CV + FINAL TRAIN ---------
rule grid_search_rf:
    input:
        X="work/train/encodings/{enc}/X",
        y="work/train/encodings/{enc}/y.npy",
        ids="work/train/encodings/{enc}/ids.txt"
    output:
        best="results/{enc}/cv/best_params.json",
        report="results/{enc}/cv/grid_report.csv"
    params:
        grid=lambda wc: config["rf_grid"],
        folds=lambda wc: config["cv_folds"]
    run:
        import json, os, numpy as np, pandas as pd
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import GridSearchCV, StratifiedKFold

        os.makedirs(os.path.dirname(output.best), exist_ok=True)
        
        X = np.load(os.path.join(input.X, "matrix.npy"))
        y = np.load(input.y)
        grid = params.grid
        # Cap folds to minimum class count (>=2)
        unique, counts = np.unique(y, return_counts=True)
        min_per_class = int(counts.min()) if counts.size else 2
        effective_folds = max(2, min(params.folds, min_per_class))
        cv = StratifiedKFold(n_splits=effective_folds, shuffle=True, random_state=1)

        gs = GridSearchCV(
            RandomForestClassifier(random_state=1, n_jobs=-1),
            grid, scoring="f1_macro", cv=cv, n_jobs=-1, verbose=1
        )
        gs.fit(X, y)
        pd.DataFrame(gs.cv_results_).to_csv(output.report, index=False)
        with open(output.best, "w") as f:
            json.dump(gs.best_params_, f)

rule cv_evaluate:
    input:
        X="work/train/encodings/{enc}/X",
        y="work/train/encodings/{enc}/y.npy",
        ids="work/train/encodings/{enc}/ids.txt",
        best="results/{enc}/cv/best_params.json"
    output:
        "results/{enc}/cv/metrics.json"
    params:
        folds=lambda wc: config["cv_folds"]
    run:
        import json, os, numpy as np, pandas as pd
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import cross_validate, StratifiedKFold

        X = np.load(os.path.join(input.X, "matrix.npy"))
        y = np.load(input.y)
        best = json.load(open(input.best))
        # Cap folds to minimum class count (>=2)
        unique, counts = np.unique(y, return_counts=True)
        min_per_class = int(counts.min()) if counts.size else 2
        effective_folds = max(2, min(params.folds, min_per_class))
        cv = StratifiedKFold(n_splits=effective_folds, shuffle=True, random_state=1)

        clf = RandomForestClassifier(random_state=1, n_jobs=-1, **best)
        scores = cross_validate(clf, X, y, cv=cv,
                                scoring=["accuracy", "f1_macro", "precision_macro", 
                                        "recall_macro", "balanced_accuracy"], n_jobs=-1)
        metrics = {k: float(np.mean(v)) for k,v in scores.items() if k.startswith("test_")}
        
        # Add Matthews Correlation Coefficient (MCC) - requires manual calculation
        from sklearn.metrics import matthews_corrcoef
        mcc_scores = []
        for train_idx, test_idx in cv.split(X, y):
            X_train_fold, X_test_fold = X[train_idx], X[test_idx]
            y_train_fold, y_test_fold = y[train_idx], y[test_idx]
            clf_fold = RandomForestClassifier(random_state=1, n_jobs=-1, **best)
            clf_fold.fit(X_train_fold, y_train_fold)
            y_pred_fold = clf_fold.predict(X_test_fold)
            mcc_scores.append(matthews_corrcoef(y_test_fold, y_pred_fold))
        metrics["test_mcc"] = float(np.mean(mcc_scores))
        with open(output[0], "w") as f:
            json.dump(metrics, f)

rule train_final:
    input:
        X="work/train/encodings/{enc}/X",
        y="work/train/encodings/{enc}/y.npy",
        best="results/{enc}/cv/best_params.json"
    output:
        model="results/{enc}/model/model.pkl"
    run:
        import json, os, numpy as np, joblib
        from sklearn.ensemble import RandomForestClassifier

        os.makedirs(os.path.dirname(output.model), exist_ok=True)
        
        X = np.load(os.path.join(input.X, "matrix.npy"))
        y = np.load(input.y)
        best_params = json.load(open(input.best))

        clf = RandomForestClassifier(**best_params, random_state=1, n_jobs=-1)
        clf.fit(X, y)
        
        joblib.dump(clf, output.model)

# --------- EXPERIMENT SET: GENERATE MISSINGNESS VARIANTS ---------
rule make_missing_variants:
    wildcard_constraints:
        pct="[0-9]+"
    input: 
        fasta="work/experiment/aln.fasta"
    output: 
        fasta="work/experiment/missing/{strategy}/{pct}.fasta"
    params:
        strategy=lambda wc: wc.strategy,
        pct=lambda wc: int(wc.pct),
        seedlist=lambda wc: config["random_seeds"]
    run: 
        import random, math
        from Bio import SeqIO
        import os

        os.makedirs(os.path.dirname(output.fasta), exist_ok=True)
        
        strategy = params.strategy
        pct = params.pct
        seeds = params.seedlist

        def mask(seq, i, j, char='X'):
            return seq[:i] + char*(j-i) + seq[j:]

        recs_out = []
        for r in SeqIO.parse(input.fasta, "fasta"):
            s = str(r.seq)
            L = len(s)
            if pct == 0 or strategy == "full":
                recs_out.append(r)
                continue
            k = max(1, math.floor(L * (pct/100.0)))
            if strategy == "right":
                # mask last k positions with 'X' to preserve alignment length
                start = max(0, L - k)
                s2 = mask(s, start, L)
            elif strategy == "left":
                # mask first k positions with 'X' to preserve alignment length
                end = min(L, k)
                s2 = mask(s, 0, end)
            elif strategy == "center":
                start = (L - k)//2
                s2 = mask(s, start, start+k)
            elif strategy == "random":
                random.seed(seeds[0])
                idx = sorted(random.sample(range(L), k))
                s2 = list(s)
                for i in idx:
                    s2[i] = 'X'
                s2 = "".join(s2)
            else:
                s2 = s
            
            # Handle empty sequences
            if len(s2) == 0:
                print(f"Warning: Sequence {r.id} became empty after processing")
                continue
                
            r.seq = type(r.seq)(s2)
            recs_out.append(r)

        SeqIO.write(recs_out, output.fasta, "fasta")

# --------- ENCODE EXPERIMENT SET (ONE-HOT + PROFEATX) ---------
rule encode_onehot_experiment:
    input:
        fasta="work/experiment/missing/{strategy}/{pct}.fasta",
        labels="work/experiment/labels.csv"
    output:
        X="work/experiment/enc/{strategy}/{pct}/onehot/X.npy",
        y="work/experiment/enc/{strategy}/{pct}/onehot/y.npy",
        ids="work/experiment/enc/{strategy}/{pct}/onehot/ids.txt"
    params:
        alphabet=lambda wc: config.get("aa_alphabet", list("ACDEFGHIKLMNPQRSTVWY"))
    run:
        import numpy as np
        import pandas as pd
        from Bio import AlignIO
        import os

        os.makedirs(os.path.dirname(output.X), exist_ok=True)
        
        # AA alphabet including gaps. Unknowns -> zero vector.
        alphabet = [a.upper() for a in params.alphabet]
        L = len(alphabet)

        # --- Mapping: AA -> one-hot vector of length L
        eye = np.eye(L, dtype=np.float32)
        mapping = {aa: eye[i] for i, aa in enumerate(alphabet)}
        zero_vec = np.zeros(L, dtype=np.float32)

        def onehot_alignment_aa(alignment_path):
            aln = AlignIO.read(alignment_path, "fasta")
            aln_len = aln.get_alignment_length()

            def encode_seq(seq):
                seq_array = list(str(seq).upper())

                # Safely find first/last non-gap
                start_idx = next((i for i, aa in enumerate(seq_array) if aa != '-'), None)
                end_off = next((i for i, aa in enumerate(reversed(seq_array)) if aa != '-'), None)
                end_idx = None if end_off is None else len(seq_array) - end_off

                # Convert leading/trailing gaps to sentinel 'X' (will map to zero_vec)
                if start_idx is not None and start_idx > 0:
                    seq_array[:start_idx] = ['X'] * start_idx
                if end_idx is not None and end_idx < len(seq_array):
                    seq_array[end_idx:] = ['X'] * (len(seq_array) - end_idx)

                # Map characters; unknowns & '-' -> zero_vec
                rows = [mapping.get(aa, zero_vec) for aa in seq_array]
                mat = np.vstack(rows)              # (aln_len, L)
                return mat.reshape(-1)             # flatten (pos-major)

            ids = []
            encoded = []
            for rec in aln:
                ids.append(rec.id)
                encoded.append(encode_seq(rec.seq))

            X = np.vstack(encoded)                 # (n_seq, aln_len*L)
            return ids, X, aln_len

        # --- Load data
        labels = pd.read_csv(input.labels)
        if not {"ID", "Lineage"}.issubset(labels.columns):
            raise ValueError("labels.csv must contain columns: ID, Lineage")

        labels["ID"] = labels["ID"].astype(str)

        fasta_ids, X_all, aln_len = onehot_alignment_aa(input.fasta)
        fasta_ids = [str(i) for i in fasta_ids]

        # Build index for FASTA encodings
        idx_by_id = {i: k for k, i in enumerate(fasta_ids)}

        # Keep only IDs present in FASTA, preserve labels order
        mask = labels["ID"].isin(idx_by_id)
        if not mask.any():
            raise ValueError("No IDs from labels.csv are present in the FASTA.")
        dropped = (~mask).sum()
        if dropped:
            print(f"[encode_onehot_experiment] Warning: {dropped} label rows dropped (ID not in FASTA).")

        labels = labels.loc[mask].copy()
        order = [idx_by_id[i] for i in labels["ID"]]
        X = X_all[np.array(order), :]
        ids_ordered = labels["ID"].tolist()
        y = labels["Lineage"].astype(str).to_numpy()

        # --- Sanity checks
        expected_width = aln_len * L
        if X.shape[1] != expected_width:
            raise ValueError(f"Encoded width {X.shape[1]} != expected {expected_width} "
                             f"(aln_len={aln_len}, alphabet={L}).")

        # --- Save outputs
        np.save(output.X, X.astype(np.float32))
        np.save(output.y, np.asarray(y, dtype=np.str_))
        with open(output.ids, "w") as fh:
            fh.write("\n".join(ids_ordered) + "\n")

        print(f"[encode_onehot_experiment] Saved X: {X.shape}, y: {y.shape}, ids: {len(ids_ordered)}")

rule remove_gaps_experiment:
    wildcard_constraints:
        pct="[0-9]+"
    input: 
        "work/experiment/missing/{strategy}/{pct}.fasta"
    output: 
        "work/experiment/missing/{strategy}/{pct}.ungapped.fasta"
    run: 
        from Bio import SeqIO
        import os
        
        os.makedirs(os.path.dirname(output[0]), exist_ok=True)
        
        recs = []
        for r in SeqIO.parse(input[0], "fasta"):
            ungapped = "".join(ch for ch in str(r.seq) if ch not in ('-', 'X'))
            r.seq = type(r.seq)(ungapped)
            if len(r.seq) > 0:  # Skip empty sequences
                recs.append(r)
        SeqIO.write(recs, output[0], "fasta")

rule encode_profeatx_experiment:
    wildcard_constraints:
        enc="(?!onehot).*"
    input:
        fasta="work/experiment/missing/{strategy}/{pct}.ungapped.fasta",
        labels="work/experiment/labels.csv"
    output:
        Xdir=directory("work/experiment/enc/{strategy}/{pct}/{enc}/X"),
        y="work/experiment/enc/{strategy}/{pct}/{enc}/y.npy",
        ids="work/experiment/enc/{strategy}/{pct}/{enc}/ids.txt"
    params:
        method=lambda wc: wc.enc,
        fmap=lambda wc: config.get("profeatx_map", {})
    run:
        import os
        os.makedirs(os.path.dirname(output.y), exist_ok=True)
        
        shell(
            "python src/profeatx_wrapper.py --fasta {input.fasta} "
            "--labels {input.labels} --method {params.method} "
            "--fmap '{params.fmap}' --outdir {output.Xdir} --y {output.y} --ids {output.ids} --verbose"
        )

# Create directory structure for onehot experiment encodings
rule symlink_onehot_experiment:
    input:
        X="work/experiment/enc/{strategy}/{pct}/onehot/X.npy",
        y="work/experiment/enc/{strategy}/{pct}/onehot/y.npy",
        ids="work/experiment/enc/{strategy}/{pct}/onehot/ids.txt"
    output:
        Xdir=directory("work/experiment/enc/{strategy}/{pct}/onehot/X")
    shell:
        """
        mkdir -p {output.Xdir}
        ln -sf $(realpath {input.X}) {output.Xdir}/matrix.npy
        """

# --------- PREDICT + ASSESS ---------
rule predict_experiment:
    input:
        model="results/{enc}/model/model.pkl",
        Xdir="work/experiment/enc/{strategy}/{pct}/{enc}/X",
        y="work/experiment/enc/{strategy}/{pct}/{enc}/y.npy",
        ids="work/experiment/enc/{strategy}/{pct}/{enc}/ids.txt"
    output:
        pred="results/{enc}/robust/{strategy}/{pct}/pred.csv"
    run: 
        import os, numpy as np, pandas as pd, joblib
        
        os.makedirs(os.path.dirname(output.pred), exist_ok=True)
        
        model = joblib.load(input.model)
        X = np.load(os.path.join(input.Xdir, "matrix.npy"))
        ids = [l.strip() for l in open(input.ids)]
        
        # Check if model has predict_proba method
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X)
            pred = model.classes_[np.argmax(proba, axis=1)]
        else:
            pred = model.predict(X)
        
        pd.DataFrame({"id": ids, "pred": pred}).to_csv(output.pred, index=False)

rule assess_experiment:
    input:
        pred="results/{enc}/robust/{strategy}/{pct}/pred.csv",
        labels="work/experiment/labels.csv"
    output:
        metrics="results/{enc}/robust/{strategy}/{pct}/metrics.json"
    run: 
        import json, pandas as pd, numpy as np
        from sklearn.metrics import (accuracy_score, f1_score, precision_score, 
                                   recall_score, balanced_accuracy_score, 
                                   matthews_corrcoef)
        
        os.makedirs(os.path.dirname(output.metrics), exist_ok=True)
        
        pred_df = pd.read_csv(input.pred)
        labels_df = pd.read_csv(input.labels)
        
        # Normalize column names
        labels_df = labels_df.rename(columns={"ID": "id", "Lineage": "label"})
        
        # Merge predictions with labels
        df = pred_df.merge(labels_df[["id", "label"]], on="id", how="inner")
        if df.empty:
            raise ValueError("No overlap between prediction IDs and labels IDs.")
        
        # Calculate all metrics
        y_true = df["label"]
        y_pred = df["pred"]
        
        metrics = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
            "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "mcc": float(matthews_corrcoef(y_true, y_pred)),
            "n_samples": int(df.shape[0])
        }
        
        with open(output.metrics, "w") as f:
            json.dump(metrics, f)

# --------- AGGREGATE ---------
rule aggregate_results:
    input:
        expand("results/{enc}/robust/{strategy}/{pct}/metrics.json",
               enc=ENCODINGS, strategy=ROBUST, pct=PCTS)
    output:
        "results/aggregate/summary.csv"
    run:
        import os, json, pandas as pd
        
        os.makedirs(os.path.dirname(output[0]), exist_ok=True)
        
        rows = []
        for metrics_file in input:
            # Extract encoding, strategy, and percent from path
            path_parts = metrics_file.split('/')
            enc = path_parts[1]
            strategy = path_parts[3]
            pct = path_parts[4]
            
            with open(metrics_file, 'r') as f:
                metrics = json.load(f)
                metrics.update({
                    "encoding": enc,
                    "strategy": strategy,
                    "percent": int(pct)
                })
                rows.append(metrics)
        
        df = pd.DataFrame(rows)
        df = df.sort_values(["encoding", "strategy", "percent"])
        df.to_csv(output[0], index=False)
        print(f"Aggregated {len(df)} results into {output[0]}")


# =============================================================================
# VISUALIZATION RULES
# =============================================================================

rule visualize_mean_performance:
    """Generate mean encoding performance visualization and ranking."""
    input:
        summary="results/aggregate/summary.csv"
    output:
        heatmap_html="results/visualizations/encoding_mean_performance_heatmap.html",
        heatmap_png="results/visualizations/encoding_mean_performance_heatmap.png",
        bars_html="results/visualizations/encoding_mean_performance_bars.html",
        bars_png="results/visualizations/encoding_mean_performance_bars.png",
        ranking="results/visualizations/encoding_rank_mean_performance.csv"
    run:
        import subprocess
        import os
        
        os.makedirs("results/visualizations", exist_ok=True)
        
        cmd = [
            "python", "scripts/visualization/mean_encoding_performance.py",
            "--input", input.summary,
            "--output-dir", "results/visualizations"
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"STDOUT: {result.stdout}")
            print(f"STDERR: {result.stderr}")
            raise RuntimeError(f"Visualization failed with return code {result.returncode}")
        
        print(result.stdout)


rule visualize_strategy_heatmaps:
    """Generate per-strategy performance heatmaps showing robustness to missing data."""
    input:
        summary="results/aggregate/summary.csv"
    output:
        done="results/visualizations/strategy_heatmaps.done"
    run:
        import subprocess
        import os
        
        os.makedirs("results/visualizations", exist_ok=True)
        
        cmd = [
            "python", "scripts/visualization/per_strategy_performance_heatmaps.py",
            "--input", input.summary,
            "--output-dir", "results/visualizations",
            "--rank-exclude-baseline"
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"STDOUT: {result.stdout}")
            print(f"STDERR: {result.stderr}")
            raise RuntimeError(f"Strategy heatmaps failed with return code {result.returncode}")
        
        print(result.stdout)
        
        # Create done file
        with open(output.done, "w") as f:
            f.write("Strategy heatmaps generated successfully\n")


rule visualize_rf_grid_search:
    """Generate RandomForest grid search results summary."""
    input:
        expand("results/{enc}/cv/best_params.json", enc=config["encodings"]),
        expand("results/{enc}/cv/grid_report.csv", enc=config["encodings"]),
        expand("results/{enc}/cv/metrics.json", enc=config["encodings"])
    output:
        table_html="results/visualizations/rf_grid_search_table.html",
        table_png="results/visualizations/rf_grid_search_table.png",
        summary_csv="results/visualizations/rf_grid_search_summary.csv",
        cv_summary_html="results/visualizations/rf_cv_performance_summary.html",
        cv_summary_png="results/visualizations/rf_cv_performance_summary.png"
    run:
        import subprocess
        import os
        
        os.makedirs("results/visualizations", exist_ok=True)
        
        cmd = [
            "python", "scripts/visualization/rf_grid_search_summary.py",
            "--results-dir", "results",
            "--output-dir", "results/visualizations"
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print("STDOUT:", result.stdout)
            print("STDERR:", result.stderr)
            raise RuntimeError(f"RF grid search summary failed: {result.stderr}")
        else:
            print(result.stdout)


rule visualize_cv_performance:
    """Generate cross-validation performance heatmap."""
    input:
        expand("results/{enc}/cv/metrics.json", enc=config["encodings"])
    output:
        heatmap_html="results/visualizations/cv_performance_heatmap.html",
        heatmap_png="results/visualizations/cv_performance_heatmap.png",
        bars_html="results/visualizations/cv_performance_bars.html",
        bars_png="results/visualizations/cv_performance_bars.png",
        ranking_csv="results/visualizations/cv_performance_ranking.csv"
    run:
        import subprocess
        import os
        
        os.makedirs("results/visualizations", exist_ok=True)
        
        cmd = [
            "python", "scripts/visualization/cv_performance_heatmap.py",
            "--results-dir", "results",
            "--output-dir", "results/visualizations"
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print("STDOUT:", result.stdout)
            print("STDERR:", result.stderr)
            raise RuntimeError(f"CV performance heatmap failed: {result.stderr}")
        else:
            print(result.stdout)


rule visualize_all:
    """Generate all visualizations."""
    input:
        "results/visualizations/encoding_mean_performance_heatmap.html",
        "results/visualizations/encoding_mean_performance_heatmap.png",
        "results/visualizations/encoding_mean_performance_bars.html",
        "results/visualizations/encoding_mean_performance_bars.png",
        "results/visualizations/encoding_rank_mean_performance.csv",
        "results/visualizations/strategy_heatmaps.done",
        "results/visualizations/rf_grid_search_table.html",
        "results/visualizations/rf_cv_performance_summary.html",
        "results/visualizations/cv_performance_heatmap.html",
        "results/visualizations/cv_performance_bars.html"
    output:
        "results/visualizations/all_visualizations.done"
    run:
        import os
        
        # List all generated visualization files
        viz_dir = "results/visualizations"
        if os.path.exists(viz_dir):
            files = [f for f in os.listdir(viz_dir) if f.endswith(('.png', '.csv'))]
            print(f"Generated {len(files)} visualization files:")
            for f in sorted(files):
                print(f"  - {f}")
        
        with open(output[0], "w") as f:
            f.write("All visualizations generated successfully\n")


rule complete_analysis:
    """Run complete analysis including visualizations."""
    input:
        "results/aggregate/summary.csv",
        "results/visualizations/all_visualizations.done"
    output:
        "results/analysis_complete.done"
    run:
        print("="*60)
        print("COMPLETE ANALYSIS FINISHED!")
        print("="*60)
        print("Results available in:")
        print("  - results/aggregate/summary.csv")
        print("  - results/visualizations/")
        print("="*60)
        
        with open(output[0], "w") as f:
            f.write("Complete analysis with visualizations finished successfully\n")

