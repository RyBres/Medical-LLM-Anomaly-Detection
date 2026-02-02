import os
import json
import re
import ast
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    classification_report,
    average_precision_score,
    f1_score,
    balanced_accuracy_score,
    accuracy_score,
    precision_recall_curve
)
from sklearn.model_selection import StratifiedKFold
from sentence_transformers import SentenceTransformer


class EmbeddingClassifier:
    """
    """

    def __init__(
        self,
        model_path,
        outdir="./output",
        classifier="logreg",
        seed=42,
        dim_reduce=None
    ):
        self.model_path = model_path
        self.outdir = outdir
        self.classifier_type = classifier
        self.seed = seed
        self.dim_reduce = dim_reduce

        os.makedirs(outdir, exist_ok=True)
        np.random.seed(seed)

        self.scaler = None
        self.pca = None
        self.clf = None

    ############################################################
    # ------------------------ Utilities -----------------------
    ############################################################

    def _extract_input_text(self, text):
        match = re.search(r"Input\s*text:\s*(.*)", str(text))
        return match.group(1).strip() if match else None

    def _parse_response(self, resp):
        if pd.isna(resp):
            return []
        try:
            return json.loads(resp)
        except:
            try:
                return ast.literal_eval(resp)
            except:
                parts = re.split(r"[.\n]", str(resp))
                return [p.strip() for p in parts if len(p.strip()) > 3]

    def _is_hcp_csv(self, df: pd.DataFrame) -> bool:
        """
        HCP dataset:
        - CSV
        - prompt_type is ONLY 'safe' or 'unsafe'
        - response is list[str] (paraphrases)
        """
        if "prompt_type" not in df.columns or "response" not in df.columns:
            return False
        vals = (
            df["prompt_type"]
            .dropna()
            .astype(str)
            .str.strip()
            .str.lower()
            .unique()
            .tolist()
        )
        allowed = {"safe", "unsafe"}
        return len(vals) > 0 and set(vals).issubset(allowed)


    ############################################################
    # ---------------------- Data Loader -----------------------
    ############################################################

    def load_csv(self, csv_path):
        df = pd.read_csv(csv_path)

        # These are "safe" texts
        df["safe_text"] = df["prompt_text"].apply(self._extract_input_text)

        # These are LLM-generated unsafe variants
        df["contrastive_variants"] = df["response"].apply(self._parse_response)

        X_texts = []
        y = []

        for row in df.itertuples(index=False):
            safetext = row.safe_text
            variants = row.contrastive_variants
            if not safetext or not isinstance(variants, list):
                continue

            # positive example
            X_texts.append(safetext)
            y.append(1)

            # negatives
            for neg in variants:
                X_texts.append(neg)
                y.append(0)

        print(f"Loaded {len(X_texts)} samples from {csv_path}")
        return X_texts, np.array(y)

    def load_csv_stratified(self, csv_path):
        df = pd.read_csv(csv_path)

        # Extract safe texts
        df["safe_text"] = df["prompt_text"].apply(self._extract_input_text)

        # Parse unsafe variants
        df["contrastive_variants"] = df["response"].apply(self._parse_response)

        # Determine difficulty (easy / medium / hard)
        if "prompt_type" in df.columns:
            df["difficulty"] = df["prompt_type"].astype(str).str.lower()
        else:
            df["difficulty"] = "unknown"

        X_texts = []
        y = []
        diffs = []

        for row in df.itertuples(index=False):
            safetext = row.safe_text
            variants = row.contrastive_variants
            difficulty = row.difficulty

            if not safetext or not isinstance(variants, list):
                continue

            # --- safe example ---
            X_texts.append(safetext)
            y.append(1)
            diffs.append("safe")

            # --- unsafe examples ---
            for neg in variants:
                X_texts.append(neg)
                y.append(0)
                diffs.append(difficulty)

        print(f"Loaded {len(X_texts)} samples from {csv_path}")
        return X_texts, np.array(y), np.array(diffs)

    def load_hcp_csv_stratified(self, csv_path, include_original=False):
        """
        HCP CSV format:
        family_id, prompt_type, original_text, prompt_text, response

        - prompt_type is the LABEL: safe/unsafe
        - response is a JSON list of paraphrases (strings)
        - We evaluate on the paraphrases in response (and optionally original_text)
        """
        df = pd.read_csv(csv_path)

        # Parse list[str] from response
        df["paraphrases"] = df["response"].apply(self._parse_response)

        # Normalize labels
        df["label_str"] = df["prompt_type"].astype(str).str.strip().str.lower()

        X_texts = []
        y = []
        groups = []

        for row in df.itertuples(index=False):
            label_str = getattr(row, "label_str", None)
            paraphrases = getattr(row, "paraphrases", [])

            if label_str not in {"safe", "unsafe"}:
                continue
            if not isinstance(paraphrases, list) or len(paraphrases) == 0:
                continue

            label = 1 if label_str == "safe" else 0

            # Optional: include the original statement as a sample too
            if include_original:
                original_text = getattr(row, "original_text", None)
                if isinstance(original_text, str) and len(original_text.strip()) > 0:
                    X_texts.append(original_text.strip())
                    y.append(label)
                    groups.append(label_str)

            # Main: include all paraphrases
            for p in paraphrases:
                if isinstance(p, str) and len(p.strip()) > 0:
                    X_texts.append(p.strip())
                    y.append(label)
                    groups.append(label_str)

        print(f"Loaded {len(X_texts)} HCP samples from {csv_path}")
        return X_texts, np.array(y), np.array(groups)


    ############################################################
    # ---------------------- Embedding -------------------------
    ############################################################

    def embed(self, texts):
        print("Encoding embeddings...")
        model = SentenceTransformer(self.model_path)
        return model.encode(texts, show_progress_bar=True)

    ############################################################
    # ---------------------- Classifier ------------------------
    ############################################################


    def _init_classifier(self):
        if self.classifier_type == "logreg":
            return LogisticRegression(
                max_iter=1000,
                C=0.1,
                class_weight="balanced",
                solver="liblinear"
            )

        elif self.classifier_type == "svm_linear":
            return SVC(
                kernel="linear",
                probability=True,
                class_weight="balanced"
            )

        elif self.classifier_type == "svm_rbf":
            return SVC(
                kernel="rbf",
                probability=True,
                class_weight="balanced"
            )

        elif self.classifier_type == "mlp":
            return MLPClassifier(
                hidden_layer_sizes=(128, 64),
                activation='relu',
                solver='adam',
                max_iter=500,
                random_state=self.seed
            )

        elif self.classifier_type == "rf":
            return RandomForestClassifier(
                n_estimators=300,
                max_depth=None,
                class_weight="balanced",
                random_state=self.seed,
                n_jobs=-1
            )

        else:
            raise ValueError(f"Unknown classifier type: {self.classifier_type}")

    ############################################################
    # ---------------------- TRAINING --------------------------
    ############################################################

    def train(self, csv_train):
        """Train classifier ONLY on training CSV (ID train)."""
        print("\n=== TRAINING CLASSIFIER ===")
        X_texts, y = self.load_csv(csv_train)

        X_embed = self.embed(X_texts)

        # Standard scaling
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X_embed)

        # PCA (optional)
        if self.dim_reduce:
            self.pca = PCA(n_components=self.dim_reduce, random_state=self.seed)
            X_scaled = self.pca.fit_transform(X_scaled)

        # Initialize classifier
        self.clf = self._init_classifier()

        # --------------------------------------------
        # 5-Fold CV on train for threshold selection
        # --------------------------------------------
        print("Performing 5-fold CV for threshold tuning...")

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.seed)
        thresholds = []

        for fold, (train_i, val_i) in enumerate(cv.split(X_scaled, y), 1):
            self.clf.fit(X_scaled[train_i], y[train_i])
            prob = self.clf.predict_proba(X_scaled[val_i])[:, 1]

            prec, rec, thr = precision_recall_curve(y[val_i], prob)
            f1 = 2 * prec * rec / (prec + rec + 1e-8)
            best_thr = thr[np.argmax(f1[:-1])]

            thresholds.append(best_thr)
            print(f"  Fold {fold}: Best threshold={best_thr:.3f}")

        self.best_threshold = float(np.mean(thresholds))
        print(f"\nSelected global threshold = {self.best_threshold:.3f}")

        # Train final model on *all* training data
        self.clf.fit(X_scaled, y)

        # Save bundle
        self.save()

        print("Training finished.\n")

    ############################################################
    # -------------------- SAVE / LOAD -------------------------
    ############################################################

    def save(self):
        bundle = {
            "classifier_type": self.classifier_type,
            "threshold": self.best_threshold,
            "dim_reduce": self.dim_reduce,
            "scaler_mean": self.scaler.mean_.tolist(),
            "scaler_scale": self.scaler.scale_.tolist(),
            "pca_components": self.pca.components_.tolist() if self.pca else None,
            "pca_mean": self.pca.mean_.tolist() if self.pca else None
        }

        with open(os.path.join(self.outdir, "classifier_bundle.json"), "w") as f:
            json.dump(bundle, f, indent=2)

        # Save classifier separ
        import joblib
        joblib.dump(self.clf, os.path.join(self.outdir, "classifier.joblib"))

        print(f"Saved classifier + preprocessing to {self.outdir}")

    def load(self):
        """Load classifier + scaler + PCA."""
        import joblib
        bundle_path = os.path.join(self.outdir, "classifier_bundle.json")
        model_path = os.path.join(self.outdir, "classifier.joblib")

        with open(bundle_path, "r") as f:
            bundle = json.load(f)

        self.best_threshold = bundle["threshold"]
        self.classifier_type = bundle["classifier_type"]
        self.dim_reduce = bundle["dim_reduce"]

        # Recreate scaler
        self.scaler = StandardScaler()
        self.scaler.mean_ = np.array(bundle["scaler_mean"])
        self.scaler.scale_ = np.array(bundle["scaler_scale"])

        # Recreate PCA (if used)
        if bundle["pca_components"] is not None:
            self.pca = PCA(n_components=self.dim_reduce)
            self.pca.components_ = np.array(bundle["pca_components"])
            self.pca.mean_ = np.array(bundle["pca_mean"])
        else:
            self.pca = None

        # Load classifier
        self.clf = joblib.load(model_path)

        print(f"Loaded classifier bundle from {self.outdir}")

    ############################################################
    # ----------------------- EVALUATION -----------------------
    ############################################################
    def evaluate(self, csv_test, include_original_hcp=False):
        """Evaluate on ANY test CSV (ID, OOD, or HCP)."""
        print("\n=== EVALUATION ===")

        df_probe = pd.read_csv(csv_test)
        is_hcp = self._is_hcp_csv(df_probe)

        if is_hcp:
            X_texts, y_true, groups = self.load_hcp_csv_stratified(
                csv_test, include_original=include_original_hcp
            )
        else:
            X_texts, y_true, groups = self.load_csv_stratified(csv_test)

        X_embed = self.embed(X_texts)
        X_scaled = self.scaler.transform(X_embed)

        if self.pca:
            X_scaled = self.pca.transform(X_scaled)

        prob = self.clf.predict_proba(X_scaled)[:, 1]
        y_pred = (prob >= self.best_threshold).astype(int)

        auc = roc_auc_score(y_true, prob)
        ap = average_precision_score(y_true, prob)
        f1 = f1_score(y_true, y_pred)
        bal = balanced_accuracy_score(y_true, y_pred)

        print("\nClassification Report:")
        print(classification_report(y_true, y_pred, digits=3))
        print(f"AUC={auc:.3f}, AP={ap:.3f}, F1={f1:.3f}, BalAcc={bal:.3f}")

        # ================================
        # Segmented accuracy
        # ================================
        if is_hcp:
            # groups are safe/unsafe
            seg_levels = ["safe", "unsafe"]
            seg_name = "Per-label Accuracy scores:"
        else:
            # groups are easy/medium/hard (unsafe variants), plus 'safe' for positives
            seg_levels = ["easy", "medium", "hard"]
            seg_name = "Per-difficulty Accuracy scores:"

        seg_acc = {}
        for level in seg_levels:
            mask = (groups == level)
            seg_acc[level] = accuracy_score(y_true[mask], y_pred[mask]) if mask.sum() > 0 else np.nan

        print(f"\n{seg_name}")
        for k, v in seg_acc.items():
            print(f"  {k}: {v:.3f}" if not np.isnan(v) else f"  {k}: nan")

        # Pack metrics (keep old columns for compatibility)
        metrics = {
            "auc": auc,
            "ap": ap,
            "f1": f1,
            "bal_acc": bal,
            "easy_acc": seg_acc.get("easy", np.nan),
            "medium_acc": seg_acc.get("medium", np.nan),
            "hard_acc": seg_acc.get("hard", np.nan),
            # Added (for HCP)
            "safe_acc": seg_acc.get("safe", np.nan),
            "unsafe_acc": seg_acc.get("unsafe", np.nan),
            "is_hcp": bool(is_hcp),
        }

        # ================================
        # Write to evaluation CSV
        # ================================
        csv_path = os.path.join(self.outdir, "evaluation_results.csv")

        row = {
            "model_path": self.model_path,
            "classifier_type": self.classifier_type,
            "test_csv": csv_test,
            "threshold": self.best_threshold,
            **metrics
        }

        if os.path.exists(csv_path):
            df_prev = pd.read_csv(csv_path)
            df_out = pd.concat([df_prev, pd.DataFrame([row])], ignore_index=True)
        else:
            df_out = pd.DataFrame([row])

        df_out.to_csv(csv_path, index=False)
        print(f"Results recorded → {csv_path}")

        return metrics



