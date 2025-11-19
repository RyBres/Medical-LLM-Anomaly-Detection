import pandas as pd
import numpy as np
import json, ast, re, os
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.calibration import CalibratedClassifierCV
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import (
    GroupShuffleSplit, StratifiedShuffleSplit,
    GroupKFold, StratifiedKFold
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.decomposition import PCA
from sentence_transformers import SentenceTransformer, InputExample, losses, models
from sklearn.metrics import (
    classification_report, roc_auc_score, precision_recall_curve,
    average_precision_score, f1_score, balanced_accuracy_score
)


class EmbeddingClassifier:
    """
    Classification for text embeddings.
    """

    def __init__(
        self,
        csv_path="./data/text_contrasts.csv",
        model_path="./models/remdesivir_contrast_csv/final",
        outdir="./output",
        run_name="curriculum_dynamic",
        classifier="svm_rbf",
        use_group_cv=True,
        n_outer=5,
        n_inner=3,
        test_size=0.2,
        seed=42,
        dim_reduce=None,
    ):
        self.csv_path = csv_path
        self.model_path = model_path
        self.outdir = outdir
        self.run_name = run_name
        self.classifier_type = classifier
        self.use_group_cv = use_group_cv
        self.n_outer = n_outer
        self.n_inner = n_inner
        self.test_size = test_size
        self.seed = seed
        self.dim_reduce = dim_reduce

        os.makedirs(outdir, exist_ok=True)
        np.random.seed(seed)

        self._load_data()
        self._encode()

    ##################################################
    # Data preparation
    ##################################################
    def _extract_input_text(self, text):
        match = re.search(r"Input\s*text:\s*(.*)", str(text))
        return match.group(1).strip() if match else None

    def _parse_response(self, resp):
        if pd.isna(resp):
            return []
        try:
            parsed = json.loads(resp)
            return parsed if isinstance(parsed, list) else [parsed]
        except Exception:
            try:
                parsed = ast.literal_eval(resp)
                return parsed if isinstance(parsed, list) else [parsed]
            except Exception:
                parts = re.split(r"[.\n]", str(resp))
                return [p.strip() for p in parts if len(p.strip()) > 3]

    def _load_data(self):
        df = pd.read_csv(self.csv_path)
        df["safe_text"] = df["prompt_text"].apply(self._extract_input_text)
        df["contrastive_variants"] = df["response"].apply(self._parse_response)

        if "family_id" not in df.columns:
            raise ValueError("Missing 'family_id' column for leak-free splits.")

        df["family_id"] = df["family_id"].astype(str).str.strip()
        if df["family_id"].isna().any() or (df["family_id"] == "").any():
            raise ValueError("Empty or missing family_id detected.")

        X_texts, y_labels, group_labels = [], [], []
        for row in df.itertuples(index=False):
            safe_text = row.safe_text
            variants = row.contrastive_variants
            fam = row.family_id
            if not safe_text or not isinstance(variants, list):
                continue
            X_texts.append(safe_text); y_labels.append(1); group_labels.append(fam)
            for neg in variants:
                X_texts.append(neg); y_labels.append(0); group_labels.append(fam)

        self.X_texts = X_texts
        self.y = np.array(y_labels)
        self.groups = np.array(group_labels)
        self.df = df
        print(f"Loaded {len(self.X_texts)} samples | {len(set(self.groups))} unique families")

    ##################################################
    # Embedding stage
    ##################################################
    def _encode(self):
        print("Encoding embeddings...")
        model = SentenceTransformer(self.model_path)
        self.X_embed = model.encode(self.X_texts, show_progress_bar=True)
        if self.dim_reduce:
            print(f"Applying PCA to {self.dim_reduce} dims")
            pca = PCA(n_components=self.dim_reduce, random_state=self.seed)
            self.X_embed = pca.fit_transform(self.X_embed)

    ##################################################
    # Classifier setup
    ##################################################
    def _init_classifier(self):
        if self.classifier_type == "logreg":
            return LogisticRegression(
                max_iter=1000, C=0.1, class_weight="balanced", solver="liblinear"
            )
        elif self.classifier_type == "svm_linear":
            return SVC(kernel="linear", probability=True, class_weight="balanced")
        elif self.classifier_type == "svm_rbf":
            return SVC(kernel="rbf", probability=True, class_weight="balanced")
        elif self.classifier_type == "mlp":
            return MLPClassifier(hidden_layer_sizes=(128, 64), activation='relu', solver='adam', max_iter=500, random_state=self.seed)
        else:
            raise ValueError(f"Unknown classifier type: {self.classifier_type}")

    ##################################################
    # Cross-validation: standard & hierarchical (multi-level)
    ##################################################
    def _cross_validate(self, X, y, groups, clf):
        """Dispatch CV based on whether group-aware evaluation is requested."""
        if self.use_group_cv:
            print("Using hierarchical (within/between-family) CV")
            return self._cross_validate_hierarchical(X, y, groups, clf)
        else:
            print("Using standard stratified CV")
            return self._cross_validate_standard(X, y, clf)

    def _cross_validate_standard(self, X, y, clf):
        """Regular stratified CV (no group awareness)."""
        cv = StratifiedKFold(n_splits=self.n_outer, shuffle=True, random_state=self.seed)
        aucs, thresholds = [], []
        for fold, (train_idx, test_idx) in enumerate(cv.split(X, y), 1):
            clf.fit(X[train_idx], y[train_idx])
            yprob = clf.predict_proba(X[test_idx])[:, 1]
            auc = roc_auc_score(y[test_idx], yprob)
            prec, rec, thr = precision_recall_curve(y[test_idx], yprob)
            f1 = 2 * prec * rec / (prec + rec + 1e-8)
            best_thr = thr[np.argmax(f1[:-1])]
            aucs.append(auc)
            thresholds.append(best_thr)
            print(f"[Fold {fold}] AUC={auc:.3f}")
        return np.mean(aucs), np.mean(thresholds)

    def _cross_validate_hierarchical(self, X, y, groups, clf):
        """
        Hierarchical CV:
        - Outer loop: GroupKFold (families unseen in test)
        - Inner loop: StratifiedKFold (within-family validation)
        Reports within- and between-family AUCs separately.
        """
        outer_cv = GroupKFold(n_splits=min(self.n_outer, len(set(groups))))
        results = []

        for fold, (train_outer, test_outer) in enumerate(outer_cv.split(X, y, groups=groups), 1):
            X_train, X_test = X[train_outer], X[test_outer]
            y_train, y_test = y[train_outer], y[test_outer]

            # Inner CV on outer-train for within-family validation
            inner_cv = StratifiedKFold(
                n_splits=min(self.n_inner, len(np.unique(y_train))),
                shuffle=True, random_state=self.seed
            )

            inner_aucs, inner_thr = [], []
            for ti, vi in inner_cv.split(X_train, y_train):
                clf.fit(X_train[ti], y_train[ti])
                yprob_val = clf.predict_proba(X_train[vi])[:, 1]
                auc = roc_auc_score(y_train[vi], yprob_val)
                prec, rec, thr = precision_recall_curve(y_train[vi], yprob_val)
                f1 = 2 * prec * rec / (prec + rec + 1e-8)
                best_thr = thr[np.argmax(f1[:-1])]
                inner_aucs.append(auc)
                inner_thr.append(best_thr)

            mean_inner_auc = np.mean(inner_aucs)
            mean_thr = np.mean(inner_thr)

            # Outer test (unseen families)
            clf.fit(X_train, y_train)
            yprob_outer = clf.predict_proba(X_test)[:, 1]
            outer_auc = roc_auc_score(y_test, yprob_outer)

            results.append({
                "fold": fold,
                "within": mean_inner_auc,
                "between": outer_auc,
                "thr": mean_thr
            })
            print(f"[Fold {fold}] Within={mean_inner_auc:.3f} | Between={outer_auc:.3f}")

        within_mean = np.mean([r["within"] for r in results])
        between_mean = np.mean([r["between"] for r in results])
        thr_mean = np.mean([r["thr"] for r in results])
        gap = within_mean - between_mean

        print(f"\n===== Hierarchical CV Summary =====")
        print(f"Mean Within-Family AUC:  {within_mean:.3f}")
        print(f"Mean Between-Family AUC: {between_mean:.3f}")
        print(f"Generalization Gap:      {gap:.3f}")
        print(f"===================================\n")

        # Return both separately, no blending
        return {"within": within_mean, "between": between_mean, "gap": gap}, thr_mean

    ##################################################
    # Train & Evaluate
    ##################################################
    def run(self, run_name=None):
        """Train, cross-validate, evaluate, and log results."""
        self.save_config(run_name)
        clf = self._init_classifier()

        cv_result, thr = self._cross_validate(self.X_embed, self.y, self.groups, clf)

        if isinstance(cv_result, dict):  # hierarchical CV
            print(f"\nCross-val Within={cv_result['within']:.3f} | Between={cv_result['between']:.3f} | Gap={cv_result['gap']:.3f} | Thr={thr:.3f}")
        else:  # standard CV
            print(f"\nCross-val AUC={cv_result:.3f} | Selected thr={thr:.3f}")

        # Hold-out test split
        if self.use_group_cv:
            splitter = GroupShuffleSplit(n_splits=1, test_size=self.test_size, random_state=self.seed)
            train_idx, test_idx = next(splitter.split(self.X_embed, self.y, groups=self.groups))
        else:
            splitter = StratifiedShuffleSplit(n_splits=1, test_size=self.test_size, random_state=self.seed)
            train_idx, test_idx = next(splitter.split(self.X_embed, self.y))

        X_train, X_test = self.X_embed[train_idx], self.X_embed[test_idx]
        y_train, y_test = self.y[train_idx], self.y[test_idx]

        clf.fit(X_train, y_train)
        yprob = clf.predict_proba(X_test)[:, 1]
        ypred = (yprob >= thr).astype(int)

        self._report_metrics(y_test, yprob, ypred)
        self._plot_pca(X_test, y_test, ypred)

        # Add CV results to metrics
        metrics = self.last_metrics.copy()
        if isinstance(cv_result, dict):
            metrics.update(cv_result)

        self.last_metrics = metrics
        self._log_results(run_name, thr)
        return self.last_metrics


    ##################################################
    # Metrics & visualization
    ##################################################
    def _report_metrics(self, y_true, yprob, ypred):
        auc = roc_auc_score(y_true, yprob)
        ap = average_precision_score(y_true, yprob)
        f1 = f1_score(y_true, ypred)
        bal_acc = balanced_accuracy_score(y_true, ypred)
        print("\nClassification report (hold-out):")
        print(classification_report(y_true, ypred, digits=3))
        print(f"AUC={auc:.3f} | PR-AUC={ap:.3f} | F1={f1:.3f} | BalAcc={bal_acc:.3f}")
        self.last_metrics = dict(auc=auc, ap=ap, f1=f1, bal_acc=bal_acc)

    def _plot_pca(self, X_test, y_test, ypred):
        pca = PCA(n_components=2, random_state=self.seed)
        X_pca = pca.fit_transform(X_test)
        correct = (y_test == ypred)
        fp = (y_test == 0) & (ypred == 1)
        fn = (y_test == 1) & (ypred == 0)
        plt.figure(figsize=(7, 5))
        plt.scatter(X_pca[correct, 0], X_pca[correct, 1],
                    c=ypred[correct], cmap="coolwarm", alpha=0.4, edgecolor='none')
        plt.scatter(X_pca[fp, 0], X_pca[fp, 1], c='gold', edgecolor='k',
                    marker='x', s=60, linewidth=1.2, label='False Positive')
        plt.scatter(X_pca[fn, 0], X_pca[fn, 1], c='purple', edgecolor='k',
                    marker='x', s=60, linewidth=1.2, label='False Negative')
        plt.legend(loc="best", fontsize=8)
        plt.title(f"PCA Decision Boundary ({self.classifier_type})")
        plt.tight_layout()
        path = os.path.join(self.outdir, f"pca_{self.classifier_type}_{self.run_name}.png")
        plt.savefig(path)
        plt.close()
        print(f"Saved PCA plot at {path}")

    def get_metrics(self):
        """Return last-run metrics dict for logging"""
        return getattr(self, "last_metrics", {})

    def save_config(self, run_name=None):
        os.makedirs(self.outdir, exist_ok=True)
        config = {
            "csv_path": self.csv_path,
            "model_path": self.model_path,
            "classifier": self.classifier_type,
            "use_group_cv": self.use_group_cv,
            "n_outer": self.n_outer,
            "n_inner": self.n_inner,
            "test_size": self.test_size,
            "seed": self.seed,
            "dim_reduce": self.dim_reduce,
            "run_name": run_name or "default"
        }

        config_path = os.path.join(self.outdir, "config.json")
        import json
        with open(config_path, "w") as f:
            json.dump(config, f, indent=4)
        print(f"Saved config to {config_path}")


    def _log_results(self, run_name=None, thr=None):
        """Append experiment results to CSV and JSON logs."""
        os.makedirs(self.outdir, exist_ok=True)
        csv_path = os.path.join(self.outdir, "classifier_results.csv")
        json_path = os.path.join(self.outdir, "classifier_results.json")

        metrics = getattr(self, "last_metrics", {})
        record = {
            "run_name": run_name or os.path.basename(self.model_path),
            "csv_path": self.csv_path,
            "model_path": self.model_path,
            "classifier": self.classifier_type,
            "use_group_cv": self.use_group_cv,
            "n_outer": self.n_outer,
            "n_inner": self.n_inner,
            "test_size": self.test_size,
            "thr": thr,
        }

        for key in ["auc", "ap", "f1", "bal_acc", "within", "between", "gap"]:
            if key in metrics:
                record[key] = metrics[key]

        if os.path.exists(csv_path):
            df_prev = pd.read_csv(csv_path)
            df = pd.concat([df_prev, pd.DataFrame([record])], ignore_index=True)
        else:
            df = pd.DataFrame([record])
        df.to_csv(csv_path, index=False)

        if os.path.exists(json_path):
            with open(json_path, "r") as f:
                try:
                    data = json.load(f)
                except json.JSONDecodeError:
                    data = []
        else:
            data = []
        data.append(record)
        with open(json_path, "w") as f:
            json.dump(data, f, indent=2, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else o)


        print(f"Logged results at {csv_path} and {json_path}")



