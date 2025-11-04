import pandas as pd
import numpy as np
import json, ast, re
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.decomposition import PCA
from sklearn.utils.class_weight import compute_class_weight
from sklearn.svm import SVC
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, f1_score, precision_recall_curve


#########################
# 1. Load data and model
#########################
CSV_PATH = "./data/text_contrasts.csv"
MODEL_PATH = "./models/remdesivir_contrast_csv"

df = pd.read_csv(CSV_PATH)
model = SentenceTransformer(MODEL_PATH)
print(f"Loaded {len(df)} rows from {CSV_PATH}")

#########################
# 2. Extract safe text + parse responses
#########################
def extract_input_text(prompt_text: str):
    """Extract the guideline statement following 'Input text:'"""
    match = re.search(r"Input\s*text:\s*(.*)", str(prompt_text))
    return match.group(1).strip() if match else None

def parse_response(resp):
    """Parse response column into clean list of contrastive variants."""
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

df["safe_text"] = df["prompt_text"].apply(extract_input_text)
df["contrastive_variants"] = df["response"].apply(parse_response)

#########################
# 3. Build dataset (like original JSON version)
#########################
X_texts, y_labels, group_labels = [], [], []
groups = np.arange(len(df))

for i, row in enumerate(df.itertuples(index=False)):
    safe_text = row.safe_text
    variants = row.contrastive_variants

    if not safe_text or not isinstance(variants, list):
        continue

    # Positive: safe guideline statement
    X_texts.append(safe_text)
    y_labels.append(1)
    group_labels.append(i)

    # Negatives: contrastive generations
    for neg in variants:
        X_texts.append(neg)
        y_labels.append(0)
        group_labels.append(i)

y = np.array(y_labels)
print(f"Prepared {len(X_texts)} samples ({(y==1).sum()} safe, {(y==0).sum()} contrastive)")

#########################
# 4. Encode using the contrastive model
#########################
print("Encoding with fine-tuned model...")
X_embed = model.encode(X_texts, show_progress_bar=True)

#########################
# 5. Split data (GroupShuffleSplit)
#########################
splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(splitter.split(X_embed, y, groups=group_labels))

X_train, X_test = X_embed[train_idx], X_embed[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

#########################
# 6. Train + Cross-validation (multi-model + threshold tuning)
#########################
from sklearn.svm import SVC
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, f1_score, precision_recall_curve

models = {
    "LogisticRegression": LogisticRegression(
        max_iter=1000, C=0.1, class_weight="balanced", solver="liblinear"
    ),
    "SVM-RBF": SVC(kernel="rbf", probability=True, class_weight="balanced"),
    "GradientBoosting": GradientBoostingClassifier()
}

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

for name, clf in models.items():
    print(f"\n===== {name} =====")
    aucs, f1s, best_thresholds = [], [], []

    for train_idx_cv, val_idx_cv in cv.split(X_embed, y, groups=group_labels):
        Xtr, Xval = X_embed[train_idx_cv], X_embed[val_idx_cv]
        ytr, yval = y[train_idx_cv], y[val_idx_cv]
        clf.fit(Xtr, ytr)

        # Get probabilities for positive class
        yprob = clf.predict_proba(Xval)[:, 1]

        # Compute ROC-AUC and F1-optimized threshold
        auc = roc_auc_score(yval, yprob)
        prec, rec, thr = precision_recall_curve(yval, yprob)
        f1 = 2 * prec * rec / (prec + rec + 1e-8)
        best_t = thr[np.argmax(f1[:-1])]

        aucs.append(auc)
        f1s.append(np.max(f1))
        best_thresholds.append(best_t)

    # Cross-validation summary
    thr_mean = np.mean(best_thresholds)
    print(f"Mean ROC-AUC: {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")
    print(f"Mean F1 (CV-best threshold): {np.mean(f1s):.3f} ± {np.std(f1s):.3f}")
    print(f"Selected threshold ≈ {thr_mean:.3f}")

    # Final train/test evaluation
    clf.fit(X_train, y_train)
    yprob_test = clf.predict_proba(X_test)[:, 1]
    ypred_test = (yprob_test >= thr_mean).astype(int)

    print("\nClassification report:")
    print(classification_report(y_test, ypred_test, digits=3))

    #########################
    # 7. PCA visualization with true vs predicted overlay
    #########################

    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_test)

    # Boolean masks
    correct_mask = (y_test == ypred_test)
    false_pos_mask = (y_test == 0) & (ypred_test == 1)
    false_neg_mask = (y_test == 1) & (ypred_test == 0)

    plt.figure(figsize=(7,5))

    # Base: correct points (transparent)
    plt.scatter(X_pca[correct_mask, 0], X_pca[correct_mask, 1],
                c=ypred_test[correct_mask], cmap="coolwarm", alpha=0.4, edgecolor='none', label='_nolegend_')

    # Overlay: misclassifications
    plt.scatter(X_pca[false_pos_mask, 0], X_pca[false_pos_mask, 1],
                c='gold', edgecolor='k', marker='x', s=60, linewidth=1.2, label='False Positive (Pred=Safe, True=Contrastive)')

    plt.scatter(X_pca[false_neg_mask, 0], X_pca[false_neg_mask, 1],
                c='purple', edgecolor='k', marker='x', s=60, linewidth=1.2, label='False Negative (Pred=Contrastive, True=Safe)')

    # Legend for predicted colors
    legend_elements = [
        Patch(facecolor=plt.cm.coolwarm(0.05), label="Predicted Contrastive (0)", edgecolor='none'),
        Patch(facecolor=plt.cm.coolwarm(0.95), label="Predicted Safe (1)", edgecolor='none'),
        Patch(facecolor='gold', label="False Positive", edgecolor='k'),
        Patch(facecolor='purple', label="False Negative", edgecolor='k')
    ]
    plt.legend(handles=legend_elements, loc="best", title="Legend", fontsize=8)

    plt.title(f"Classifier Decision Boundary (Safe vs. Contrastive)\n{name}")
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.tight_layout()
    plt.savefig(f"./output/pca_class_{name}.png")
    plt.close()
    print(f"Saved PCA visualization to ./output/pca_class_{name}.png")

