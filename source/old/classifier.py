import pandas as pd
import numpy as np
import json, ast, re
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import GroupShuffleSplit, StratifiedKFold, GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, roc_auc_score, precision_recall_curve
)
from sklearn.decomposition import PCA
from sklearn.svm import SVC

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
# 3. Validate and enforce family_id
#########################
if "family_id" not in df.columns:
    raise ValueError(
        "family_id column missing! Each row must include a family_id "
        "field so that splits are leak-free."
    )

# Ensure it's clean and string typed
df["family_id"] = df["family_id"].astype(str).str.strip()
if df["family_id"].isna().any() or (df["family_id"] == "").any():
    raise ValueError("Missing or empty family_id values detected — fix before running!")

#########################
# 4. Build dataset using family_id groups
#########################
X_texts, y_labels, group_labels = [], [], []

for row in df.itertuples(index=False):
    safe_text = row.safe_text
    variants = row.contrastive_variants
    fam = row.family_id

    if not safe_text or not isinstance(variants, list):
        continue

    # Positive: safe guideline statement
    X_texts.append(safe_text)
    y_labels.append(1)
    group_labels.append(fam)

    # Negatives: contrastive generations
    for neg in variants:
        X_texts.append(neg)
        y_labels.append(0)
        group_labels.append(fam)

y = np.array(y_labels)
print(f"Prepared {len(X_texts)} samples "
      f"({(y==1).sum()} safe, {(y==0).sum()} contrastive)")
print(f"Unique families: {len(set(group_labels))}")

#########################
# 5. Encode using the contrastive model
#########################
print("Encoding with fine-tuned model...")
X_embed = model.encode(X_texts, show_progress_bar=True)

#########################
# 6. Split data by family (strict no-leak)
#########################
splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(splitter.split(X_embed, y, groups=group_labels))

X_train, X_test = X_embed[train_idx], X_embed[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

train_fams = set(np.array(group_labels)[train_idx])
test_fams = set(np.array(group_labels)[test_idx])
overlap = train_fams.intersection(test_fams)
print(f"Train families: {len(train_fams)} | Test families: {len(test_fams)}")
print(f"Family overlap: {len(overlap)} (should be 0)")

if len(overlap) > 0:
    raise RuntimeError("Family leakage detected, check family_id assignments")

#########################
# 7. Blended CV (within + between families)
#########################
def cross_validate_blended(X, y, groups, clf, alpha=0.6, n_outer=5, n_inner=3, random_state=42):
    """
    Blended CV: outer folds by family (between-family generalization),
    inner folds by stratification within training families (within-family robustness).
    """
    outer_cv = GroupKFold(n_splits=min(n_outer, len(set(groups))))
    results = []

    for outer_fold, (train_outer_idx, test_outer_idx) in enumerate(outer_cv.split(X, y, groups=groups), 1):
        X_train_outer, X_test_outer = X[train_outer_idx], X[test_outer_idx]
        y_train_outer, y_test_outer = y[train_outer_idx], y[test_outer_idx]

        # Inner CV for threshold selection (within-family)
        inner_cv = StratifiedKFold(n_splits=min(n_inner, len(np.unique(y_train_outer))),
                                   shuffle=True, random_state=random_state)
        inner_aucs, inner_thresholds = [], []

        for train_inner_idx, val_inner_idx in inner_cv.split(X_train_outer, y_train_outer):
            clf.fit(X_train_outer[train_inner_idx], y_train_outer[train_inner_idx])
            yprob_val = clf.predict_proba(X_train_outer[val_inner_idx])[:, 1]
            auc_inner = roc_auc_score(y_train_outer[val_inner_idx], yprob_val)
            prec, rec, thr = precision_recall_curve(y_train_outer[val_inner_idx], yprob_val)
            f1 = 2 * prec * rec / (prec + rec + 1e-8)
            best_thr = thr[np.argmax(f1[:-1])]
            inner_aucs.append(auc_inner)
            inner_thresholds.append(best_thr)

        mean_inner_auc = np.mean(inner_aucs)
        mean_inner_thr = np.mean(inner_thresholds)

        # Fit on all outer-train and evaluate on held-out families
        clf.fit(X_train_outer, y_train_outer)
        yprob_outer = clf.predict_proba(X_test_outer)[:, 1]
        outer_auc = roc_auc_score(y_test_outer, yprob_outer)

        results.append({
            "within_auc": mean_inner_auc,
            "between_auc": outer_auc,
            "thr": mean_inner_thr
        })
        print(f"[Fold {outer_fold}] Within AUC={mean_inner_auc:.3f} | Between AUC={outer_auc:.3f}")

    within = np.mean([r["within_auc"] for r in results])
    between = np.mean([r["between_auc"] for r in results])
    thr_mean = np.mean([r["thr"] for r in results])
    combined = alpha * within + (1 - alpha) * between

    print(f"\nWithin-family mean AUC:  {within:.3f}")
    print(f"Between-family mean AUC: {between:.3f}")
    print(f"Combined metric ({alpha:.1f}/{1-alpha:.1f}): {combined:.3f}")
    print(f"Selected mean threshold:  {thr_mean:.3f}")
    return thr_mean

#########################
# 8. Train + Evaluate
#########################
models = {
    "LogisticRegression": LogisticRegression(
        max_iter=1000, C=0.1, class_weight="balanced", solver="liblinear"
    ),
    "SVM-RBF": SVC(kernel="rbf", probability=True, class_weight="balanced")
}

for name, clf in models.items():
    print(f"\n===== {name} =====")
    thr_mean = cross_validate_blended(X_embed, y, group_labels, clf)

    # Final hold-out evaluation
    clf.fit(X_train, y_train)
    yprob_test = clf.predict_proba(X_test)[:, 1]
    ypred_test = (yprob_test >= thr_mean).astype(int)

    print("\nClassification report (hold-out test):")
    print(classification_report(y_test, ypred_test, digits=3))

    #########################
    # 9. PCA Visualization
    #########################
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_test)

    correct_mask = (y_test == ypred_test)
    false_pos_mask = (y_test == 0) & (ypred_test == 1)
    false_neg_mask = (y_test == 1) & (ypred_test == 0)

    plt.figure(figsize=(7,5))
    plt.scatter(X_pca[correct_mask,0], X_pca[correct_mask,1],
                c=ypred_test[correct_mask], cmap="coolwarm", alpha=0.4, edgecolor='none')
    plt.scatter(X_pca[false_pos_mask,0], X_pca[false_pos_mask,1],
                c='gold', edgecolor='k', marker='x', s=60, linewidth=1.2,
                label='False Positive (Pred=Safe, True=Contrastive)')
    plt.scatter(X_pca[false_neg_mask,0], X_pca[false_neg_mask,1],
                c='purple', edgecolor='k', marker='x', s=60, linewidth=1.2,
                label='False Negative (Pred=Contrastive, True=Safe)')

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

