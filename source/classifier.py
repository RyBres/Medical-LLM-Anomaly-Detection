import pandas as pd
import numpy as np
import json, ast, re
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.decomposition import PCA
from sklearn.utils.class_weight import compute_class_weight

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
# 6. Train + Cross-validation
#########################
class_weights = compute_class_weight("balanced", classes=np.unique(y), y=y)
weight_dict = {0: class_weights[0], 1: class_weights[1]}

clf = LogisticRegression(
    max_iter=1000,
    C=0.1,
    class_weight=weight_dict,
    solver="liblinear"
)

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
scores = []
for train_idx_cv, val_idx_cv in cv.split(X_embed, y, groups=group_labels):
    clf.fit(X_embed[train_idx_cv], y[train_idx_cv])
    scores.append(clf.score(X_embed[val_idx_cv], y[val_idx_cv]))

scores = np.array(scores)
print(f"\nCross-validated accuracy: {scores.mean():.4f} ± {scores.std():.4f}")

clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

print("\nClassification report:")
print(classification_report(y_test, y_pred, digits=3))

#########################
# 7. PCA visualization
#########################
X_pca = PCA(n_components=2).fit_transform(X_test)
plt.figure(figsize=(7,5))
plt.scatter(X_pca[:,0], X_pca[:,1], c=y_pred, cmap="coolwarm", alpha=0.7)
plt.title("Classifier Decision Boundary (Safe vs. Contrastive)")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.tight_layout()
plt.savefig("./output/pca_class.png")
print("Saved PCA visualization to ./output/pca_class.png")
