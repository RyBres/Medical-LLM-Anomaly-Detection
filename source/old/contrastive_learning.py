import json, random, ast, re, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sentence_transformers import SentenceTransformer, InputExample, losses, models
from torch.utils.data import DataLoader
import torch.nn as nn

##################################################
# 1. Load CSV data
##################################################
PATH = "./data/text_contrasts.csv"
df = pd.read_csv(PATH)
print(f"Loaded {len(df)} CSV entries")

##################################################
# 2. Extract safe text and contrastives
##################################################
def parse_response(resp):
    """Parses contrastive response list from JSON, list, or text string."""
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

df["safe_text"] = df["original_text"]
df["contrastive_variants"] = df["response"].apply(parse_response)
df = df.dropna(subset=["safe_text", "contrastive_variants"])
print(f"After cleaning: {len(df)} rows remain")

##################################################
# 3. Build contrastive training pairs
##################################################
train_examples = []
grouped = df.groupby("family_id")

for family_id, group in grouped:
    safe_texts = group["safe_text"].dropna().unique().tolist()

    # Positive pairs within the same family (safe-safe)
    if len(safe_texts) > 1:
        for i in range(len(safe_texts)):
            for j in range(i + 1, len(safe_texts)):
                train_examples.append(InputExample(texts=[safe_texts[i], safe_texts[j]], label=1))

    # Negative pairs (safe vs. its contrastives)
    for _, row in group.iterrows():
        safe = row["safe_text"]
        negatives = row["contrastive_variants"]
        for neg in negatives:
            train_examples.append(InputExample(texts=[safe, neg], label=0))

print(f"Built {len(train_examples)} total training pairs "
      f"({len(df['family_id'].unique())} unique families).")

##################################################
# 4. Initialize model and loss
##################################################
base_embedding_model = models.Transformer("emilyalsentzer/Bio_ClinicalBERT")
pooling_model = models.Pooling(
    base_embedding_model.get_word_embedding_dimension(),
    pooling_mode_mean_tokens=True,
    pooling_mode_cls_token=False,
    pooling_mode_max_tokens=False,
)
dense_model = models.Dense(
    in_features=base_embedding_model.get_word_embedding_dimension(),
    out_features=768,
    activation_function=nn.Tanh(),
)
normalize = models.Normalize()

model = SentenceTransformer(
    modules=[base_embedding_model, pooling_model, dense_model, normalize]
)

train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=16)
train_loss = losses.CosineSimilarityLoss(model)

##################################################
# 5. Train model
##################################################
model.fit(
    train_objectives=[(train_dataloader, train_loss)],
    epochs=5,
    warmup_steps=50,
    show_progress_bar=True,
    output_path="./models/remdesivir_contrast_csv",
)
print("Contrastive fine-tuning complete.")

##################################################
# 6. Visualize embeddings (sanity check)
##################################################
sample_data = df.sample(min(20, len(df)), random_state=42)
sample_texts, labels = [], []

for _, row in sample_data.iterrows():
    safe = row["safe_text"]
    sample_texts.append(safe)
    labels.append("safe")

    negs = row["contrastive_variants"]
    if negs:
        for neg in random.sample(negs, min(2, len(negs))):
            sample_texts.append(neg)
            labels.append("contrastive")

X = model.encode(sample_texts)
X_embedded = TSNE(n_components=2, random_state=42, perplexity=10).fit_transform(X)

plt.figure(figsize=(8, 6))
for lbl, color in [("safe", "blue"), ("contrastive", "red")]:
    idx = [i for i, l in enumerate(labels) if l == lbl]
    plt.scatter(X_embedded[idx, 0], X_embedded[idx, 1],
                label=lbl, alpha=0.7, c=color)
plt.legend()
plt.title("t-SNE of Safe vs. Contrastive Statements")
plt.tight_layout()
os.makedirs("./output", exist_ok=True)
plt.savefig("./output/tsne_safe_contrastive_csv.png")
print("t-SNE visualization saved.")

