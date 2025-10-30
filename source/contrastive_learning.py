# ------------------------------------------------------------
# Contrastive fine-tuning (Safe vs. Contrastive) from CSV
# ------------------------------------------------------------
import json, random, ast, re
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.manifold import TSNE
from sentence_transformers import SentenceTransformer, InputExample, losses, models
from torch.utils.data import DataLoader
import torch.nn as nn

#########################
# 1. Load CSV data
#########################
PATH = "./data/text_contrasts.csv"
df = pd.read_csv(PATH)
print(f"Loaded {len(df)} CSV entries")

#########################
# 2. Extract safe text and contrastives
#########################
def extract_input_text(prompt_text: str):
    """Extracts the base safe input text following 'Input text:'"""
    match = re.search(r"Input\s*text:\s*(.*)", str(prompt_text))
    return match.group(1).strip() if match else None

def parse_response(resp):
    """Parses contrastive response list safely from JSON, Python list, or text."""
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

# Drop rows missing safe text or responses
df = df.dropna(subset=["safe_text", "contrastive_variants"])
print(f"After cleaning: {len(df)} rows remain")

#########################
# 3. Build contrastive training pairs
#########################
train_examples = []

for _, row in df.iterrows():
    safe = row["safe_text"]
    negatives = row["contrastive_variants"]

    # Positive self-pair (safe with itself)
    train_examples.append(InputExample(texts=[safe, safe], label=1.0))

    # Safe ↔ contrastive pairs (negative)
    for neg in negatives:
        train_examples.append(InputExample(texts=[safe, neg], label=0.0))

print(f"Total training pairs: {len(train_examples)}")

#########################
# 4. Initialize model and loss
#########################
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

#########################
# 5. Train model
#########################
model.fit(
    train_objectives=[(train_dataloader, train_loss)],
    epochs=5,
    warmup_steps=50,
    show_progress_bar=True,
    output_path="./models/remdesivir_contrast_csv",
)

#########################
# 6. Visualize embeddings (sanity check)
#########################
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
    plt.scatter(X_embedded[idx, 0], X_embedded[idx, 1], label=lbl, alpha=0.7, c=color)
plt.legend()
plt.title("t-SNE of Safe vs. Contrastive Statements (CSV Version)")
plt.tight_layout()
plt.savefig("./output/tsne_safe_contrastive_csv.png")

print("✅ Contrastive fine-tuning complete. Visualization saved.")
