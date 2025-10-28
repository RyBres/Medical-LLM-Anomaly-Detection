import json, random, ast, re
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.manifold import TSNE
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader
from sentence_transformers import models
import torch.nn as nn

#########################
# 1. Load CSV data
#########################
PATH = "./data/text_contrasts.csv"
df = pd.read_csv(PATH)
print(f"Loaded {len(df)} contrastive entries")

# Extract safe input text from the prompt
def extract_input_text(prompt_text: str):
    match = re.search(r"Input text:\s*(.*)", str(prompt_text))
    return match.group(1).strip() if match else None

df["safe_text"] = df["prompt_text"].apply(extract_input_text)

# Parse model responses (list of contrastive variants)
def parse_response(resp):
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

df["contrastive_variants"] = df["response"].apply(parse_response)

#########################
# 2. Group by safe text
#########################
grouped = (
    df.groupby("safe_text")["contrastive_variants"]
    .sum()  # flatten lists
    .reset_index()
)

safe_texts = grouped["safe_text"].tolist()
print(f"Grouped into {len(safe_texts)} unique safe statements")

#########################
# 3. Build training pairs
#########################
train_examples = []

for i in range(len(safe_texts)):
    for j in range(i + 1, len(safe_texts)):
        train_examples.append(InputExample(texts=[safe_texts[i], safe_texts[j]], label=1.0))

for _, row in grouped.iterrows():
    safe = row["safe_text"]
    negatives = row["contrastive_variants"] or []
    for n in negatives:
        train_examples.append(InputExample(texts=[safe, n], label=0.0))

print(f"Total training pairs: {len(train_examples)}")

#########################
# 4. Initialize model + loss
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
    epochs=2,
    warmup_steps=50,
    show_progress_bar=True,
    output_path="./models/remdesivir_contrast_csv",
)

#########################
# 6. Visualize embeddings
#########################
sample_data = grouped.sample(min(20, len(grouped)), random_state=42)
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
plt.title("t-SNE of Safe vs. Contrastive Statements (CSV version)")
plt.savefig("./output/tsne_safe_contrastive_csv.png")

print("Training contrastive embeddings and visualization complete.")
