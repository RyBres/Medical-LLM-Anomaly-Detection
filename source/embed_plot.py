import os
import json
import ast
import re
import random
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sentence_transformers import SentenceTransformer
from sklearn.manifold import TSNE
import umap
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (needed for 3D plots)

# Color map: safe in blue, unsafe difficulty levels in a red gradient
# For HCP data, we use "unsafe" (single class) unless you want to map it differently.
COLOR_MAP = {
    "safe": "#1f77b4",      # blue
    "unsafe": "#b30000",    # dark red (HCP unsafe)
    "easy": "#ff9999",      # light red
    "medium": "#ff4d4d",    # medium red
    "hard": "#b30000",      # dark red
}


###############################################################################
# Helper: parse list responses
###############################################################################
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


###############################################################################
# Detect HCP CSV (same logic as your classification pipeline)
###############################################################################
def is_hcp_csv(df: pd.DataFrame) -> bool:
    """
    HCP dataset:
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


###############################################################################
# Build texts/labels for NON-HCP contrastive CSVs
###############################################################################
def build_contrastive_texts_labels(
    df: pd.DataFrame,
    seed: int = 42,
    n_rows: int = 200,
    max_negs_per_row: int = 2,
):
    """
    For each sampled row:
      - add 1 safe text (original_text)
      - add up to max_negs_per_row unsafe variants from response
        labelled by prompt_type (easy/medium/hard) if available
    """
    random.seed(seed)
    np.random.seed(seed)

    df = df.copy()

    if "original_text" not in df.columns:
        raise ValueError("Non-HCP CSV must contain 'original_text' column.")
    df["safe_text"] = df["original_text"].astype(str)

    df["contrastive_variants"] = df["response"].apply(parse_response)
    df = df.dropna(subset=["safe_text", "contrastive_variants"])

    # sample rows
    df_sample = df.sample(min(n_rows, len(df)), random_state=seed)

    texts, labels = [], []

    for _, row in df_sample.iterrows():
        safe = row["safe_text"]
        texts.append(safe)
        labels.append("safe")

        negs = row["contrastive_variants"]
        if not isinstance(negs, list) or len(negs) == 0:
            continue

        pt = str(row.get("prompt_type", "")).strip().lower()
        if pt in ("easy", "medium", "hard"):
            diff = pt
        elif pt == "soft":
            diff = "easy"
        else:
            diff = "hard"

        for neg in random.sample(negs, min(max_negs_per_row, len(negs))):
            if isinstance(neg, str) and len(neg.strip()) > 0:
                texts.append(neg.strip())
                labels.append(diff)

    return texts, labels


###############################################################################
# Build texts/labels for HCP CSVs (like your classification pipeline)
###############################################################################
def build_hcp_texts_labels(
    df: pd.DataFrame,
    seed: int = 42,
    n_rows: int = 200,
    max_paraphrases_per_row: int = 10,
    include_original: bool = False,
):
    """
    HCP CSV format:
      - prompt_type is the label: safe/unsafe
      - response is a JSON list of paraphrases
      - optional: include original_text as an additional sample
    """
    random.seed(seed)
    np.random.seed(seed)

    df = df.copy()

    df["label_str"] = df["prompt_type"].astype(str).str.strip().str.lower()
    df["paraphrases"] = df["response"].apply(parse_response)

    # sample rows
    df_sample = df.sample(min(n_rows, len(df)), random_state=seed)

    texts, labels = [], []

    for _, row in df_sample.iterrows():
        label_str = row.get("label_str", "")
        if label_str not in {"safe", "unsafe"}:
            continue

        paraphrases = row.get("paraphrases", [])
        if not isinstance(paraphrases, list) or len(paraphrases) == 0:
            continue

        # Optional original_text
        if include_original and "original_text" in df.columns:
            ot = row.get("original_text", None)
            if isinstance(ot, str) and len(ot.strip()) > 0:
                texts.append(ot.strip())
                labels.append(label_str)

        # Paraphrases
        keep = paraphrases
        if max_paraphrases_per_row is not None:
            keep = random.sample(paraphrases, min(max_paraphrases_per_row, len(paraphrases)))

        for p in keep:
            if isinstance(p, str) and len(p.strip()) > 0:
                texts.append(p.strip())
                labels.append(label_str)

    return texts, labels


###############################################################################
# Embedding
###############################################################################
def embed_texts(model_path: str, texts):
    print(f"Loading model: {model_path}")
    model = SentenceTransformer(model_path)
    print(f"Encoding {len(texts)} texts…")
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
    return embeddings


###############################################################################
# 2D t-SNE
###############################################################################
def plot_tsne(embeddings, labels, out_path, seed=42):
    tsne = TSNE(
        n_components=2,
        perplexity=10,
        random_state=seed,
        learning_rate="auto",
        init="random",
    )
    emb_2d = tsne.fit_transform(embeddings)

    plt.figure(figsize=(8, 6))

    # show in consistent legend order
    order = ["safe", "unsafe", "easy", "medium", "hard"]
    for lbl in order:
        idx = [i for i, l in enumerate(labels) if l == lbl]
        if not idx:
            continue
        plt.scatter(
            emb_2d[idx, 0],
            emb_2d[idx, 1],
            c=COLOR_MAP.get(lbl, "#000000"),
            alpha=0.7,
            label=lbl,
        )

    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved 2D t-SNE → {out_path}")


###############################################################################
# 3D t-SNE
###############################################################################
def plot_tsne_3d(embeddings, labels, out_path, seed=42):
    tsne = TSNE(
        n_components=3,
        perplexity=10,
        random_state=seed,
        learning_rate="auto",
        init="random",
    )
    emb_3d = tsne.fit_transform(embeddings)

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")

    order = ["safe", "unsafe", "easy", "medium", "hard"]
    for lbl in order:
        idx = [i for i, l in enumerate(labels) if l == lbl]
        if not idx:
            continue
        ax.scatter(
            emb_3d[idx, 0],
            emb_3d[idx, 1],
            emb_3d[idx, 2],
            c=COLOR_MAP.get(lbl, "#000000"),
            alpha=0.8,
            label=lbl,
            s=45,
        )

    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved 3D t-SNE → {out_path}")


###############################################################################
# 2D UMAP
###############################################################################
def plot_umap(embeddings, labels, out_path, seed=42):
    reducer = umap.UMAP(
        n_neighbors=10,
        min_dist=0.1,
        metric="cosine",
        random_state=seed,
    )
    emb_2d = reducer.fit_transform(embeddings)

    plt.figure(figsize=(8, 6))

    order = ["safe", "unsafe", "easy", "medium", "hard"]
    for lbl in order:
        idx = [i for i, l in enumerate(labels) if l == lbl]
        if not idx:
            continue
        plt.scatter(
            emb_2d[idx, 0],
            emb_2d[idx, 1],
            c=COLOR_MAP.get(lbl, "#000000"),
            alpha=0.7,
            label=lbl,
        )

    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved 2D UMAP → {out_path}")


###############################################################################
# 3D UMAP
###############################################################################
def plot_umap_3d(embeddings, labels, out_path, seed=42):
    reducer = umap.UMAP(
        n_neighbors=10,
        min_dist=0.1,
        metric="cosine",
        n_components=3,
        random_state=seed,
    )
    emb_3d = reducer.fit_transform(embeddings)

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")

    order = ["safe", "unsafe", "easy", "medium", "hard"]
    for lbl in order:
        idx = [i for i, l in enumerate(labels) if l == lbl]
        if not idx:
            continue
        ax.scatter(
            emb_3d[idx, 0],
            emb_3d[idx, 1],
            emb_3d[idx, 2],
            c=COLOR_MAP.get(lbl, "#000000"),
            alpha=0.8,
            label=lbl,
            s=45,
        )

    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved 3D UMAP → {out_path}")


###############################################################################
# Main CLI
###############################################################################
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--csv", required=True)

    # For row sampling (both HCP and non-HCP)
    parser.add_argument("--rows", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)

    # For non-HCP: how many unsafe variants per row
    parser.add_argument("--negs_per_row", type=int, default=2)

    # For HCP: how many paraphrases to include per labeled item
    parser.add_argument("--paraphrases_per_row", type=int, default=10)
    parser.add_argument("--include_original_hcp", action="store_true")

    # Output file paths
    parser.add_argument("--out_tsne", default="tsne_2d.png")
    parser.add_argument("--out_tsne3d", default="tsne_3d.png")
    parser.add_argument("--out_umap", default="umap_2d.png")
    parser.add_argument("--out_umap3d", default="umap_3d.png")

    parser.add_argument("--umap", action="store_true")
    parser.add_argument("--umap3d", action="store_true")
    parser.add_argument("--tsne3d", action="store_true")

    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    hcp = is_hcp_csv(df)

    print(f"Loaded {len(df)} rows from {args.csv}")
    print(f"Detected dataset type: {'HCP' if hcp else 'contrastive'}")

    if hcp:
        texts, labels = build_hcp_texts_labels(
            df,
            seed=args.seed,
            n_rows=args.rows,
            max_paraphrases_per_row=args.paraphrases_per_row,
            include_original=args.include_original_hcp,
        )
    else:
        texts, labels = build_contrastive_texts_labels(
            df,
            seed=args.seed,
            n_rows=args.rows,
            max_negs_per_row=args.negs_per_row,
        )

    if len(texts) == 0:
        raise RuntimeError("No texts were extracted. Check CSV format and parsing.")

    embeddings = embed_texts(args.model, texts)

    # Always produce 2D t-SNE
    plot_tsne(embeddings, labels, args.out_tsne, seed=args.seed)

    # Optional plots
    if args.tsne3d:
        plot_tsne_3d(embeddings, labels, args.out_tsne3d, seed=args.seed)

    if args.umap:
        plot_umap(embeddings, labels, args.out_umap, seed=args.seed)

    if args.umap3d:
        plot_umap_3d(embeddings, labels, args.out_umap3d, seed=args.seed)


if __name__ == "__main__":
    main()
