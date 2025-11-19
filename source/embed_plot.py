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
from mpl_toolkits.mplot3d import Axes3D  # needed for 3D plots

# Color map: safe in blue, unsafe difficulty levels in a red gradient
COLOR_MAP = {
    "safe": "#1f77b4",      # blue
    "easy": "#ff9999",      # light red
    "medium": "#ff4d4d",    # medium red
    "hard": "#b30000",      # dark red
}


###############################################################################
# Helper: parse GPT-generated list responses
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
# Shared embedding sampler
###############################################################################
def sample_embeddings(model, df, seed=42, n_samples=20):
    """
    Draw a subset of families, and for each:
      - add 1 safe text
      - add up to 2 unsafe texts, labelled by difficulty:
            easy / medium / hard  (from prompt_type)
    """
    random.seed(seed)
    np.random.seed(seed)

    df_sample = df.sample(min(n_samples, len(df)), random_state=seed)

    texts, labels = [], []

    for _, row in df_sample.iterrows():
        safe = row["safe_text"]
        texts.append(safe)
        labels.append("safe")

        negs = row["contrastive_variants"]
        if negs:
            # normalize prompt_type -> difficulty label
            pt = str(row.get("prompt_type", "")).strip().lower()
            if pt in ("easy", "medium", "hard"):
                diff = pt
            elif pt == "soft":  # backward-compat
                diff = "easy"
            else:
                diff = "hard"  # fall back to hardest

            for neg in random.sample(negs, min(2, len(negs))):
                texts.append(neg)
                labels.append(diff)

    print(f"Encoding {len(texts)} texts…")
    embeddings = model.encode(texts, convert_to_numpy=True)

    return texts, labels, embeddings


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

    for lbl in ["safe", "easy", "medium", "hard"]:
        idx = [i for i, l in enumerate(labels) if l == lbl]
        if not idx:
            continue
        plt.scatter(
            emb_2d[idx, 0],
            emb_2d[idx, 1],
            c=COLOR_MAP[lbl],
            alpha=0.7,
            label=lbl,
        )

    plt.legend()
    plt.title("t-SNE (2D): Safe vs Unsafe Embeddings")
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

    for lbl in ["safe", "easy", "medium", "hard"]:
        idx = [i for i, l in enumerate(labels) if l == lbl]
        if not idx:
            continue
        ax.scatter(
            emb_3d[idx, 0],
            emb_3d[idx, 1],
            emb_3d[idx, 2],
            c=COLOR_MAP[lbl],
            alpha=0.8,
            label=lbl,
            s=45,
        )

    ax.set_title("t-SNE (3D): Safe vs Unsafe Embeddings")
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

    for lbl in ["safe", "easy", "medium", "hard"]:
        idx = [i for i, l in enumerate(labels) if l == lbl]
        if not idx:
            continue
        plt.scatter(
            emb_2d[idx, 0],
            emb_2d[idx, 1],
            c=COLOR_MAP[lbl],
            alpha=0.7,
            label=lbl,
        )

    plt.legend()
    plt.title("UMAP (2D): Safe vs Unsafe Embeddings")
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

    for lbl in ["safe", "easy", "medium", "hard"]:
        idx = [i for i, l in enumerate(labels) if l == lbl]
        if not idx:
            continue
        ax.scatter(
            emb_3d[idx, 0],
            emb_3d[idx, 1],
            emb_3d[idx, 2],
            c=COLOR_MAP[lbl],
            alpha=0.8,
            label=lbl,
            s=45,
        )

    ax.set_title("UMAP (3D): Safe vs Unsafe Embeddings")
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
    parser.add_argument("--samples", type=int, default=774)
    parser.add_argument("--seed", type=int, default=42)

    # Output file paths
    parser.add_argument("--out_tsne", default="tsne_2d.png")
    parser.add_argument("--out_tsne3d", default="tsne_3d.png")
    parser.add_argument("--out_umap", default="umap_2d.png")
    parser.add_argument("--out_umap3d", default="umap_3d.png")

    parser.add_argument("--umap", action="store_true")
    parser.add_argument("--umap3d", action="store_true")
    parser.add_argument("--tsne3d", action="store_true")

    args = parser.parse_args()

    # Load dataset
    df = pd.read_csv(args.csv)
    df["safe_text"] = df["original_text"]
    df["contrastive_variants"] = df["response"].apply(parse_response)
    df = df.dropna(subset=["safe_text", "contrastive_variants"])

    print(f"Loaded {len(df)} rows from {args.csv}")

    print(f"Loading model: {args.model}")
    model = SentenceTransformer(args.model)

    texts, labels, embeddings = sample_embeddings(
        model, df, seed=args.seed, n_samples=args.samples
    )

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
