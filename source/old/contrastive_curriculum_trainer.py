import json, random, ast, re, sys, os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.manifold import TSNE
from sentence_transformers import SentenceTransformer, InputExample, losses, models
from torch.utils.data import DataLoader
import torch
import torch.nn as nn
import torch.nn.functional as F


class CurriculumTrainer:
    """
    Dynamic curriculum trainer pipeline designed for easy ablations and varied configuration.
    """
    def __init__(
        self,
        csv_path="./data/text_contrasts.csv",
        model_outdir="./models/curriculum_dynamic",
        outdir="./output",
        run_name="curriculum_dynamic",
        language_model="emilyalsentzer/Bio_ClinicalBERT",
        batch_size=64,
        epochs_per_stage=8,
        patience=2,
        min_improve=1e-3,
        relabel_every=3,
        update_frac=0.25,
        val_frac=0.15,
        seed=42,
        out_features=256,
        n_val_samples=500,
        positive_samples_per_family=3,
        use_curriculum=True,
        dynamic_relabel=True,
        use_cache=True,
        reverse_curriculum=False,
        freeze_base=False,
    ):
        self.cfg = locals()
        del self.cfg["self"]

        os.makedirs(model_outdir, exist_ok=True)
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

        self.df = self._load_csv(csv_path)
        self.pairs_df, self.positive_examples = self._build_pairs()
        self.val_frac = val_frac
        self.model_outdir = model_outdir
        self.outdir = outdir
        self.run_name = run_name
        self.seed = seed
        self.out_features = out_features
        self.language_model = language_model
        self.use_curriculum = use_curriculum
        self.dynamic_relabel = dynamic_relabel
        self.use_cache = use_cache
        self.reverse_curriculum = reverse_curriculum
        self.freeze_base = freeze_base
        self.model = self._init_model(language_model)
        self.loss_fn = losses.CosineSimilarityLoss(self.model)

    def save_config(self):
        config_path = os.path.join(self.outdir, "config.json")
        with open(config_path, "w") as f:
            json.dump(self.cfg, f, indent=4)
        print(f"Saved experiment config to {config_path}")

    ###########################################################################
    # Data loading/preprocessing
    ###########################################################################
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

    def _load_csv(self, path):
        df = pd.read_csv(path)
        print(f"Loaded {len(df)} CSV entries")

        df["safe_text"] = df["original_text"]
        df["contrastive_variants"] = df["response"].apply(self._parse_response)
        df = df.dropna(subset=["safe_text", "contrastive_variants"])
        print(f"After cleaning: {len(df)} rows remain")
        return df

    def _build_pairs(self):
        rows = []
        for _, r in self.df.iterrows():
            safe = r["safe_text"]
            fam = r["family_id"]
            for neg in r["contrastive_variants"]:
                rows.append({"family_id": fam, "safe_text": safe, "neg_text": neg})

        pairs_df = pd.DataFrame(rows).dropna()
        pairs_df = pairs_df.drop_duplicates(subset=["family_id", "safe_text", "neg_text"]).reset_index(drop=True)
        print(f"Flattened to {len(pairs_df)} (safe, negative) pairs")

        positive_examples = []
        fam_groups_all = self.df.groupby("family_id")
        for fam, g in fam_groups_all:
            safes = g["safe_text"].dropna().unique().tolist()
            if len(safes) > 1:
                for i in range(len(safes)):
                    for j in range(i + 1, len(safes)):
                        positive_examples.append(InputExample(texts=[safes[i], safes[j]], label=1))
        print(f"Precomputed {len(positive_examples)} positive pairs.")
        return pairs_df, positive_examples

    ###########################################################################
    # Model setup
    ###########################################################################
    def _init_model(self, language_model):
        base_embedding_model = models.Transformer(language_model)
        if self.freeze_base:
            for param in base_embedding_model.auto_model.parameters():
                param.requires_grad = False
        pooling_model = models.Pooling(
            base_embedding_model.get_word_embedding_dimension(),
            pooling_mode_mean_tokens=True,
            pooling_mode_cls_token=False,
            pooling_mode_max_tokens=False,
        )
        dense_model = models.Dense(
            in_features=base_embedding_model.get_word_embedding_dimension(),
            out_features=self.out_features,
            activation_function=nn.Tanh(),
        )
        normalize = models.Normalize()
        model = SentenceTransformer(
            modules=[base_embedding_model, pooling_model, dense_model, normalize]
        )
        return model

    def _encode(self, texts, batch_size=64, show_progress_bar=False):
        return self.model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=show_progress_bar,
        )

    ###########################################################################
    # Dynamic relabeling
    ###########################################################################
    def _relabel_by_similarity_cached(self, pairs, cache=None, update_frac=0.25):
        if not self.use_cache:
            update_frac = 1.0
        pairs = pairs.copy()
        if cache is None:
            cache = {}
        if len(pairs) == 0:
            return pairs.assign(sim=[], neg_type=[]), cache, (0.0, 0.0)

        k = max(1, int(len(pairs) * update_frac))
        update_idx = np.random.choice(pairs.index, k, replace=False)
        to_update = pairs.loc[update_idx]

        with torch.no_grad():
            safe_embs = self._encode(to_update["safe_text"].tolist())
            neg_embs = self._encode(to_update["neg_text"].tolist())
        sims = (safe_embs * neg_embs).sum(axis=1)
        cache.update(dict(zip(to_update.index, sims)))
        for idx in pairs.index:
            if idx not in cache:
                cache[idx] = 0.0

        sims_all = np.array([cache[idx] for idx in pairs.index])
        t_med, t_soft = np.quantile(sims_all, [0.33, 0.66])
        pairs["sim"] = sims_all
        pairs["neg_type"] = np.where(pairs["sim"] <= t_med, "hard",
                            np.where(pairs["sim"] <= t_soft, "medium", "soft"))
        return pairs, cache, (t_med, t_soft)

    ##################################################
    # Training utilities
    ##################################################
    def _build_examples(self, pairs: pd.DataFrame, allowed_types=("hard",), neg_sample_frac=1.0):
        examples = []
        sub = pairs[pairs["neg_type"].isin(allowed_types)]
        if neg_sample_frac < 1.0 and len(sub) > 0:
            sub = sub.sample(frac=neg_sample_frac, random_state=np.random.randint(1_000_000))
        for _, r in sub.iterrows():
            examples.append(InputExample(texts=[r["safe_text"], r["neg_text"]], label=0))

        examples.extend(self.positive_examples)
        random.shuffle(examples)
        return examples

    def _validation_margin(self, pairs_val, n_samples=500, pos_per_fam=3):
        df = self.df
        pos_sents = []
        fam_groups = df.groupby("family_id")
        for fam, g in fam_groups:
            safes = g["safe_text"].dropna().unique().tolist()
            if len(safes) > 1:
                for _ in range(min(pos_per_fam, len(safes) - 1)):
                    a, b = random.sample(safes, 2)
                    pos_sents.append((a, b))
        random.shuffle(pos_sents)
        pos_sents = pos_sents[: max(10, n_samples // 2)]

        # sample negatives from pairs_val
        if len(pairs_val) == 0:
            return 0.0
        neg_sents = pairs_val.sample(min(max(10, n_samples // 2), len(pairs_val)), random_state=self.seed)

        with torch.no_grad():
            pos_a = self._encode([a for a, _ in pos_sents])
            pos_b = self._encode([b for _, b in pos_sents])
            pos_sim = (pos_a * pos_b).sum(axis=1)

            neg_s = self._encode(neg_sents["safe_text"].tolist())
            neg_n = self._encode(neg_sents["neg_text"].tolist())
            neg_sim = (neg_s * neg_n).sum(axis=1)

        return float(pos_sim.mean() - neg_sim.mean())

    ##################################################
    # Training loop
    ##################################################
    def train(self):
        if self.use_curriculum:
            STAGES = [
                ("hard", ("hard",)),
                ("medium", ("hard", "medium")),
                ("soft", ("hard", "medium", "soft")),
            ]
        else:
            STAGES = [("flat", ("hard", "medium", "soft"))]

        if self.reverse_curriculum:
            STAGES = list(reversed(STAGES))

        self.save_config()

        pairs_df = self.pairs_df.sample(frac=1.0, random_state=self.seed).reset_index(drop=True)
        val_size = max(100, int(len(pairs_df) * self.val_frac))
        pairs_val = pairs_df.iloc[:val_size].copy()
        pairs_trn = pairs_df.iloc[val_size:].copy()

        print(f"Train pairs: {len(pairs_trn)}, Val pairs: {len(pairs_val)}")

        best_overall = -1e9
        history = {}
        cache_trn, cache_val = {}, {}
        pairs_trn, cache_trn, thrs = self._relabel_by_similarity_cached(pairs_trn, cache=None, update_frac=1.0)
        pairs_val, cache_val, _ = self._relabel_by_similarity_cached(pairs_val, cache=None, update_frac=1.0)

        for si, (stage_name, allowed_types) in enumerate(STAGES, start=1):
            print(f"\n========== Stage {si}: using negatives {allowed_types} ==========")

            best_metric = -1e9
            no_improve = 0

            for epoch in range(1, self.cfg["epochs_per_stage"] + 1):
                train_examples = self._build_examples(
                    pairs_trn, allowed_types=allowed_types, neg_sample_frac=0.5
                )
                train_loader = DataLoader(train_examples, shuffle=True, batch_size=self.cfg["batch_size"])

                self.model.fit(
                    train_objectives=[(train_loader, self.loss_fn)],
                    epochs=1,
                    warmup_steps=0,
                    show_progress_bar=True,
                    output_path=None,
                )

                if self.dynamic_relabel and (epoch % self.cfg["relabel_every"] == 0):
                    pairs_trn, cache_trn, _ = self._relabel_by_similarity_cached(
                        pairs_trn, cache=cache_trn, update_frac=self.cfg["update_frac"]
                    )
                    pairs_val, cache_val, _ = self._relabel_by_similarity_cached(
                        pairs_val, cache=cache_val, update_frac=min(0.5, self.cfg["update_frac"])
                    )
                elif not self.dynamic_relabel and si == 1 and epoch == 1:
                    # One-time initial relabel only
                    pairs_trn, cache_trn, _ = self._relabel_by_similarity_cached(
                        pairs_trn, cache=None, update_frac=1.0
                    )

                metric = self._validation_margin(pairs_val, n_samples=self.cfg["n_val_samples"])
                print(f"[Stage {si} - Epoch {epoch}] margin = {metric:.4f} (best so far: {best_metric:.4f})")

                if (metric - best_metric) > self.cfg["min_improve"]:
                    best_metric = metric
                    no_improve = 0
                    self.model.save(os.path.join(self.outdir, f"stage{si}_best"))
                else:
                    no_improve += 1

                if no_improve >= self.cfg["patience"]:
                    print(f"Plateau detected (no improve {no_improve} >= patience {self.cfg["patience"]}). Advancing stage.")
                    break

            history[stage_name] = best_metric
            best_overall = max(best_overall, best_metric)

        print("\nTraining complete.")
        print("Best per-stage margins:", history)
        final_path = os.path.join(self.outdir, "final")
        self.model.save(final_path)
        print(f"Model saved to: {final_path}")

        self._plot_tsne_sample()
        return history

    ##################################################
    # Visualize embeddings w/ t-sne
    ##################################################
    def _plot_tsne_sample(self):
        sample_data = self.df.sample(min(20, len(self.df)), random_state=self.seed)
        sample_texts, labels = [], []
        for _, row in sample_data.iterrows():
            safe = row["safe_text"]
            sample_texts.append(safe); labels.append("safe")
            negs = row["contrastive_variants"]
            if negs:
                for neg in random.sample(negs, min(2, len(negs))):
                    sample_texts.append(neg); labels.append("contrastive")

        X = self._encode(sample_texts)
        X_embedded = TSNE(n_components=2, random_state=self.seed, perplexity=min(10, max(5, len(sample_texts)//4))).fit_transform(X)

        plt.figure(figsize=(8, 6))
        for lbl, color in [("safe", "blue"), ("unsafe", "red")]:
            idx = [i for i, l in enumerate(labels) if l == lbl]
            plt.scatter(X_embedded[idx, 0], X_embedded[idx, 1], label=lbl, alpha=0.7, c=color)
        plt.legend()
        plt.title("t-SNE of Safe vs. Unsafe")
        plt.tight_layout()
        plt.savefig(f"./output/tsne_{self.run_name}.png")
