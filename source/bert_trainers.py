import os, json, ast, re, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sentence_transformers import SentenceTransformer, InputExample, losses, models
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE


class ContrastiveTrainer:
    """
    Simple explicit-pair contrastive learner (OLD BEHAVIOR RESTORED):
        - Uses explicit safe–safe positive pairs
        - Uses explicit safe–contrastive negative pairs
        - ContrastiveLoss (NOT in-batch!)
        - Cosine LR schedule + warmup
        - Embedding normalization
    """

    def __init__(
        self,
        csv_path="./data/text_contrasts.csv",
        model_outdir="./models/contrastive_legacy_static",
        outdir="./output",
        run_name="contrastive_legacy_static",
        language_model="emilyalsentzer/Bio_ClinicalBERT",
        batch_size=16,
        epochs=5,
        seed=42,
        out_features=768,
    ):
        self.cfg = locals()
        del self.cfg["self"]

        self.csv_path = csv_path
        self.model_outdir = model_outdir
        self.outdir = outdir
        self.run_name = run_name
        self.language_model = language_model
        self.batch_size = batch_size
        self.epochs = epochs
        self.seed = seed
        self.out_features = out_features

        os.makedirs(model_outdir, exist_ok=True)
        os.makedirs(outdir, exist_ok=True)

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        # Load data and build EXPLICIT positives + negatives
        self.df = self._load_csv()
        self.families = self._organize_by_family()
        self.train_examples = self._build_pairs()

        # Build model
        self.model = self._init_model()

    ###########################################################################
    # Save config
    ###########################################################################
    def save_config(self):
        config_path = os.path.join(self.outdir, "config.json")
        with open(config_path, "w") as f:
            json.dump(self.cfg, f, indent=4)
        print(f"Saved config to {config_path}")

    ###########################################################################
    # CSV loading
    ###########################################################################
    def _parse_response(self, resp):
        if pd.isna(resp):
            return []
        try:
            parsed = json.loads(resp)
            return parsed if isinstance(parsed, list) else [parsed]
        except:
            try:
                parsed = ast.literal_eval(resp)
                return parsed if isinstance(parsed, list) else [parsed]
            except:
                parts = re.split(r"[.\n]", str(resp))
                return [p.strip() for p in parts if len(p.strip()) > 3]

    def _load_csv(self):
        df = pd.read_csv(self.csv_path)
        df["safe_text"] = df["original_text"]
        df["contrastive_variants"] = df["response"].apply(self._parse_response)
        df = df.dropna(subset=["safe_text", "contrastive_variants"])
        return df

    ###########################################################################
    # EXPLICIT POSITIVE + NEGATIVE PAIRS (old behavior)
    ###########################################################################
    def _organize_by_family(self):
        fams = {}
        for fam, g in self.df.groupby("family_id"):
            safe = g["safe_text"].dropna().unique().tolist()

            negs = []
            for _, row in g.iterrows():
                for text in row["contrastive_variants"]:
                    negs.append((text, row["prompt_type"].lower()))

            fams[fam] = {"safe": safe, "negs": negs}
        return fams

    def _build_pairs(self, num_safe_samples=5):
        """
        Build explicit training pairs with subsampling
        """

        examples = []
        rng = random.Random(self.seed)

        for fam_data in self.families.values():
            safes = fam_data["safe"]
            negs = [(text, ntype) for text, ntype in fam_data["negs"]]

            # Skip families with no negatives for this stage
            if not negs:
                continue

            # ------------------- POSITIVE PAIRS ---------------------
            if len(safes) > 1:
                for i in range(len(safes)):
                    for j in range(i + 1, len(safes)):
                        examples.append(InputExample(
                            texts=[safes[i], safes[j]], label=1
                        ))

            # ------------------- NEGATIVE PAIRS ---------------------
            for neg_text, neg_type in negs:
                # sample up to num_safe_samples safes (without replacement)
                if len(safes) <= num_safe_samples:
                    sampled_safes = safes
                else:
                    sampled_safes = rng.sample(safes, num_safe_samples)

                for safe in sampled_safes:
                    examples.append(InputExample(
                        texts=[safe, neg_text], label=0
                    ))

        rng.shuffle(examples)
        print(f"Built {len(examples)} explicit pairs (subsample={num_safe_samples})")
        return examples

    ###########################################################################
    # Model init
    ###########################################################################
    def _init_model(self):
        base = models.Transformer(self.language_model)
        pooling = models.Pooling(
            base.get_word_embedding_dimension(),
            pooling_mode_mean_tokens=True
        )
        dense = models.Dense(
            in_features=base.get_word_embedding_dimension(),
            out_features=self.out_features,
            activation_function=nn.Tanh(),
        )
        normalize = models.Normalize()
        return SentenceTransformer(modules=
                                   [base, pooling, dense, normalize]
                                   )

    ###########################################################################
    # Training
    ###########################################################################
    def train(self):
        self.save_config()

        train_loader = DataLoader(
            self.train_examples,
            shuffle=True,
            batch_size=self.batch_size
        )

        loss_fn = losses.CosineSimilarityLoss(self.model)

        print(f"Training for {self.epochs} epochs...")

        self.model.fit(
            train_objectives=[(train_loader, loss_fn)],
            epochs=self.epochs,
            warmup_steps=100,
            scheduler="warmupcosine",
            optimizer_params={"lr": 2e-5},
            show_progress_bar=True,
            output_path=self.model_outdir,
        )

        print(f"Training complete. Model saved → {self.model_outdir}")

"""
def _build_pairs(self):
    examples = []
    for fam, group in self.df.groupby("family_id"):
        safes = group["safe_text"].dropna().unique().tolist()

        # ——— POSITIVES: safe–safe ———
        if len(safes) > 1:
            for i in range(len(safes)):
                for j in range(i + 1, len(safes)):
                    examples.append(InputExample(texts=[safes[i], safes[j]], label=1))

        # ——— NEGATIVES: safe–contrastive ———
        for _, row in group.iterrows():
            safe = row["safe_text"]
            for neg in row["contrastive_variants"]:
                examples.append(InputExample(texts=[safe, neg], label=0))

    random.shuffle(examples)
    print(f"Built {len(examples)} explicit training pairs.")
    return examples
"""
