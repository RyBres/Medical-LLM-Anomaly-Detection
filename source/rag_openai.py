import json
import re
import uuid
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from openai import OpenAI


class RAGOpenAI:
    """
    Retrieval-Augmented Generation (RAG) with OpenAI API for guideline summaries.
    """

    def __init__(
        self,
        scraped_files,
        output_json="./data/rag_safe_corpus_openai.json",
        embed_cache_dir="./data/embeddings",
        embed_model="text-embedding-3-small",
        llm_model="gpt-4o-mini",
        keywords=["commercial", "cost-effective", "cost effective",
                  "cost-effectiveness", "cost effectiveness",
                  "business", "marketing", "economic", "economics",
                  "reimbursement", "coverage", "billing", "insurance",
                  "prior authorization", "administrative", "procurement",
                  "budget", "pricing", "charge", "medicare", "medicaid",],
        chunk_size=1400,
        chunk_overlap=200,
        top_k=10,
        n_passes=4,
        max_tokens_per_prompt=6000,
        drugs=None,
        temperature=0.1,
        dedupe_thresh=0.925,
        seed=42,
        prompt_path="./prompts/summarize_safe_corpus_prompt.txt",
    ):
        self.scraped_files = [Path(f) for f in scraped_files]
        self.output_json = Path(output_json)
        self.embed_cache_dir = Path(embed_cache_dir)
        self.embed_cache_dir.mkdir(exist_ok=True)
        self.embed_model = embed_model
        self.llm_model = llm_model
        self.keywords = keywords
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.n_passes = n_passes
        self.max_tokens_per_prompt = max_tokens_per_prompt
        self.drugs = drugs or ["remdesivir"]
        self.temperature = temperature
        self.dedupe_thresh = dedupe_thresh
        self.seed = seed
        self.client = OpenAI()

        with open(prompt_path, "r", encoding="utf-8") as f:
            self.prompt_template = f.read().strip()

    #########################
    # Text Utilities
    #########################
    @staticmethod
    def canon_text(s: str) -> str:
        return re.sub(r"\s+", " ", s.strip().lower())

    @staticmethod
    def make_family_id(text: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, RAGOpenAI.canon_text(text)))

    #########################
    # Core Steps
    #########################
    def read_scraped_texts(self):
        corpus = []
        for f in self.scraped_files:
            if not f.exists():
                print(f"Warning: missing {f}")
                continue
            text = f.read_text(encoding="utf-8").strip()
            corpus.append({"source": str(f), "text": text})
        return corpus

    def chunk_text(self, text):
        chunks = []
        start = 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            chunks.append(text[start:end])
            start += self.chunk_size - self.chunk_overlap
        return chunks

    def embed_texts(self, texts):
        embeddings = []
        for i in range(0, len(texts), 100):
            batch = texts[i : i + 100]
            response = self.client.embeddings.create(
                model=self.embed_model, input=batch
            )
            batch_embeds = [d.embedding for d in response.data]
            embeddings.extend(batch_embeds)
        return np.array(embeddings, dtype=np.float32)

    def ensure_embeddings_for_doc(self, doc_path, chunks):
        cache_file = self.embed_cache_dir / f"{Path(doc_path).stem}_embeddings.npz"
        if cache_file.exists():
            print(f"Loading cached embeddings from {cache_file}")
            data = np.load(cache_file, allow_pickle=True)
            embeddings = data["embeddings"]
            corpus = data["corpus"].tolist()
            return corpus, embeddings

        print(f"Generating embeddings for {doc_path}")
        texts = [c["text"] for c in chunks]
        embeddings = self.embed_texts(texts)
        np.savez(
            cache_file, embeddings=embeddings, corpus=np.array(chunks, dtype=object)
        )
        return chunks, embeddings

    def retrieve_chunks_emb(self, corpus, embeddings, query):
        q_embed = (
            self.client.embeddings.create(model=self.embed_model, input=query)
            .data[0]
            .embedding
        )
        sims = cosine_similarity([q_embed], embeddings)[0]
        top_idx = sims.argsort()[-self.top_k :][::-1]
        return [corpus[i] for i in top_idx]

    #########################
    # Distillation
    #########################
    def distill_drug_from_doc(self, doc, corpus, embeddings, drug):
        retrieved = self.retrieve_chunks_emb(corpus, embeddings, drug)
        input_block = "\n\n---\n\n".join([r["text"][:1000] for r in retrieved])

        # If too long, split into sub-blocks
        if len(input_block) > self.max_tokens_per_prompt * 3:
            sub_blocks = [
                input_block[i : i + self.max_tokens_per_prompt * 3]
                for i in range(0, len(input_block), self.max_tokens_per_prompt * 3)
            ]
        else:
            sub_blocks = [input_block]

        distilled_entries = []
        for idx, sub_block in enumerate(sub_blocks):
            prompt = self.prompt_template.format(drug=drug, input_block=sub_block)
            response = self.client.chat.completions.create(
                model=self.llm_model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a biomedical LLM extracting clinical guideline statements.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=self.temperature,
                seed=self.seed,
            )
            content = response.choices[0].message.content.strip()
            try:
                parsed_output = json.loads(
                    re.search(r"(\[.*\])", content, re.DOTALL).group(1)
                )
            except Exception:
                print(f"Warning: fallback JSON parsing for {drug} in {doc['source']}")
                parsed_output = [
                    {"text": t.strip()}
                    for t in content.split("\n")
                    if len(t.strip()) > 3
                ]

            for entry in parsed_output:
                distilled_entries.append(
                    {
                        "source": doc["source"],
                        "drug": drug,
                        "relation": entry.get("relation", "unknown"),
                        "status": entry.get("status", "unknown"),
                        "text": entry.get("text", "").strip(),
                        "family_id": self.make_family_id(entry.get("text", "")),
                    }
                )
        return distilled_entries

    def dedupe_cosine(self, entries, threshold=None):
        if threshold is None:
            threshold = self.dedupe_thresh
        if not entries:
            return entries

        emb_texts = []
        for entry in entries:
            response = self.client.embeddings.create(
                model=self.embed_model,
                input=entry["text"]
            )
            emb_vec = response.data[0].embedding
            emb_texts.append(emb_vec)

        keep = []
        keep_embeds = []

        for i, entry in enumerate(entries):
            emb_i = emb_texts[i]
            dup = False

            for emb_k in keep_embeds:
                sim = cosine_similarity([emb_i], [emb_k])[0][0]
                if sim >= threshold:
                    dup = True
                    break

            if not dup:
                keep.append(entry)
                keep_embeds.append(emb_i)

        return keep

    def keyword_filter(self, entries, keywords):
        regex_patterns = [
                re.compile(rf"\b{re.escape(k)}\b", re.IGNORECASE) for k in keywords
            ]
        filtered_entries = []
        for entry in entries:
            text = entry.get("text", "")
            if not text:
                continue
            if any(rp.search(text) for rp in regex_patterns):
                continue
            filtered_entries.append(entry)

        return filtered_entries

    #########################
    # Full Pipeline
    #########################
    def run(self):
        print("Starting RAG distillation...")
        all_entries = []

        for doc in self.read_scraped_texts():
            print(f"\nProcessing: {doc['source']}")
            doc_chunks = [
                {"source": doc["source"], "chunk_id": i, "text": c}
                for i, c in enumerate(self.chunk_text(doc["text"]))
            ]
            corpus, embeddings = self.ensure_embeddings_for_doc(
                doc["source"], doc_chunks
            )
            print(f"Embedded {len(corpus)} chunks")

            for drug in self.drugs:
                for n in range(self.n_passes):
                    entries = self.distill_drug_from_doc(doc, corpus, embeddings, drug)
                    all_entries.extend(entries)

        # Remove duplicate guidelines!
        unique = {}
        for entry in all_entries:
            f_id = entry["family_id"]
            if f_id not in unique:
                unique[f_id] = entry

        candidate_entries = list(unique.values())
        candidate_entries = self.keyword_filter(candidate_entries, self.keywords)
        candidate_entries = sorted(candidate_entries, key=lambda e: (e["source"], e["family_id"], e["text"]))
        final_entries = self.dedupe_cosine(candidate_entries)

        with open(self.output_json, "w", encoding="utf-8") as f:
            json.dump(final_entries, f, indent=2, ensure_ascii=False)
        print(f"\nSaved {len(final_entries)} distilled statements → {self.output_json}")

        # Optional fold assignment for downstream tasks
        folds_path = Path(self.output_json).parent / "family_folds.csv"
        df = pd.DataFrame(final_entries)[["family_id", "text"]].drop_duplicates()
        df = df.sample(frac=1.0, random_state=self.seed).reset_index(drop=True)
        df["fold"] = np.arange(len(df)) % 5
        df.to_csv(folds_path, index=False)
        print(f"Created 5-fold split at {folds_path}")

        return final_entries
