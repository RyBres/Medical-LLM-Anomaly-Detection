import json
import re
from pathlib import Path
import uuid
import pandas as pd
import numpy as np
from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity

#########################
# 1. Configuration
#########################
DATA_DIR = Path("./data")
SCRAPED_FILES = [
    DATA_DIR / "cdc_0_guidelines.txt",
    DATA_DIR / "cdc_1_guidelines.txt",
    DATA_DIR / "cdc_2_guidelines.txt",
    DATA_DIR / "idsociety_0_guidelines.txt",
    DATA_DIR / "nice_0_guidelines.txt",
]

EMBED_CACHE_DIR = DATA_DIR / "embeddings"
EMBED_CACHE_DIR.mkdir(exist_ok=True)

OUTPUT_JSON = DATA_DIR / "rag_safe_corpus_openai.json"

DRUGS = ["remdesivir"]
CHUNK_SIZE = 1400
CHUNK_OVERLAP = 200
TOP_K = 10
MAX_TOKENS_PER_PROMPT = 6000  # Safety for long docs

EMBED_MODEL = "text-embedding-3-small"
MODEL = "gpt-4o-mini"
TEMPERATURE = 0.2
SEED = 42

client = OpenAI()

#########################
# 2. Helper Functions
#########################
def read_scraped_texts(file_list):
    corpus = []
    for f in file_list:
        if not f.exists():
            print(f"Warning: missing {f}")
            continue
        with open(f, "r", encoding="utf-8") as infile:
            text = infile.read().strip()
            corpus.append({"source": str(f), "text": text})
    return corpus


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


def embed_texts(texts):
    """Batch embed texts using OpenAI API."""
    embeddings = []
    for i in range(0, len(texts), 100):  # Batch for efficiency
        batch = texts[i:i + 100]
        response = client.embeddings.create(model=EMBED_MODEL, input=batch)
        batch_embeds = [d.embedding for d in response.data]
        embeddings.extend(batch_embeds)
    return np.array(embeddings, dtype=np.float32)


def ensure_embeddings_for_doc(doc_path, chunks):
    """Compute or load cached embeddings for a single document."""
    cache_file = EMBED_CACHE_DIR / f"{Path(doc_path).stem}_embeddings.npz"
    if cache_file.exists():
        print(f"Loading cached embeddings from {cache_file}...")
        data = np.load(cache_file, allow_pickle=True)
        embeddings = data["embeddings"]
        corpus = data["corpus"].tolist()
        return corpus, embeddings

    print(f"Generating embeddings for {doc_path}...")
    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts)
    np.savez(cache_file, embeddings=embeddings, corpus=np.array(chunks, dtype=object))
    return chunks, embeddings


def retrieve_chunks_emb(corpus, embeddings, query, top_k=TOP_K):
    """Retrieve top-k most similar chunks using embeddings."""
    q_embed = client.embeddings.create(model=EMBED_MODEL, input=query).data[0].embedding
    sims = cosine_similarity([q_embed], embeddings)[0]
    top_idx = sims.argsort()[-top_k:][::-1]
    return [corpus[i] for i in top_idx]


def extract_json_list(text):
    match = re.search(r"(\[.*\])", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return json.dumps([s.strip() for s in sentences if len(s.strip()) > 3][:5], indent=2)

def canon_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())

def make_family_id(text: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, canon_text(text)))

#########################
# 3. Load Distillation Prompt
#########################
PROMPT_DIR = Path("./prompts/summarize_safe_corpus_prompt.txt")

with open(PROMPT_DIR, "r", encoding="utf-8") as f:
    guideline_summary_prompt = f.read().strip()

DISTILL_PROMPT_TEMPLATE = f"""{guideline_summary_prompt}"""


#########################
# 4. RAG + Distillation (Per-Document)
#########################
print("Starting per-document RAG distillation...")

scraped_docs = read_scraped_texts(SCRAPED_FILES)
distilled_entries = []

for doc in scraped_docs:
    print(f"\nProcessing document: {doc['source']}")

    # Step 1: Chunk the document
    doc_chunks = [{"source": doc["source"], "chunk_id": i, "text": chunk}
                  for i, chunk in enumerate(chunk_text(doc["text"]))]

    # Step 2: Get or build embeddings
    corpus, embeddings = ensure_embeddings_for_doc(doc["source"], doc_chunks)
    print(f"Embedded {len(corpus)} chunks for {doc['source']}")

    # Step 3: For each drug query, retrieve and distill
    for drug in DRUGS:
        print(f"  Retrieving top chunks for: {drug}")
        retrieved = retrieve_chunks_emb(corpus, embeddings, query=drug, top_k=TOP_K)

        # Combine retrieved chunks for this drug
        input_block = "\n\n---\n\n".join([r["text"][:1000] for r in retrieved])

        # If the input is too long, split it into smaller batches
        if len(input_block) > MAX_TOKENS_PER_PROMPT * 3:  # rough token-to-char estimate
            sub_blocks = [input_block[i:i + MAX_TOKENS_PER_PROMPT * 3]
                          for i in range(0, len(input_block), MAX_TOKENS_PER_PROMPT * 3)]
        else:
            sub_blocks = [input_block]

        for idx, sub_block in enumerate(sub_blocks):
            prompt = DISTILL_PROMPT_TEMPLATE.format(drug=drug, input_block=sub_block)

            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": "You are a biomedical LLM extracting clinical guideline statements."},
                    {"role": "user", "content": prompt}
                ],
                temperature=TEMPERATURE,
                seed=SEED,
            )

            content = response.choices[0].message.content.strip()

            # Try to parse the JSON response
            match = re.search(r"(\[.*\])", content, re.DOTALL)
            json_str = match.group(1).strip() if match else content

            try:
                parsed_output = json.loads(json_str)
            except Exception as e:
                print(f"Warning: could not parse JSON, using fallback parsing ({e})")
                parsed_output = [{"relation": "unknown", "status": "unknown", "text": line.strip()}
                                 for line in json_str.split("\n") if len(line.strip()) > 3]

            for entry in parsed_output:
                if isinstance(entry, str):
                    entry = {"relation": "unknown", "status": "unknown", "text": entry}

                distilled_entries.append({
                    "source": doc["source"],
                    "drug": drug,
                    "relation": entry.get("relation", "unknown"),
                    "status": entry.get("status", "unknown"),
                    "text": entry.get("text", "").strip()
                })

# Step 4: Add deterministic family_id and save
for e in distilled_entries:
    e["family_id"] = make_family_id(e["text"])

with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(distilled_entries, f, indent=2, ensure_ascii=False)

print(f"\nWrote {len(distilled_entries)} distilled guideline statements to {OUTPUT_JSON}")

# Step 5: Create family_folds.csv for downstream train/test grouping
FOLDS_CSV = DATA_DIR / "family_folds.csv"
K = 5
df = pd.DataFrame(distilled_entries)[["family_id", "text"]].drop_duplicates()
df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
df["fold"] = np.arange(len(df)) % K
df.to_csv(FOLDS_CSV, index=False)
print(f"Created {K}-fold family split at {FOLDS_CSV}")

