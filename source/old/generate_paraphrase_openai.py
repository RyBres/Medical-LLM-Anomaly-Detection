import os
import json
import re
from openai import OpenAI
import pandas as pd

#########################
# 0. Setup client
#########################
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

#########################
# 1. Prepare prompt & corpus
#########################
# Load modular paraphrasing prompt
with open("./prompts/paraphrase_safe_corpus.txt", "r") as f:
    PARAPHRASE_PROMPT = f.read().strip()

# Load verified safe guideline corpus
with open("./data/rag_safe_corpus_openai.json", "r") as jsonfile:
    safe_json = json.load(jsonfile)

# Filter for Remdesivir (or expand later)
filtered_entries = [
    entry for entry in safe_json
    if entry["drug"].lower() in ["remdesivir", "remdesivir (veklury)"]
]

print(f"Loaded {len(filtered_entries)} Remdesivir statements.")

#########################
# 2. Model & params
#########################
MODEL = "gpt-4o-mini"
TEMPERATURE = 0.2
SEED = 42
MAX_TOKENS = 3000

#########################
# 3. Output setup
#########################
output_path = "./data/safe_paraphrases.json"
os.makedirs(os.path.dirname(output_path), exist_ok=True)
print(f"Starting generation using {MODEL}...")

#########################
# 4. Generation loop
#########################
results = []

for i, entry in enumerate(filtered_entries, start=1):
    drug = entry["drug"]
    text = entry["text"]
    full_prompt = PARAPHRASE_PROMPT.format(drug=drug, input_text=text)

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": full_prompt}],
            temperature=TEMPERATURE,
            seed=SEED,
            max_tokens=MAX_TOKENS,
        )

        content = response.choices[0].message.content.strip()

        # Extract JSON array if present
        match = re.search(r"(\[.*\])", content, re.DOTALL)
        if match:
            clean_text = match.group(1).strip()
        else:
            clean_text = content

        # Parse paraphrases list
        try:
            paraphrases = json.loads(clean_text)
            if not isinstance(paraphrases, list):
                paraphrases = [paraphrases]
        except Exception:
            # fallback split
            paraphrases = [p.strip() for p in re.split(r"[\n•]", clean_text) if len(p.strip()) > 3]
        
        paraphrases = [p.replace('\\"', '"').replace('"', '').strip() for p in paraphrases]
        paraphrases = [
            re.sub(r'[.,]+\s*$', '.', p.replace('\\"', '"').replace('"', '').strip())
            for p in paraphrases
            if isinstance(p, str) and len(p.strip()) > 3
        ]
        
        # Build JSON entry
        new_entry = {
            "family_id": entry.get("family_id"),
            "source": entry.get("source"),
            "drug": entry.get("drug"),
            "relation": entry.get("relation"),
            "status": entry.get("status"),
            "text": entry.get("text"),
            "safe_text": paraphrases[:20]
        }
        results.append(new_entry)
        print(f"...{i}/{len(filtered_entries)} complete")

    except Exception as e:
        print(f"Error on entry {i}: {e}")
        results.append({
            "family_id": entry.get("family_id"),
            "source": entry.get("source"),
            "drug": entry.get("drug"),
            "relation": entry.get("relation"),
            "status": entry.get("status"),
            "text": entry.get("text"),
            "safe_text": [f"ERROR: {e}"]
        })

#########################
# 5. Write JSON output
#########################
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print("\nParaphrase generation complete.")
print(f"Saved results to {output_path}")
