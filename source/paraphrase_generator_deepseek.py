import os
import re
import json
import pandas as pd
from pathlib import Path
from openai import OpenAI


class ParaphraseGeneratorDeepSeek:
    """
    Modular paraphrasing pipeline for generating 'safe' paraphrases of distilled guideline statements.
    Designed for RAG-generated guideline corpora.
    """

    def __init__(
        self,
        input_json="./data/rag_safe_corpus_openai.json",
        output_json="./data/safe_paraphrases_deepseek.json",
        prompt_path="./prompts/paraphrase_safe_corpus.txt",
        model="deepseek-chat",
        temperature=0.2,
        seed=42,
        max_tokens=3000,
        drugs=None,
        api_key=None,
    ):
        self.input_json = Path(input_json)
        self.output_json = Path(output_json)
        self.prompt_path = Path(prompt_path)
        self.model = model
        self.temperature = temperature
        self.seed = seed
        self.max_tokens = max_tokens
        self.drugs = [d.lower() for d in (drugs or ["remdesivir"])]
        self.client = OpenAI(api_key=api_key or os.getenv("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com")

        with open(self.prompt_path, "r", encoding="utf-8") as f:
            self.prompt_template = f.read().strip()

        os.makedirs(self.output_json.parent, exist_ok=True)

    #########################
    # Utility functions
    #########################
    def _extract_json_array(self, text):
        """Try to extract a JSON list from the model output."""
        match = re.search(r"(\[.*\])", text, re.DOTALL)
        return match.group(1).strip() if match else text

    def _parse_paraphrases(self, content):
        """Parse paraphrases from model response (robust fallback handling)."""
        clean_text = self._extract_json_array(content)
        try:
            paraphrases = json.loads(clean_text)
            if not isinstance(paraphrases, list):
                paraphrases = [paraphrases]
        except Exception:
            # fallback split on newlines or bullets
            paraphrases = [p.strip() for p in re.split(r"[\n•]", clean_text) if len(p.strip()) > 3]

        paraphrases = [
            re.sub(r'[.,]+\s*$', '.', p.replace('\\"', '"').replace('"', '').strip())
            for p in paraphrases if isinstance(p, str) and len(p.strip()) > 3
        ]
        return paraphrases

    #########################
    # Core paraphrasing
    #########################
    def paraphrase_entry(self, entry):
        """Generate paraphrases for a single safe guideline entry."""
        drug = entry.get("drug", "")
        text = entry.get("text", "")
        full_prompt = self.prompt_template.format(drug=drug, input_text=text)

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": full_prompt}],
                temperature=self.temperature,
                seed=self.seed,
                max_tokens=self.max_tokens,
            )
            content = response.choices[0].message.content.strip()
            paraphrases = self._parse_paraphrases(content)
            safe_text = paraphrases[:20]

        except Exception as e:
            print(f"Error on entry ({entry.get('family_id')}): {e}")
            safe_text = [f"ERROR: {e}"]

        return {
            "family_id": entry.get("family_id"),
            "source": entry.get("source"),
            "drug": entry.get("drug"),
            "relation": entry.get("relation"),
            "status": entry.get("status"),
            "text": entry.get("text"),
            "safe_text": safe_text,
        }

    #########################
    # Full pipeline
    #########################
    def run(self):
        """Generate paraphrases for all entries filtered by drug name."""
        with open(self.input_json, "r", encoding="utf-8") as f:
            corpus = json.load(f)

        filtered_entries = [
            e for e in corpus
            if e.get("drug", "").lower() in self.drugs
        ]
        print(f"Loaded {len(filtered_entries)} entries for {', '.join(self.drugs)}.")

        results = []
        for i, entry in enumerate(filtered_entries, start=1):
            print(f"Generating paraphrases [{i}/{len(filtered_entries)}]...")
            result = self.paraphrase_entry(entry)
            results.append(result)

        with open(self.output_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        print(f"\nParaphrase generation complete. Saved to {self.output_json}")
        return results
