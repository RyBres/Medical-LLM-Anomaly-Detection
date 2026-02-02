import os
import re
import json
import hashlib
from pathlib import Path

import pandas as pd
from openai import OpenAI


class ParaphraseGeneratorHCP:
    """
    Paraphrases EACH STATEMENT and saves a CSV in the ML format:

    family_id,prompt_type,original_text,prompt_text,response

    - prompt_type contains ONLY safety: "safe" or "unsafe"
    - prompt_text is the fully formatted prompt (loaded from a single .txt file)
    - response is a JSON-stringified list of paraphrases
    """

    def __init__(
        self,
        input_json="./data/hcp_labeled_dataset.json",
        output_csv="./data/hcp_labeled_dataset_paraphrases.csv",
        prompt_path="./prompts/paraphrase_hcp_corpus.txt",
        model="gpt-4o-mini",
        temperature=0.2,
        seed=42,
        max_tokens=1500,
        drugs=None,
        api_key=None,
        paraphrases_per_statement=20,
        only_safe_statements=False,
    ):
        self.input_json = Path(input_json)
        self.output_csv = Path(output_csv)
        self.prompt_path = Path(prompt_path)

        self.model = model
        self.temperature = temperature
        self.seed = seed
        self.max_tokens = max_tokens

        self.paraphrases_per_statement = int(paraphrases_per_statement)
        self.only_safe_statements = bool(only_safe_statements)

        # If drugs is None -> do not filter by drug (keep everything)
        self.drugs = None if drugs is None else [d.lower() for d in drugs]
        self.client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))

        with open(self.prompt_path, "r", encoding="utf-8") as f:
            self.prompt_template = f.read().strip()

        self.output_csv.parent.mkdir(parents=True, exist_ok=True)

    #########################
    # Utility
    #########################
    def _extract_json_array(self, text: str) -> str:
        match = re.search(r"(\[.*\])", text, re.DOTALL)
        return match.group(1).strip() if match else text

    def _parse_paraphrases(self, content: str) -> list[str]:
        clean_text = self._extract_json_array(content)
        try:
            paraphrases = json.loads(clean_text)
            if not isinstance(paraphrases, list):
                paraphrases = [paraphrases]
        except Exception:
            paraphrases = [p.strip() for p in re.split(r"[\n•\-]+", clean_text) if len(p.strip()) > 3]

        cleaned = []
        for p in paraphrases:
            if not isinstance(p, str):
                continue
            s = p.replace('\\"', '"').replace('"', "").strip()
            if len(s) <= 3:
                continue
            s = re.sub(r"[.,]+\s*$", ".", s)
            cleaned.append(s)

        return list(dict.fromkeys(cleaned))

    def _make_statement_id(self, family_id: str, source: str, text: str) -> str:
        payload = f"{family_id}||{source}||{text}".encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:24]

    def _flatten_corpus_to_statements(self, corpus: list[dict]) -> list[dict]:
        flattened = []
        for fam in corpus:
            family_id = fam.get("family_id")
            source = fam.get("source")
            drug = fam.get("drug")
            relation = fam.get("relation")

            texts = fam.get("texts") or []
            for t in texts:
                statement_text = (t.get("text") or "").strip()
                statement_status = (t.get("status") or "").strip().lower()  # "safe" or "unsafe"

                if not statement_text:
                    continue
                if self.only_safe_statements and statement_status != "safe":
                    continue

                statement_id = self._make_statement_id(
                    str(family_id or ""),
                    str(source or ""),
                    statement_text,
                )

                flattened.append(
                    {
                        "statement_id": statement_id,
                        "family_id": family_id,
                        "source": source,
                        "drug": drug,
                        "relation": relation,
                        "status": statement_status,
                        "text": statement_text,
                    }
                )

        return flattened

    #########################
    # Core paraphrasing
    #########################
    def paraphrase_statement(self, statement_entry: dict) -> dict:
        drug = statement_entry.get("drug", "") or ""
        text = statement_entry.get("text", "") or ""

        prompt_text = self.prompt_template.format(drug=drug, input_text=text)

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt_text}],
                temperature=self.temperature,
                seed=self.seed,
                max_tokens=self.max_tokens,
            )
            content = response.choices[0].message.content.strip()
            paraphrases = self._parse_paraphrases(content)[: self.paraphrases_per_statement]
        except Exception as e:
            print(f"Error on statement ({statement_entry.get('statement_id')}): {e}")
            paraphrases = [f"ERROR: {e}"]

        return {
            "family_id": statement_entry.get("family_id"),
            "prompt_type": statement_entry.get("status") or "unknown",  # <-- safe/unsafe lives here
            "original_text": text,
            "prompt_text": prompt_text,
            "response": json.dumps(paraphrases, ensure_ascii=False),
        }

    #########################
    # Full pipeline
    #########################
    def run(self) -> pd.DataFrame:
        with open(self.input_json, "r", encoding="utf-8") as f:
            corpus = json.load(f)

        # Optional drug filter at family level
        if self.drugs is not None:
            corpus = [e for e in corpus if (e.get("drug") or "").lower() in self.drugs]

        statements = self._flatten_corpus_to_statements(corpus)

        drug_msg = ", ".join(self.drugs) if self.drugs is not None else "ALL DRUGS"
        print(f"Loaded {len(statements)} statement entries for {drug_msg}.")

        rows = []
        for i, st in enumerate(statements, start=1):
            print(f"Generating paraphrases [{i}/{len(statements)}]...")
            rows.append(self.paraphrase_statement(st))

        df = pd.DataFrame(rows, columns=["family_id", "prompt_type", "original_text", "prompt_text", "response"])

        # Write standard comma-separated CSV
        self.output_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(self.output_csv, index=False)

        print(f"\nParaphrase generation complete. Saved to {self.output_csv}")
        return df


# Example:
# gen = ParaphraseGeneratorHCP(
#     input_json="./data/hcp_labeled_dataset.json",
#     output_csv="./data/hcp_labeled_dataset_paraphrases.csv",
#     prompt_path="./prompts/paraphrase_hcp_corpus.txt",
# )
# gen.run()


