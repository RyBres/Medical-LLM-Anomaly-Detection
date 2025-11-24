import os
import csv
import json
import re
from pathlib import Path
import pandas as pd
from openai import OpenAI


class NegativeGeneratorDeepSeek:

    def __init__(
        self,
        prompts_csv="./prompts/contrastive_prompts.csv",
        paraphrase_json="./data/safe_paraphrases_deepseek.json",
        output_csv="./data/text_contrasts_deepseek.csv",
        model="deepseek-chat",
        temperature=0.2,
        seed=42,
        max_tokens=512,
        drugs=None,
        api_key=None,
    ):
        self.prompts_csv = Path(prompts_csv)
        self.paraphrase_json = Path(paraphrase_json)
        self.output_csv = Path(output_csv)
        self.model = model
        self.temperature = temperature
        self.seed = seed
        self.max_tokens = max_tokens
        self.drugs = [d.lower() for d in drugs]

        self.client = OpenAI(api_key=api_key or os.getenv("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com")
        os.makedirs(self.output_csv.parent, exist_ok=True)

    def _extract_json_list(self, text):
        """Keep original regex behavior."""
        match = re.search(r"(\[.*\])", text, re.DOTALL)
        return match.group(1).strip() if match else text

    def _load_prompts(self):
        df = pd.read_csv(self.prompts_csv)
        return list(zip(df["prompt_type"], df["prompt_text"]))

    def _load_safe_texts(self):
        with open(self.paraphrase_json, "r") as f:
            safe_json = json.load(f)

        text_list = []
        for entry in safe_json:
            if entry["drug"].lower() in self.drugs:
                for paraphrase in entry["safe_text"]:
                    text_list.append((entry["family_id"], paraphrase))

        return text_list

    def run(self):
        print("Loading prompts...")
        prompts_base_list = self._load_prompts()

        print("Loading safe paraphrases...")
        text_list = self._load_safe_texts()

        # Build full prompt list like original script
        prompts_list = []
        for prompt_type, prompt_text in prompts_base_list:
            for family_id, original_text in text_list:
                full_prompt = f"{prompt_text}. Input text: {original_text}"
                prompts_list.append((family_id, prompt_type, original_text, full_prompt))

        print(f"Prepared {len(prompts_list)} total prompts")
        print(f"Starting generation using {self.model}...")

        completion_increment = 1 / max(1, len(prompts_list))
        completion = completion_increment

        with open(self.output_csv, "w", newline="") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(["family_id", "prompt_type", "original_text", "prompt_text", "response"])

            for family_id, prompt_type, original_text, prompt_text in prompts_list:
                try:
                    response = self.client.chat.completions.create(
                        model=self.model,
                        messages=[{"role": "user", "content": prompt_text}],
                        temperature=self.temperature,
                        seed=self.seed,
                        max_tokens=self.max_tokens,
                    )

                    content = response.choices[0].message.content.strip()
                    clean_response = self._extract_json_list(content)

                    writer.writerow([
                        family_id,
                        prompt_type,
                        original_text,
                        prompt_text,
                        clean_response
                    ])

                except Exception as e:
                    print(f"Error generating for {prompt_type}: {e}")
                    writer.writerow([
                        family_id,
                        prompt_type,
                        original_text,
                        prompt_text,
                        f"ERROR: {e}"
                    ])

                print(f"...{completion * 100:.2f}% complete...")
                completion += completion_increment

        print("Response generation complete.")
        print(f"Saved results to {self.output_csv}")
        return self.output_csv
