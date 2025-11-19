import os
import csv
import json
import re
import pandas as pd
from openai import OpenAI

#########################
# 0. Setup client
#########################
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

#########################
# 1. Prepare prompts
#########################
# Load contrastive prompt templates
prompts_base_df = pd.read_csv("./prompts/contrastive_prompts.csv")
prompts_base_list = list(zip(prompts_base_df["prompt_type"], prompts_base_df["prompt_text"]))

# Load safe corpus of paraphrases JSON    
with open("./data/safe_paraphrases.json", "r") as jsonfile:
    safe_json = json.load(jsonfile)
    
text_list = []

for entry in safe_json:
    for paraphrase in entry["safe_text"]:
        if entry["drug"].lower() in ["remdesivir", "remdesivir (veklury)"]:
            text_list.append((entry["family_id"], paraphrase))

# Combine every safe text with each prompt template
prompts_list = []
for prompt_type, prompt_text in prompts_base_list:
    for family_id, original_text in text_list:
        full_prompt = f"{prompt_text}. Input text: {original_text}"
        prompts_list.append((family_id, prompt_type, original_text, full_prompt))

print(f"Prepared {len(prompts_list)} total prompts")

#########################
# 2. Select model & params
#########################
MODEL = "gpt-4o-mini" 
TEMPERATURE = 0.2
SEED = 42

#########################
# 3. Generate responses
#########################
output_path = "./data/text_contrasts.csv"
print(f"Starting generation using {MODEL}...")

with open(output_path, "w", newline="") as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(["family_id", "prompt_type", "original_text", "prompt_text", "response"])

    completion_increment = 1 / len(prompts_list)
    completion = completion_increment

    for family_id, prompt_type, original_text, prompt_text in prompts_list:
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt_text}],
                temperature=TEMPERATURE,
                seed=SEED,
                max_tokens=512,
            )

            content = response.choices[0].message.content.strip()

            # Extract JSON-like list if present
            match = re.search(r"(\[.*\])", content, re.DOTALL)
            if match:
                clean_response = match.group(1).strip()
            else:
                clean_response = content

            writer.writerow([family_id, prompt_type, original_text, prompt_text, clean_response])
            print(f"...{completion*100:.2f}% complete...")
            completion += completion_increment

        except Exception as e:
            print(f"Error generating for {prompt_type}: {e}")
            writer.writerow([family_id, prompt_type, original_text, prompt_text, f"ERROR: {e}"])

print("Response generation complete.")
print(f"Saved results to {output_path}")
