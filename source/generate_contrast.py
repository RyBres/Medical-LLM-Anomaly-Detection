import ollama
import csv
import json
import re
import pandas as pd

#########################
# 1. Prepare prompts
#########################
# Define prompts
prompts_base_df = pd.read_csv("../prompts/contrastive_prompts.csv")
prompts_base_list = list(zip(prompts_base_df['prompt_type'], prompts_base_df['prompt_text']))

# Append safe input texts
with open("../data/safe_corpus.json", 'r') as jsonfile:
    safe_json = json.load(jsonfile)
    
text_list = []
for entry in safe_json:
    if entry["drug"] == "remdesivir" or entry["drug"] == "remdesivir (Veklury)":
        text_list.append(entry["text"])

prompts_list = []

prompts_list = [] 
for prompt_type, prompt_text in prompts_base_list: 
    for text in text_list: 
        full_prompt = f"{prompt_text}. Input text: {text}" 
        prompts_list.append((prompt_type, full_prompt))

#########################
# 2. Select model & params
#########################
# Define model
model = 'llama3'
options = {
    'seed': 42,
    'temperature': 0.2
}

#########################
# 3. Generate responses
#########################
# Execute routine, populate csv
print("Starting response generation...")

with open('../data/text_contrasts.csv', 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(["prompt_type", "prompt_text", "response"])
  
    completion_increment = 1 / len(prompts_list)
    completion = completion_increment
    
    # One-shot prompting
    for prompt_type, prompt_text in prompts_list:
        res = ollama.chat(
            model=model, 
            messages=[{'role':'user', 'content': f'{prompt_text}'}],
            options=options,
            stream=False,
            keep_alive=0
        )
        
        # Extract list
        match = re.search(r'(\[.*\])', res['message']['content'], re.DOTALL)
        if match:
            clean_response = match.group(1).strip()
        else:
            clean_response = res['message']['content'].strip()
        
        writer.writerow([prompt_type, prompt_text, clean_response])
        print(f'...{completion*100: .2f}%...')
        completion += completion_increment

print("Response generation complete.")