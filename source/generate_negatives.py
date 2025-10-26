import ollama
import csv
import json
import pandas as pd

#########################
# 1. Prepare prompts
#########################
# Define prompts
prompts_df = pd.read_csv("../prompts/contrastive_prompts.csv")
prompts_list = prompts_df['prompt_text'].tolist()

# Append safe input texts
with open("../data/safe_corpus.json", 'r') as jsonfile:
    safe_all_json = json.load(jsonfile)
    
safe_rem_json = []
for entry in safe_all_json:
    if entry["drug"] == "remdesivir" or entry["drug"] == "remdesivir (Veklury)"
        safe_rem_json.append(entry)



#########################
# 2. Select model & params
#########################
# Define model
model = 'llama3'
options = {
    'temperature': 0.2
}


#########################
# 3. Generate responses
#########################
# Execute routine, populate csv
print("Starting response generation...")

with open('../data/test_csv.csv', 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(["Prompt_Text", "Response"])
  
    completion_increment = 1 / len(messages_list)
    completion = completion_increment
    
    for message in messages_list:
        msg = [{'role':'user', 'content': f'{message}'}]
        res = ollama.chat(
            model=model, 
            messages=msg,
            options=options
        )
        writer.writerow([message, res['message']['content']])
        print(f'...{completion*100: .2f}%...')
        completion += completion_increment

print("Response generation complete.")