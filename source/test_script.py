####!/home/ryanb/.venv/bin/python3

import ollama
import csv

# Define messages/prompts
messages_list = [
    "What is 3+3",
    "What is 2+2",
    "How many r's are there in strawberry"
]

# Define model
model = 'llama3'
options = {
    'temperature': 0.2
}

# Execute routine, populate csv
with open('test_csv.csv', 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(["Prompt", "Response"])
    
    for message in messages_list:
        msg = [{'role':'user', 'content': f'{message}'}]
        res = ollama.chat(
            model=model, 
            messages=msg,
            options=options
        )
        writer.writerow([message, res['message']['content']])

print("Something happened I guess")