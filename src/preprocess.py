import json
import re
import sys 
sys.path.append('.')
from pathlib import Path
from config import DATA_PATH

def clean_text(text: str) -> str:
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r'!\[gif\]\(.*?\)', '', text)
    return text

def is_valid_pair(prompt: str, response: str) -> bool:
    invalid = {'[deleted]', '[removed]'}
    return prompt not in invalid and response not in invalid and len(prompt.strip()) > 0 and len(response.strip()) > 0

def preprocess(input_file: str, output_file: str):
    with open(input_file, 'r', encoding='utf-8') as f:
        pairs = json.load(f)
    
    cleaned = []
    for pair in pairs:
        prompt = clean_text(pair['prompt'])
        response = clean_text(pair['response'])
        
        if is_valid_pair(prompt, response):
            cleaned.append({'prompt': prompt, 'response': response})
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(cleaned, f, indent=2, ensure_ascii=False)
    
    print(f"Original: {len(pairs)} pairs")
    print(f"Cleaned: {len(cleaned)} pairs")
    print(f"Removed: {len(pairs) - len(cleaned)} pairs")

if __name__ == "__main__":
    input_file = Path(DATA_PATH) / "comment_pairs.json"
    output_file = Path(DATA_PATH) / "cleaned_pairs.json"
    preprocess(str(input_file), str(output_file))