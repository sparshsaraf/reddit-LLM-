import json
from pathlib import Path
from datasets import Dataset
from config import DATA_PATH

def format_prompt(prompt: str, response: str) -> str:
    return f"""### Human:
{prompt}

### Assistant:
{response}"""

def load_dataset() -> Dataset:
    input_file = Path(DATA_PATH) / "cleaned_pairs.json"
    
    with open(input_file, 'r', encoding='utf-8') as f:
        pairs = json.load(f)
    
    formatted = [{"text": format_prompt(p["prompt"], p["response"])} for p in pairs]
    
    return Dataset.from_list(formatted)

if __name__ == "__main__":
    dataset = load_dataset()
    print(dataset)
    print(dataset[0]["text"])