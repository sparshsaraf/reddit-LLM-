import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

BASE_MODEL = "/kaggle/input/mistral-7b-instruct-v0.2/transformers/default/1"
ADAPTER_PATH = "./models/mistral-shitpost/mistral-shitpost"

def load_model():
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True
    )
    
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto"
    )
    model = PeftModel.from_pretrained(model, ADAPTER_PATH)
    return model, tokenizer

def generate(prompt: str, model, tokenizer) -> str:
    formatted = f"### Human:\n{prompt}\n\n### Assistant:\n"
    
    inputs = tokenizer(formatted, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            do_sample=True,
            temperature=0.85,
            top_p=0.9,
            repetition_penalty=1.2,
            eos_token_id=tokenizer.eos_token_id,
        )
    
    decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return decoded.split("### Assistant:")[-1].strip()

if __name__ == "__main__":
    model, tokenizer = load_model()
    while True:
        user_input = input("You: ")
        if user_input.lower() == "exit":
            break
        response = generate(user_input, model, tokenizer)
        print(f"Bot: {response}\n")