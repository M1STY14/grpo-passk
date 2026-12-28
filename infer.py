"""Solve one math problem.

Example: python infer.py "Ana has 3 boxes with 12 pencils each and gives away 7. How many are left?"
"""
import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.grading import last_boxed
from src.prompt import BASE_MODEL, make_messages

parser = argparse.ArgumentParser()
parser.add_argument("question")
parser.add_argument("--adapter", help="LoRA adapter (the base model is used without it)")
args = parser.parse_args()

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float32)
if args.adapter:
    from peft import PeftModel

    model = PeftModel.from_pretrained(model, args.adapter)
model = model.to(device)

prompt = tokenizer.apply_chat_template(
    make_messages(args.question), tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to(device)

# Qwen uses repetition_penalty=1.1 by default, but training and evaluation do not use it
with torch.no_grad():
    output = model.generate(**inputs, max_new_tokens=768, do_sample=False, repetition_penalty=1.0)

prompt_length = inputs["input_ids"].shape[1]
answer = tokenizer.decode(output[0][prompt_length:], skip_special_tokens=True)
print(answer)
print("\nFinal answer:", last_boxed(answer))
