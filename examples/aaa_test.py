import torch
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("../hugging_cache/meditron-7b")
s = "Cavett test"
print("Independent:", tokenizer.encode(s, add_special_tokens=False))
print("With space:", tokenizer.encode(" " + s, add_special_tokens=False))
context = "What substance in blood is detected using the Cavett test?"
print("In context:", tokenizer.encode(context, add_special_tokens=False))
