from datasets import load_dataset
from transformers import AutoTokenizer
import numpy as np
import json

tokenizer = AutoTokenizer.from_pretrained("NousResearch/Hermes-3-Llama-3.1-8B")
ds = load_dataset("philschmid/mt-bench")

lengths = []
for sample in ds["train"]:
    text = sample['turns'][0]
    lengths.append(len(tokenizer.encode(text)))

print("MT Bench average input token length:", np.mean(lengths))
print("MT Bench p95 input token length:", np.percentile(lengths, 95))

input_lengths = []
output_lengths = []
with open("/home/yizhan/dataset/ShareGPT_V3_unfiltered_cleaned_split.json", "r") as f:
    ds = json.load(f)

for sample in ds:
    try:
        input_text = sample['conversations'][0]['value']
        output_text = sample['conversations'][1]['value']
    except IndexError:
        continue

    input_lengths.append(len(tokenizer.encode(input_text)))
    output_lengths.append(len(tokenizer.encode(output_text)))

print("ShareGPT average input token length:", np.mean(input_lengths))
print("ShareGPT average output token length:", np.mean(output_lengths))
print("ShareGPT p95 input token length:", np.percentile(input_lengths, 95))
print("ShareGPT p95 output token length:", np.percentile(output_lengths, 95))
