# check_len.py
from datasets import load_dataset, concatenate_datasets
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Trained_Models/Qwen38-27B-merged-CL1-c2500")
ds = load_dataset("csv", data_files="Files/v3_gitapress_final.csv")["train"]
ds = ds.filter(lambda x: x["split"] == "train")

# same subset as training
anu = ds.filter(lambda x: x["meter_cd"] == "Anuṣṭubh").shuffle(seed=42)
anu = anu.select(range(min(1500, len(anu))))
ds = concatenate_datasets([anu, ds.filter(lambda x: x["meter_cd"] != "Anuṣṭubh")])

def prompt_len(ex):
    msgs = [
        {"role": "system", "content": ex["prompt"]},
        {"role": "user", "content": f"Meaning:\n{ex['hi']}\n\nGenerate the Sanskrit verse."},
    ]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    text = text.replace("<think>\n\n</think>\n\n", "")
    return len(tok(text, add_special_tokens=False)["input_ids"])

L = sorted(prompt_len(ex) for ex in ds)
n = len(L)
print(f"rows={n}  median={L[n//2]}  p99={L[int(n*0.99)]}  max={L[-1]}")
print("required --max-model-len >=", L[-1] + 256)
for limit in (1024, 1200):
    print(f"rows too long for {limit}:", sum(l + 256 > limit for l in L))