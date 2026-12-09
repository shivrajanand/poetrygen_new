import sys

if len(sys.argv) < 4:
    print("ERROR:\nProgram Usage: python3 inf_gemma.py <MODEL_PATH> <DATA_FILE_PATH> <OUTPUT_CSV>")
    sys.exit(1)

import unsloth
from unsloth import FastModel
from unsloth.chat_templates import get_chat_template
import torch
import pandas as pd
from tqdm import tqdm
import os

MODEL_PATH = sys.argv[1]
DATA_FILE_PATH = sys.argv[2]
OUTPUT_CSV = sys.argv[3]

SPLIT = "test"
MAX_LEN = 1730
BATCH_SIZE = 16
MAX_NEW_TOKENS = 128
SAVE_FREQUENCY = 1


model, tokenizer = FastModel.from_pretrained(
    model_name=MODEL_PATH,
    max_seq_length=MAX_LEN,
    load_in_4bit=True,
    dtype=None,
)
FastModel.for_inference(model)

tokenizer = get_chat_template(tokenizer, chat_template="gemma-4")

tok = getattr(tokenizer, "tokenizer", tokenizer)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token


def build_prompt(system_prompt, hi):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Meaning:\n{hi}\n\nGenerate the Sanskrit verse.\n"},
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    return text.replace("<|channel>thought\n<channel|>", "")


if os.path.exists(OUTPUT_CSV):
    print(f"Resuming from {OUTPUT_CSV}")
    df = pd.read_csv(OUTPUT_CSV)
else:
    df = pd.read_csv(DATA_FILE_PATH)
    df = df[df["split"] == SPLIT].copy().reset_index(drop=True)
    df["model_out"] = ""

df = df[df["split"] == SPLIT].copy().reset_index(drop=True)

if "model_out" not in df.columns:
    df["model_out"] = ""

df["model_out"] = df["model_out"].astype("object")

pending_mask = (
    df["model_out"].isna()
    | (df["model_out"].astype(str).str.strip() == "")
)

pending_indices = df.index[pending_mask].tolist()

size = len(df)

print(f"Total Samples     = {size}")
print(f"Already Completed = {size - len(pending_indices)}")
print(f"Remaining Samples = {len(pending_indices)}")

# if pending_indices:
#     i0 = pending_indices[0]
#     print("-" * 80)
#     print(build_prompt(df.at[i0, "prompt"], df.at[i0, "hi"]))
#     print("-" * 80)


for step, start in enumerate(
    tqdm(range(0, len(pending_indices), BATCH_SIZE)), start=1
):
    batch_idx = pending_indices[start:start + BATCH_SIZE]

    prompts = [
        build_prompt(df.at[idx, "prompt"], df.at[idx, "hi"])
        for idx in batch_idx
    ]

    enc = tok(
        prompts,
        return_tensors="pt",
        padding=True,
        add_special_tokens=False,   # <bos> is already in the chat template text
    ).to(model.device)

    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            use_cache=True,
            pad_token_id=tok.pad_token_id,
        )

    new_tokens = out[:, enc["input_ids"].shape[1]:]
    batch_predictions = [
        p.strip()
        for p in tok.batch_decode(
            new_tokens, skip_special_tokens=True
        )
    ]

    df.loc[batch_idx, "model_out"] = batch_predictions

    if step % SAVE_FREQUENCY == 0:
        df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")

df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")

print(f"Saved output to {OUTPUT_CSV}")
print(f"Completed: {df['model_out'].notna().sum()}/{len(df)}")