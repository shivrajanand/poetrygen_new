import sys
import os

if len(sys.argv) < 4:
    print(
        "ERROR:\n"
        "Usage: python3 inf_eka.py <MODEL_PATH> <DATA_FILE_PATH> <OUTPUT_CSV>"
    )
    sys.exit(1)

import torch
import pandas as pd
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_PATH = sys.argv[1]
DATA_FILE_PATH = sys.argv[2]
OUTPUT_CSV = sys.argv[3]

SPLIT = "test"
BATCH_SIZE = 8
MAX_NEW_TOKENS = 4096      # model card uses 4096; the model thinks before answering
DO_SAMPLE = False           # model card: temperature=0.7, top_p=1.0
TEMPERATURE = 0.7
TOP_P = 1.0
SAVE_FREQUENCY = 1


# --------------------------------------------------
# Load model and tokenizer (bf16, NO bitsandbytes)
# --------------------------------------------------

print(f"Loading model: {MODEL_PATH}")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True,
)

# ~26B params -> ~53 GB in bf16.
# "auto" shards across all GPUs visible to the process, so do NOT restrict
# CUDA_VISIBLE_DEVICES to a single small GPU. If you have one 80 GB GPU,
# replace "auto" with {"": 0}.
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True,
    dtype=torch.bfloat16,
    device_map="auto",
)
model.eval()

tokenizer.padding_side = "left"
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


# --------------------------------------------------
# Prompt builder
# --------------------------------------------------

def build_prompt(system_prompt, hi):
    messages = [
        {
            "role": "user",
            "content": (
                f"Instructions:\n{system_prompt}\n\n"
                f"Meaning:\n{hi}\n\n"
                "Generate the Sanskrit verse."
            ),
        }
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def clean(text):
    for tok in tokenizer.all_special_tokens:
        text = text.replace(tok, "")
    return text.strip()


def split_output(raw):
    """
    The prompt already ends with <think>, so the generated text is:
        <thinking...></think><final answer>
    Returns (thinking, answer). answer is None if </think> never appeared
    (the model ran out of tokens while still thinking).
    """
    if "</think>" not in raw:
        return clean(raw), None
    thinking, answer = raw.split("</think>", 1)
    return clean(thinking), clean(answer)


# --------------------------------------------------
# Load dataset / resume
# --------------------------------------------------

if os.path.exists(OUTPUT_CSV):
    print(f"Resuming from {OUTPUT_CSV}")
    df = pd.read_csv(OUTPUT_CSV)
else:
    df = pd.read_csv(DATA_FILE_PATH)
    df = df[df["split"] == SPLIT].copy().reset_index(drop=True)
    df["model_out"] = ""
    df["thinking"] = ""

for col in ("model_out", "thinking"):
    if col not in df.columns:
        df[col] = ""
    df[col] = df[col].astype("object")

pending_mask = (
    df["model_out"].isna()
    | (df["model_out"].astype(str).str.strip() == "")
)
pending_indices = df.index[pending_mask].tolist()

size = len(df)
print(f"Total Samples     = {size}")
print(f"Already Completed = {size - len(pending_indices)}")
print(f"Remaining Samples = {len(pending_indices)}")


# --------------------------------------------------
# Inference
# --------------------------------------------------

gen_kwargs = dict(
    max_new_tokens=MAX_NEW_TOKENS,
    use_cache=True,
    pad_token_id=tokenizer.pad_token_id,
)
if DO_SAMPLE:
    gen_kwargs.update(do_sample=True, temperature=TEMPERATURE, top_p=TOP_P)
else:
    gen_kwargs.update(do_sample=False)

input_device = next(model.parameters()).device

for step, start in enumerate(
    tqdm(range(0, len(pending_indices), BATCH_SIZE)),
    start=1,
):
    batch_idx = pending_indices[start:start + BATCH_SIZE]

    prompts = [
        build_prompt(df.at[idx, "prompt"], df.at[idx, "hi"])
        for idx in batch_idx
    ]

    enc = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        add_special_tokens=False,   # chat template already adds <BOS>
    ).to(input_device)

    if step == 1:
        print("\n--- Formatted Prompt (first sample) ---")
        print(prompts[0])
        print("--- Input tokens:", enc["attention_mask"][0].sum().item(), "---\n")

    with torch.inference_mode():
        out = model.generate(**enc, **gen_kwargs)

    new_tokens = out[:, enc["input_ids"].shape[1]:]

    # keep special tokens so </think> survives; strip them ourselves
    raws = tokenizer.batch_decode(new_tokens, skip_special_tokens=False)

    for idx, raw in zip(batch_idx, raws):
        thinking, answer = split_output(raw)
        df.at[idx, "thinking"] = thinking
        # mark truncated rows so a resume doesn't loop on them forever;
        # rerun those with a larger MAX_NEW_TOKENS if there are many
        df.at[idx, "model_out"] = answer if answer else "[TRUNCATED]"

    if step % SAVE_FREQUENCY == 0:
        df.to_csv(OUTPUT_CSV, index=False)


# --------------------------------------------------
# Final save
# --------------------------------------------------

df.to_csv(OUTPUT_CSV, index=False)

completed = (
    df["model_out"].notna()
    & (df["model_out"].astype(str).str.strip() != "")
    & (df["model_out"] != "[TRUNCATED]")
).sum()
truncated = (df["model_out"] == "[TRUNCATED]").sum()

print(f"Saved output to {OUTPUT_CSV}")
print(f"Completed: {completed}/{len(df)}  |  Truncated (no </think>): {truncated}")