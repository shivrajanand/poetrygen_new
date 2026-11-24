# Qwen training script with meter-weighted custom loss.
# Base: unsloth official Qwen notebook logic + the custom loss from the Phi-4 script.
# LINK: https://www.kaggle.com/notebooks/welcome?src=https://github.com/unslothai/notebooks/blob/main/nb/Kaggle-Qwen3.8_(27B)-Conversational.ipynb&accelerator=nvidiaTeslaT4

import os
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TRANSFORMERS_OFFLINE"] = "0"

import unsloth
from unsloth import FastLanguageModel
import torch
import torch.nn.functional as F
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer
import json
import random
from collections import Counter
from transformers import EarlyStoppingCallback

random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

HYPERPARAMS = {
    "MODEL_NAME": "unsloth/Qwen3.8-27B",
    "MAX_LEN": 918,
    "LOAD_IN_4BIT": True,

    # NOTE: custom loss needs full-vocab logits, so this is more memory hungry
    # than the stock SFT path. If you hit OOM, try BATCH_SIZE=4, GRAD_ACC=8
    # (same effective batch size of 32).
    "BATCH_SIZE": 8,
    "GRAD_ACC": 4,
    "EPOCHS": 10,
    "LR": 0.00024,

    "LOG_STEPS": 10,
    "SAVE_STEPS": 100,
    "SAVE_LIMIT": 3,
    "EVAL_STEPS": 100,

    "WEIGHT_DECAY": 0.00465,
    "WARMUP_RATIO": 0.05,
    "MAX_GRAD_NORM": 1.0,

    "LORA_R": 32,
    "LORA_ALPHA": 64,
    "LORA_DROPOUT": 0.1,

    "ES_THRESHOLD": 0.001,
    "ES_PATIENCE": 5,

    "DATA_FILE_PATH": "/home/shivraj-pg/poetrygen_new/Files/v3_gitapress_final.csv",
    "OUTPUT_DIR": "Trained_Models/Qwen/Qwen38-27B-0shot-CL1",
}

os.makedirs(HYPERPARAMS["OUTPUT_DIR"], exist_ok=True)

# ----------------------------------------------------------------------------------
# Meter <-> id mapping (exact string match, including diacritics)
# ----------------------------------------------------------------------------------
METER_TO_ID = {
    "Anuṣṭubh": 0,
    "Vasantatilakā": 1,
    "Śārdūlavikrīḍita": 2,
    "Indravajrā": 3,
    "Sragdharā": 4,
    "Vaṃśastha": 5,
    "Śikhariṇī": 6,
    "Upendravajrā": 7,
    "Mālinī": 8,
    "Śālinī": 9,
}
ID_TO_METER = {v: k for k, v in METER_TO_ID.items()}
NUM_METERS = len(METER_TO_ID)  # M = 10

# ----------------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------------
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=HYPERPARAMS["MODEL_NAME"],
    max_seq_length=HYPERPARAMS["MAX_LEN"],
    load_in_4bit=HYPERPARAMS["LOAD_IN_4BIT"],
    full_finetuning=False,
)

model = FastLanguageModel.get_peft_model(
    model,
    finetune_vision_layers=False,      # Turn off for just text!
    finetune_language_layers=True,     # Should leave on!
    finetune_attention_modules=True,   # Reaches the linear_attn (gated delta) modules too
    finetune_mlp_modules=True,         # Should leave on always!

    r=HYPERPARAMS["LORA_R"],
    lora_alpha=HYPERPARAMS["LORA_ALPHA"],
    lora_dropout=HYPERPARAMS["LORA_DROPOUT"],
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=3407,
)

# We pad per-batch ourselves (packing is disabled, see below)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token

# If `tokenizer` is a processor wrapper, use the underlying text tokenizer for encoding.
text_tok = getattr(tokenizer, "tokenizer", tokenizer)

# ----------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------
ds = load_dataset('csv', data_files=HYPERPARAMS["DATA_FILE_PATH"])["train"]

train_ds = ds.filter(lambda x: x["split"] == "train")
val_ds = ds.filter(lambda x: x["split"] == "val")
print(f"Train: {len(train_ds)}")
print(f"Val: {len(val_ds)}")

train_dist = Counter(train_ds["meter_cd"])
val_dist = Counter(val_ds["meter_cd"])
print("Train distribution:")
for meter, count in sorted(train_dist.items()):
    print(f"{meter}: {count}")
print("\nValidation distribution:")
for meter, count in sorted(val_dist.items()):
    print(f"{meter}: {count}")

# Every meter in train/val must have an id
unknown_train = [m for m in train_dist if m not in METER_TO_ID]
unknown_val = [m for m in val_dist if m not in METER_TO_ID]
if unknown_train or unknown_val:
    raise ValueError(
        f"meter_cd values not in METER_TO_ID -> train: {unknown_train}, val: {unknown_val}. "
        f"Fix METER_TO_ID (exact string match, including diacritics)."
    )

# ----------------------------------------------------------------------------------
# Meter weights: w_m ∝ 1/sqrt(N_m), normalised so mean over PRESENT meters = 1
# (works for the full 10-meter dataset and for a single-meter subset)
# ----------------------------------------------------------------------------------
meter_counts = Counter(train_ds["meter_cd"])
present_meters = [m for m in METER_TO_ID if meter_counts.get(m, 0) > 0]

weights_raw = {m: 1.0 / (meter_counts[m] ** 0.5) for m in present_meters}
mean_raw = sum(weights_raw.values()) / len(present_meters)
meter_weights = {m: weights_raw[m] / mean_raw for m in present_meters}
for m in METER_TO_ID:                     # absent meters: neutral weight (never used in train)
    meter_weights.setdefault(m, 1.0)

print("--------------------------------------------------------------------------------------")
print(f"{'Meter':<20}{'Count':<10}{'Weight':<10}")
print("-" * 50)
for meter_name, meter_id in sorted(METER_TO_ID.items(), key=lambda kv: kv[1]):
    print(f"{meter_name:<20}{meter_counts.get(meter_name, 0):<10}{meter_weights[meter_name]:<10.4f}")
print("-" * 50)
print(f"Mean weight over present meters (should be 1.0): "
      f"{sum(meter_weights[m] for m in present_meters) / len(present_meters):.6f}")
print("--------------------------------------------------------------------------------------")

# Ordered tensor, index == meter_id
meter_weight_tensor = torch.ones(NUM_METERS, dtype=torch.float32)
for meter_name, meter_id in METER_TO_ID.items():
    meter_weight_tensor[meter_id] = meter_weights[meter_name]

# ----------------------------------------------------------------------------------
# Tokenisation + label masking (replaces train_on_responses_only)
# ----------------------------------------------------------------------------------
THINK_STUB = "<think>\n\n</think>\n\n"
n_truncated = 0


def format_and_tokenize(example):
    global n_truncated

    system_msg = {"role": "system", "content": example["prompt"]}
    user_msg = {"role": "user", "content": f"Meaning:\n{example['hi']}\n\nGenerate the Sanskrit verse."}
    assistant_msg = {"role": "assistant", "content": example["sa"]}

    # Same formatting as the working script (thinking off, empty think stub stripped)
    full_text = tokenizer.apply_chat_template(
        [system_msg, user_msg, assistant_msg],
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
        preserve_thinking=False,
    ).replace(THINK_STUB, "")

    prompt_text = tokenizer.apply_chat_template(
        [system_msg, user_msg],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
        preserve_thinking=False,
    ).replace(THINK_STUB, "")

    if not full_text.startswith(prompt_text):
        raise ValueError(
            "Prompt text is not a string prefix of the full conversation text. "
            "Chat template mismatch — inspect this example before training.\n"
            f"PROMPT: {prompt_text!r}\nFULL: {full_text!r}"
        )

    # Tokenise prompt and response separately so the mask boundary is exact.
    response_text = full_text[len(prompt_text):]
    prompt_ids = text_tok(prompt_text, add_special_tokens=False)["input_ids"]
    response_ids = text_tok(response_text, add_special_tokens=False)["input_ids"]

    input_ids = prompt_ids + response_ids
    labels = [-100] * len(prompt_ids) + response_ids   # loss only on the assistant reply

    if len(input_ids) > HYPERPARAMS["MAX_LEN"]:
        n_truncated += 1
        input_ids = input_ids[:HYPERPARAMS["MAX_LEN"]]
        labels = labels[:HYPERPARAMS["MAX_LEN"]]

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
        "meter_id": METER_TO_ID[example["meter_cd"]],
    }


keep_cols = ["input_ids", "attention_mask", "labels", "meter_id"]

train_ds_tok = train_ds.map(format_and_tokenize, batched=False)
val_ds_tok = val_ds.map(format_and_tokenize, batched=False)
print(f"Truncated examples (train+val): {n_truncated}")

train_ds_tok = train_ds_tok.remove_columns([c for c in train_ds_tok.column_names if c not in keep_cols])
val_ds_tok = val_ds_tok.remove_columns([c for c in val_ds_tok.column_names if c not in keep_cols])

# Sanity check: show exactly which tokens are trained on
print("--------------------------------------------------------------------------------------")
for idx in random.sample(range(len(train_ds_tok)), k=min(3, len(train_ds_tok))):
    row = train_ds_tok[idx]
    trained = [t for t, l in zip(row["input_ids"], row["labels"]) if l != -100]
    print(f"meter: {ID_TO_METER[row['meter_id']]} (id={row['meter_id']})")
    print(f"total tokens: {len(row['input_ids'])} | trained tokens: {len(trained)}")
    print("TRAINED TEXT:", repr(text_tok.decode(trained)))
    print()
print("--------------------------------------------------------------------------------------")

# ----------------------------------------------------------------------------------
# Collator (pads per batch, carries meter_ids through)
# ----------------------------------------------------------------------------------
class MeterWeightedCollator:
    def __init__(self, tokenizer):
        self.pad_id = tokenizer.pad_token_id

    def __call__(self, features):
        max_len = max(len(f["input_ids"]) for f in features)

        batch_input_ids, batch_attention_mask, batch_labels, batch_meter_ids = [], [], [], []
        for f in features:
            pad_n = max_len - len(f["input_ids"])
            batch_input_ids.append(f["input_ids"] + [self.pad_id] * pad_n)
            batch_attention_mask.append(f["attention_mask"] + [0] * pad_n)
            batch_labels.append(f["labels"] + [-100] * pad_n)
            batch_meter_ids.append(f["meter_id"])

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
            "meter_ids": torch.tensor(batch_meter_ids, dtype=torch.long),
        }

# ----------------------------------------------------------------------------------
# Trainer with meter-weighted loss
#   L_i^CE = (1/T_i) * sum_t CE_{i,t}      (mean over response tokens of sequence i)
#   L_i    = w_{m_i} * L_i^CE
#   L      = mean_i L_i
# ----------------------------------------------------------------------------------
class MeterWeightedSFTTrainer(SFTTrainer):
    def __init__(self, *args, meter_weight_tensor=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.meter_weight_tensor = meter_weight_tensor

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        meter_ids = inputs.pop("meter_ids")
        labels = inputs["labels"]

        # No labels passed -> model returns raw logits (we compute the loss ourselves)
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
        )
        logits = outputs.logits  # [B, T, V]

        # Standard causal-LM shift
        shift_logits = logits[:, :-1, :]
        shift_labels = labels[:, 1:]
        B = shift_labels.size(0)

        # Only run CE on response positions (saves a lot of memory vs full [B, T, V] float32)
        valid = shift_labels != -100                      # [B, T-1]
        tok_logits = shift_logits[valid].float()          # [N, V]
        tok_labels = shift_labels[valid]                  # [N]
        tok_loss = F.cross_entropy(tok_logits, tok_labels, reduction="none")  # [N]

        # Per-sequence mean over its own response tokens
        row_idx = torch.arange(B, device=valid.device).unsqueeze(1).expand_as(valid)[valid]
        seq_sum = torch.zeros(B, device=tok_loss.device, dtype=tok_loss.dtype).index_add_(0, row_idx, tok_loss)
        seq_cnt = valid.sum(dim=1).clamp_min(1).to(tok_loss.dtype)
        sequence_loss = seq_sum / seq_cnt                 # [B]

        # w_{m_i}
        weights = self.meter_weight_tensor.to(sequence_loss.device, sequence_loss.dtype)[meter_ids.to(sequence_loss.device)]

        loss = (sequence_loss * weights).mean()

        return (loss, outputs) if return_outputs else loss


trainer = MeterWeightedSFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_ds_tok,
    eval_dataset=val_ds_tok,
    data_collator=MeterWeightedCollator(tokenizer),
    meter_weight_tensor=meter_weight_tensor,
    callbacks=[EarlyStoppingCallback(
        early_stopping_patience=HYPERPARAMS["ES_PATIENCE"],
        early_stopping_threshold=HYPERPARAMS["ES_THRESHOLD"],
    )],
    args=SFTConfig(
        output_dir=HYPERPARAMS["OUTPUT_DIR"],

        per_device_train_batch_size=HYPERPARAMS["BATCH_SIZE"],
        per_device_eval_batch_size=HYPERPARAMS["BATCH_SIZE"],
        gradient_accumulation_steps=HYPERPARAMS["GRAD_ACC"],
        num_train_epochs=HYPERPARAMS["EPOCHS"],

        learning_rate=HYPERPARAMS["LR"],
        lr_scheduler_type="cosine",
        warmup_ratio=HYPERPARAMS["WARMUP_RATIO"],
        weight_decay=HYPERPARAMS["WEIGHT_DECAY"],
        max_grad_norm=HYPERPARAMS["MAX_GRAD_NORM"],

        logging_steps=HYPERPARAMS["LOG_STEPS"],
        logging_strategy="steps",
        logging_dir=HYPERPARAMS["OUTPUT_DIR"] + "/runs",
        report_to="tensorboard",

        save_steps=HYPERPARAMS["SAVE_STEPS"],
        save_total_limit=HYPERPARAMS["SAVE_LIMIT"],

        eval_strategy="steps",
        eval_steps=HYPERPARAMS["EVAL_STEPS"],
        # Don't accumulate huge [B, T, V] logits across eval batches
        prediction_loss_only=True,

        bf16=True,
        fp16=False,

        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        # max_steps=10,
        optim="adamw_8bit",
        seed=3407,

        # Keep the `meter_id` column so it reaches the collator
        remove_unused_columns=False,
        # Packing MUST be off: each sequence needs exactly one meter_id
        packing=False,
        # Dataset is already tokenized + labelled above
        dataset_kwargs={"skip_prepare_dataset": True},
    ),
)

# NOTE: train_on_responses_only is intentionally NOT used — label masking is done
# in format_and_tokenize() above.

trainer.train(resume_from_checkpoint="/home/shivraj-pg/poetrygen_new/Trained_Models/Qwen/Qwen38-27B-0shot-CL1/checkpoint-2500")

trainer.save_model(HYPERPARAMS["OUTPUT_DIR"] + "/final_model")
tokenizer.save_pretrained(HYPERPARAMS["OUTPUT_DIR"] + "/final_model")

print("BEST MODEL STATS")
print(trainer.state.best_model_checkpoint)
print(trainer.state.best_metric)

essential_config = {
    "HYPER-PARAMETERS": HYPERPARAMS,
    "TRAIN_DATASET_LEN": len(train_ds_tok),
    "VAL_DATASET_LEN": len(val_ds_tok),
    "METER_TO_ID": METER_TO_ID,
    "METER_COUNTS_TRAIN": {m: meter_counts.get(m, 0) for m in METER_TO_ID},
    "METER_WEIGHTS": meter_weights,
    "best_model": {
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "best_model_metric": trainer.state.best_metric,
    },
}

with open(HYPERPARAMS["OUTPUT_DIR"] + "/essential_config.json", "w", encoding="utf-8") as f:
    json.dump(essential_config, f, indent=4, default=str, ensure_ascii=False)