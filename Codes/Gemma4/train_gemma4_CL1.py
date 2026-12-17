# Gemma-4-31B LoRA SFT with meter-weighted, length-normalised cross-entropy.
#   L_i^CE = (1/T_i) * sum_t CE_{i,t}      (T_i = number of response tokens)
#   L_i    = w_{m_i} * L_i^CE
#   L_batch = mean_i L_i
# Usage: python train_gemma4_meter_weighted.py MAX_LEN BATCH_SIZE GRAD_ACC DATA_CSV OUTPUT_DIR

import os
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TRANSFORMERS_OFFLINE"] = "0"

import unsloth
from unsloth import FastModel
import torch
import torch.nn as nn
from datasets import load_dataset
from unsloth.chat_templates import get_chat_template
from trl import SFTConfig, SFTTrainer
from transformers import EarlyStoppingCallback
from transformers.trainer_pt_utils import LengthGroupedSampler
import json
import random
import sys
from collections import Counter

random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

HYPERPARAMS = {
    "MODEL_NAME": "unsloth/gemma-4-31B-it",
    "MAX_LEN": int(sys.argv[1]),  # based on token length analysis
    "LOAD_IN_4BIT": True,
    "BATCH_SIZE": int(sys.argv[2]),
    "GRAD_ACC": int(sys.argv[3]),
    "EPOCHS": 5,
    "LR": 2.4e-4,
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

    "DATA_FILE_PATH": sys.argv[4],
    "OUTPUT_DIR": sys.argv[5],
}

print(json.dumps(HYPERPARAMS, indent=4, default=str))

os.makedirs(HYPERPARAMS["OUTPUT_DIR"], exist_ok=True)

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
NUM_METERS = len(METER_TO_ID)

print(ID_TO_METER)
print(NUM_METERS)

model, tokenizer = FastModel.from_pretrained(
    model_name=HYPERPARAMS["MODEL_NAME"],
    dtype=None,
    max_seq_length=HYPERPARAMS["MAX_LEN"],
    load_in_4bit=HYPERPARAMS["LOAD_IN_4BIT"],
    full_finetuning=False,
)

model = FastModel.get_peft_model(
    model,
    finetune_vision_layers=False,
    finetune_language_layers=True,
    finetune_attention_modules=True,
    finetune_mlp_modules=True,

    r=HYPERPARAMS["LORA_R"],
    lora_alpha=HYPERPARAMS["LORA_ALPHA"],
    lora_dropout=HYPERPARAMS["LORA_DROPOUT"],
    bias="none",
    random_state=3407,
)

tokenizer = get_chat_template(tokenizer, chat_template="gemma-4")

# Gemma 4 loaders may return a multimodal processor; use the underlying text
# tokenizer for raw tokenization / pad id (falls back to tokenizer itself).
text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
if text_tokenizer.pad_token_id is None:
    text_tokenizer.pad_token = text_tokenizer.eos_token

# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
ds = load_dataset("csv", data_files=HYPERPARAMS["DATA_FILE_PATH"])["train"]

train_ds = ds.filter(lambda x: x["split"] == "train")
val_ds = ds.filter(lambda x: x["split"] == "val")
print(f"Train: {len(train_ds)}")
print(f"Val: {len(val_ds)}")

unique_meters_train = sorted(set(train_ds["meter_cd"]))
print("-" * 86)
print("Unique meter_cd values found in TRAIN split:")
for m in unique_meters_train:
    print(f"  '{m}'")
print("-" * 86)

unknown_meters = [m for m in unique_meters_train if m not in METER_TO_ID]
if unknown_meters:
    raise ValueError(
        f"Found meter_cd values in the training split that are not in METER_TO_ID: {unknown_meters}. "
        f"Fix METER_TO_ID (exact string match, including diacritics) before proceeding."
    )

unknown_val_meters = [m for m in set(val_ds["meter_cd"]) if m not in METER_TO_ID]
if unknown_val_meters:
    raise ValueError(f"Found meter_cd values in the val split not in METER_TO_ID: {unknown_val_meters}")

val_dist = Counter(val_ds["meter_cd"])

# ----------------------------------------------------------------------------
# Meter weights: w_raw = 1/sqrt(N_m), normalised to mean 1.0
# ----------------------------------------------------------------------------
meter_counts = Counter(train_ds["meter_cd"])

weights_raw = {}
for meter_name in METER_TO_ID:
    n_m = meter_counts.get(meter_name, 0)
    if n_m <= 0:
        raise ValueError(
            f"Meter '{meter_name}' has zero examples in the training split; "
            f"1/sqrt(N_m) is undefined. Check METER_TO_ID / the dataset."
        )
    weights_raw[meter_name] = 1.0 / (n_m ** 0.5)

mean_raw = sum(weights_raw.values()) / NUM_METERS
meter_weights = {m: (weights_raw[m] / mean_raw) for m in METER_TO_ID}

print("-" * 86)
print(f"{'Meter':<20}{'Train':<10}{'Val':<10}{'Weight':<10}")
print("-" * 50)
for meter_name, meter_id in sorted(METER_TO_ID.items(), key=lambda kv: kv[1]):
    print(f"{meter_name:<20}{meter_counts.get(meter_name, 0):<10}{val_dist.get(meter_name, 0):<10}{meter_weights[meter_name]:<10.4f}")
print("-" * 50)
print(f"Mean weight (should be 1.0): {sum(meter_weights.values()) / NUM_METERS:.6f}")
print("-" * 86)

meter_weight_tensor = torch.zeros(NUM_METERS, dtype=torch.float32)
for meter_name, meter_id in METER_TO_ID.items():
    meter_weight_tensor[meter_id] = meter_weights[meter_name]

# ----------------------------------------------------------------------------
# Tokenization + response-only label masking (replaces train_on_responses_only)
# ----------------------------------------------------------------------------
THOUGHT_STUB = "<|channel>thought\n<channel|>"


def _render(messages, add_generation_prompt):
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
    )
    # Same cleanup as the original working Gemma script
    return text.replace(THOUGHT_STUB, "")


def format_and_tokenize(example):
    system_msg = {"role": "system", "content": example["prompt"]}
    user_msg = {"role": "user", "content": f"Meaning:\n{example['hi']}\n\nGenerate the Sanskrit verse.\n"}
    assistant_msg = {"role": "assistant", "content": example["sa"]}

    full_text = _render([system_msg, user_msg, assistant_msg], add_generation_prompt=False)
    # Prompt ends right after "<|turn>model\n" -> everything before the verse
    prompt_text = _render([system_msg, user_msg], add_generation_prompt=True)

    # The chat template already contains <bos>, so don't add special tokens again.
    full_ids = text_tokenizer(full_text, add_special_tokens=False)["input_ids"]
    prompt_ids = text_tokenizer(prompt_text, add_special_tokens=False)["input_ids"]

    prefix_len = len(prompt_ids)
    if full_ids[:prefix_len] != prompt_ids:
        raise ValueError(
            "Tokenized prompt is not a prefix of the tokenized full conversation. "
            "Chat template / tokenizer mismatch — inspect this example before training."
        )

    was_truncated = int(len(full_ids) > HYPERPARAMS["MAX_LEN"])
    input_ids = full_ids[:HYPERPARAMS["MAX_LEN"]]

    labels = list(input_ids)
    for i in range(min(prefix_len, len(labels))):
        labels[i] = -100

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
        "meter_id": METER_TO_ID[example["meter_cd"]],
        "length": len(input_ids),
        "was_truncated": was_truncated,
    }


keep_cols = ["input_ids", "attention_mask", "labels", "meter_id", "length", "was_truncated"]

train_ds_tok = train_ds.map(format_and_tokenize, batched=False)
val_ds_tok = val_ds.map(format_and_tokenize, batched=False)

print(f"Truncated examples -> train: {sum(train_ds_tok['was_truncated'])}, "
      f"val: {sum(val_ds_tok['was_truncated'])} (raise MAX_LEN if non-zero)")

train_ds_tok = train_ds_tok.remove_columns([c for c in train_ds_tok.column_names if c not in keep_cols])
val_ds_tok = val_ds_tok.remove_columns([c for c in val_ds_tok.column_names if c not in keep_cols])

print("-" * 86)
print("Token length stats (train, full sequence):")
_lengths = sorted(train_ds_tok["length"])
_n = len(_lengths)
def _pct(p):
    return _lengths[min(_n - 1, int(p * _n))]
print(f"  min={_lengths[0]}  p50={_pct(0.50)}  p90={_pct(0.90)}  p99={_pct(0.99)}  max={_lengths[-1]}  "
      f"mean={sum(_lengths)/_n:.1f}  MAX_LEN={HYPERPARAMS['MAX_LEN']}")
print("-" * 86)

# Sanity check: decode what the loss will actually be computed on
_ex = train_ds_tok[0]
_resp_ids = [t for t, l in zip(_ex["input_ids"], _ex["labels"]) if l != -100]
print("Sample trainable (response) text:")
print(repr(text_tokenizer.decode(_resp_ids)))
print("-" * 86)

# ----------------------------------------------------------------------------
# Collator / Trainer
# ----------------------------------------------------------------------------
class MeterWeightedCollator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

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


class MeterWeightedSFTTrainer(SFTTrainer):
    def __init__(self, *args, meter_weight_tensor=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.meter_weight_tensor = meter_weight_tensor
        self._use_token_type_ids = None  # probed on first forward

    def _get_train_sampler(self, train_dataset=None, *_args, **_kwargs):
        ds_ = train_dataset if train_dataset is not None else self.train_dataset
        if ds_ is None:
            return None
        return LengthGroupedSampler(
            batch_size=self.args.train_batch_size * max(1, self.args.gradient_accumulation_steps),
            dataset=ds_,
            lengths=ds_["length"],
        )

    def _forward(self, model, input_ids, attention_mask):
        # Gemma's multimodal wrapper can require token_type_ids in training mode.
        # All-zeros = "plain text" for every token. If the model class doesn't
        # accept the argument, fall back to the plain call (decided once).
        if self._use_token_type_ids is not False:
            try:
                out = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=torch.zeros_like(input_ids),
                )
                self._use_token_type_ids = True
                return out
            except TypeError:
                self._use_token_type_ids = False
        return model(input_ids=input_ids, attention_mask=attention_mask)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        meter_ids = inputs.pop("meter_ids")
        labels = inputs.pop("labels")

        outputs = self._forward(model, inputs["input_ids"], inputs["attention_mask"])
        logits = outputs.logits  # [B, T, V]

        # Standard causal-LM shift
        shift_logits = logits[:, :-1, :]
        shift_labels = labels[:, 1:]
        valid = shift_labels != -100  # [B, T-1]

        # CE only on response tokens, in float32 (Gemma's ~262k vocab makes
        # upcasting the full [B, T, V] tensor very expensive).
        token_loss = nn.functional.cross_entropy(
            shift_logits[valid].float(), shift_labels[valid], reduction="none"
        )  # [N_valid]

        # Scatter token losses back to sequences: sum_t CE_{i,t}
        B = labels.size(0)
        batch_idx = torch.arange(B, device=labels.device).unsqueeze(1).expand_as(shift_labels)[valid]
        sequence_loss = torch.zeros(B, device=token_loss.device, dtype=token_loss.dtype)
        sequence_loss = sequence_loss.index_add(0, batch_idx, token_loss)

        # Length normalisation: L_i^CE = (1/T_i) * sum_t CE_{i,t}
        sequence_loss = sequence_loss / valid.sum(dim=1).clamp(min=1)

        # L_i = w_{m_i} * L_i^CE ; L_batch = mean_i L_i
        weights = self.meter_weight_tensor.to(sequence_loss.device, sequence_loss.dtype)[meter_ids]
        loss = (sequence_loss * weights).mean()

        return (loss, outputs) if return_outputs else loss


trainer = MeterWeightedSFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_ds_tok,
    eval_dataset=val_ds_tok,
    data_collator=MeterWeightedCollator(text_tokenizer.pad_token_id),
    meter_weight_tensor=meter_weight_tensor,
    callbacks=[EarlyStoppingCallback(
        early_stopping_patience=HYPERPARAMS["ES_PATIENCE"],
        early_stopping_threshold=HYPERPARAMS["ES_THRESHOLD"],
    )],
    args=SFTConfig(
        output_dir=HYPERPARAMS["OUTPUT_DIR"],

        per_device_train_batch_size=HYPERPARAMS["BATCH_SIZE"],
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
        prediction_loss_only=True,  # don't accumulate [B,T,V] logits during eval

        fp16=False,
        bf16=True,

        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        optim="adamw_8bit",
        seed=3407,

        # Needed so meter_id / length survive into the collator, and because we
        # pre-tokenize + mask labels ourselves. Packing MUST stay off: packed rows
        # mix several verses/meters, so per-sequence weights are undefined.
        remove_unused_columns=False,
        packing=False,
        dataset_kwargs={"skip_prepare_dataset": True},
    ),
)

# NOTE: train_on_responses_only() is intentionally NOT called — response-only
# masking is already done in format_and_tokenize via the prompt-prefix length.

trainer.train()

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