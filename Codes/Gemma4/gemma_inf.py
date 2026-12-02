"""
Inference with unsloth/gemma-4-31B-it, either the base model or the LoRA
adapters produced by train.py.

Usage:
    python inference.py --prompt "Why is the sky blue?"
    python inference.py --model gemma_4_lora --prompt "What is Gemma-4?"
    python inference.py --image https://example.com/pic.jpg --prompt "Describe this."
    python inference.py --chat                      # interactive multi-turn chat
"""
# NOTE: unsloth must be imported before transformers.
from unsloth import FastModel
from unsloth.chat_templates import get_chat_template

import argparse
from transformers import TextStreamer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="unsloth/gemma-4-31B-it",
                   help="Base model name or path to saved LoRA dir (e.g. gemma_4_lora)")
    p.add_argument("--max_seq_length", type=int, default=8192)
    p.add_argument("--no_4bit", action="store_true")
    p.add_argument("--device_map", default="balanced")
    p.add_argument("--hf_token", default=None)
    p.add_argument("--prompt", default=None, help="Single-shot user prompt")
    p.add_argument("--image", default=None, help="Optional image URL / path for --prompt")
    p.add_argument("--chat", action="store_true", help="Interactive multi-turn chat")
    p.add_argument("--max_new_tokens", type=int, default=256)
    # Recommended Gemma-4 settings
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--top_k", type=int, default=64)
    p.add_argument("--no_stream", action="store_true", help="Return text instead of streaming")
    return p.parse_args()


def load(args):
    model, tokenizer = FastModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq_length,
        load_in_4bit=not args.no_4bit,
        dtype=None,
        token=args.hf_token,
        device_map=args.device_map,
    )
    tokenizer = get_chat_template(tokenizer, chat_template="gemma-4-thinking")
    return model, tokenizer


def generate(model, tokenizer, messages, args):
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,  # must add for generation
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to("cuda")

    gen_kwargs = dict(
        max_new_tokens=args.max_new_tokens,
        use_cache=True,
        do_sample=True,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
    )
    if not args.no_stream:
        gen_kwargs["streamer"] = TextStreamer(tokenizer, skip_prompt=True)

    outputs = model.generate(**inputs, **gen_kwargs)

    # Decode only the newly generated tokens
    new_tokens = outputs[:, inputs["input_ids"].shape[1]:]
    return tokenizer.batch_decode(new_tokens, skip_special_tokens=True)[0]


def user_message(text, image=None):
    content = []
    if image:
        content.append({"type": "image", "image": image})
    content.append({"type": "text", "text": text})
    return {"role": "user", "content": content}


def main():
    args = parse_args()
    model, tokenizer = load(args)

    if args.chat:
        history = []
        print("Interactive chat. Type 'exit' to quit.\n")
        while True:
            try:
                text = input("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if text.lower() in {"exit", "quit"}:
                break
            if not text:
                continue
            history.append(user_message(text))
            print("Gemma: ", end="", flush=True)
            reply = generate(model, tokenizer, history, args)
            if args.no_stream:
                print(reply)
            history.append({"role": "assistant",
                            "content": [{"type": "text", "text": reply}]})
        return

    prompt = args.prompt or "Continue the sequence: 1, 1, 2, 3, 5, 8,"
    reply = generate(model, tokenizer, [user_message(prompt, args.image)], args)
    if args.no_stream:
        print(reply)


if __name__ == "__main__":
    main()
