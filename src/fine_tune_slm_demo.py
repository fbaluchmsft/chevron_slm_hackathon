"""
This script demonstrates how to fine‑tune a small language model (SLM) on a
custom instruction‑following dataset using the Hugging Face Transformers and
PEFT (parameter efficient fine‑tuning) libraries.  It is designed to be
portable across systems, including Apple Silicon machines where GPU support
comes via the Metal Performance Shaders (MPS) backend.

Before running this script you will need to install the following Python
packages via pip:

    pip install --upgrade transformers datasets peft accelerate

Note that bitsandbytes (commonly used for 4‑bit/8‑bit quantisation) is not
available on macOS.  On Apple Silicon you should therefore load the model
at full precision (bfloat16 or float32) and enable the MPS backend if
available.  See the accompanying documentation for further details.

Usage
-----
The script is structured so that you can quickly swap the base model,
dataset and LoRA configuration.  It uses a small sample dataset by default
(quotes from the English language) to keep the demo lightweight.  In a
real project you should replace this with your own instruction–response
pairs.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import huggingface_hub
import torch
import timm
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model


@dataclass
class DemoConfig:
    """Configuration for the fine‑tuning demo."""

    dataset_name: str = "Abirate/english_quotes"
    dataset_split: str = "train"
    max_input_length: int = 256
    max_target_length: int = 64
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    batch_size: int = 1
    logging_steps: int = 1
    gradient_accumulation_steps: int = 4
    num_epochs: int = 1
    output_dir: str = "./lora-output"
    # Number of training examples to use (subsample from the dataset). Set to
    # a small number for quick tests. Use 0 or None to disable subsampling.
    train_sample_size: int = 10
    # Default base model to use for the demo. This can be overridden via
    # config.json by setting the 'model_name' key.
    model_name: str = "distilgpt2"


def format_example(example: Dict[str, str]) -> Dict[str, Dict[str, List[str]]]:
    """Convert a raw example into the structure expected by a chat‑style model.

    Instruction‑tuned models such as Gemma or Llama require inputs to be
    formatted as a list of messages with explicit roles (system, user,
    assistant).  This function converts a simple text field into a single
    user message asking the model to rephrase the quote.
    """
    user_prompt = (
        f"You are a helpful assistant. Paraphrase the following quote in your own words:\n"
        f"\nQuote: {example['quote']}"
    )
    return {
        "messages": [
            {
                "role": "user",
                "content": user_prompt,
            }
        ],
        # For a supervised dataset the expected answer would go here.  Since
        # this sample dataset has no responses we use the original quote as the
        # target.  Replace this with your own ground truth when fine‑tuning.
        "answer": example["quote"],
    }


def load_hf_token_from_config(config_path: str | Path | None = None) -> dict:
    """Load HF token from a config.json file and set it for Hugging Face usage.

    Returns the parsed JSON content as a dict (may be empty on error). This
    lets callers read other optional configuration keys such as
    "train_sample_size" from the same file.
    """
    try:
        path = Path(config_path) if config_path else (Path(__file__).resolve().parents[1] / "config.json")
        if not path.exists():
            print(f"No config file found at {path}; skipping HF token load")
            return {}
        data = json.loads(path.read_text())
        token = data.get("HF_TOKEN") or data.get("HUGGINGFACE_HUB_TOKEN")
        if not token:
            print(f"No HF token found in {path} (expected key 'HF_TOKEN' or 'HUGGINGFACE_HUB_TOKEN')")
            # Still return the parsed data so other keys can be consumed
            return data

        # Set environment variables so other libraries may discover the token
        os.environ.setdefault("HUGGINGFACE_HUB_TOKEN", token)
        os.environ.setdefault("HF_TOKEN", token)

        # Try to perform a programmatic login (safe if token already set)
        try:
            huggingface_hub.login(token=token, add_to_git_credential=False)
            print("Authenticated to Hugging Face hub via token from config.json")
        except Exception as exc:
            # Login is best-effort; some environments may not need it if env var is set
            print(f"Warning: huggingface_hub.login() failed: {exc}; env var HUGGINGFACE_HUB_TOKEN was set")

        # Return the parsed configuration so the caller may read additional keys
        return data
    except Exception as err:
        print(f"Warning: failed to load HF token from config.json: {err}")
        return {}


def main() -> None:
    cfg = DemoConfig()

    # Load HF token and project config before calling any Hugging Face functions
    config_data = load_hf_token_from_config()
    # Allow overriding the in-code default train sample size from config.json
    try:
        if config_data and "train_sample_size" in config_data:
            cfg.train_sample_size = int(config_data["train_sample_size"])
            print(f"Overriding train_sample_size from config.json: {cfg.train_sample_size}")
        if config_data and "model_name" in config_data:
            cfg.model_name = config_data["model_name"]
            print(f"Overriding model_name from config.json: {cfg.model_name}")
    except Exception as exc:
        print(f"Warning: invalid train_sample_size in config.json: {exc}; using default {cfg.train_sample_size}")

    # Increase the MPS high-watermark ratio to allow the allocator to grow past
    # peak usage if needed on Apple Silicon; set early so the allocator picks
    # up the value before MPS is used.
    os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "1.8")
    print("PYTORCH_MPS_HIGH_WATERMARK_RATIO set to", os.environ.get("PYTORCH_MPS_HIGH_WATERMARK_RATIO"))

    # Select device: on Apple Silicon, set MPS if available; otherwise CPU or CUDA.
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print(f"Using device: {device}")

    # Decide mixed-precision strategy based on device capabilities.
    def _supports_bf16(dev: torch.device) -> bool:
        if dev.type == "cuda":
            return getattr(torch.cuda, "is_bf16_supported", lambda: False)()
        # Treat MPS as not bf16-capable by default; enable only if you know
        # your PyTorch/MPS build has full bfloat16 kernel coverage.
        return False

    use_bf16 = _supports_bf16(device)
    use_fp16 = (device.type == "cuda") and not use_bf16
    print(f"Precision config -> fp16: {use_fp16}, bf16: {use_bf16}")

    # Clear MPS device memory before loading large model to reduce the chance
    # of OOM or memory fragmentation on Apple Silicon. This is a best-effort
    # call and will be skipped silently if the API is unavailable.
    if device.type == "mps":
        try:
            # Free unused memory on the MPS device (analogous to cuda.empty_cache)
            if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
            # Reset peak statistics if available (optional)
            if hasattr(torch.mps, "reset_peak_memory_stats"):
                torch.mps.reset_peak_memory_stats()
            print("Cleared MPS cache before model loading")
        except Exception as exc:
            print(f"Warning: could not clear MPS cache: {exc}")

    # Load tokenizer and model.  Choose an appropriate torch dtype based on
    # the device and precision flags detected above.
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    torch_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else torch.float32)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        torch_dtype=torch_dtype,
    )
    model.to(device)

    # Prepare the dataset.  The English quotes dataset contains short strings.
    # Replace this with your own dataset of instruction‑response pairs for real
    # fine‑tuning.
    dataset = load_dataset(cfg.dataset_name, split=cfg.dataset_split)
    formatted_dataset = dataset.map(format_example)

    # Subsample the dataset to the configured number of training examples
    if cfg.train_sample_size and cfg.train_sample_size > 0:
        total_examples = len(formatted_dataset)
        sample_n = min(cfg.train_sample_size, total_examples)
        if sample_n < total_examples:
            formatted_dataset = formatted_dataset.select(range(sample_n))
            print(f"Subsampled dataset: using {sample_n}/{total_examples} examples for training")
        else:
            print(f"Using full dataset ({total_examples} examples) as requested sample size >= dataset size")

    def tokenize_function(example: Dict[str, Dict[str, List[str]]]) -> Dict[str, List[int]]:
        """Tokenize the formatted messages and answers for training.

        We build an input sequence containing the user message and append the
        answer as the target.  We then create labels that mask the input
        portion so the loss is computed only on the answer.
        """
        # Build chat sequence with special tokens using the model's chat template
        messages = example["messages"]
        answer = example["answer"]
        # Use the tokenizer's chat template if available; otherwise join manually.
        if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            input_ids = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=False,
                return_tensors="pt",
                truncation=True,
                max_length=cfg.max_input_length,
            )[0]
        else:
            # Fallback: simply encode the concatenated message text
            combined = "\n".join([m["content"] for m in messages])
            input_ids = tokenizer(
                combined,
                return_tensors="pt",
                truncation=True,
                max_length=cfg.max_input_length,
            )["input_ids"][0]

        # Encode the answer
        target_ids = tokenizer(
            answer,
            return_tensors="pt",
            truncation=True,
            max_length=cfg.max_target_length,
        )["input_ids"][0]

        # Concatenate input and target; the target positions will be used for loss
        input_ids_full = torch.cat([input_ids, target_ids])
        # Create labels: mask the prompt (input) tokens with -100 so they don't
        # contribute to the loss
        labels = torch.cat([
            torch.full_like(input_ids, -100),
            target_ids,
        ])

        # Return plain Python lists so the Dataset stores primitive types.
        # Later we call `set_format(type="torch")` to convert on-the-fly for training.
        return {
            "input_ids": input_ids_full.tolist(),
            "labels": labels.tolist(),
        }

    tokenized_dataset = formatted_dataset.map(
        tokenize_function,
        remove_columns=dataset.column_names,
        batched=False,
    )

    # Ensure the dataset yields PyTorch tensors at training time (canonical HF approach)
    tokenized_dataset.set_format(type="torch", columns=["input_ids", "labels"])

    def detect_target_modules(model, model_name: str | None = None) -> List[str]:
        """Infer sensible LoRA target module name substrings for the given model.

        The function first tries to use the model's config.model_type and then
        falls back to scanning actual module names for well-known attention
        projection names. This makes the demo more robust across families.
        """
        # Known candidate sets keyed by a short family name
        candidates = {
            "llama": ["q_proj", "k_proj", "v_proj", "o_proj"],
            "gpt-family": ["c_attn", "c_proj"],
            "bloom": ["query_key_value", "dense"],
        }

        model_type = (getattr(model.config, "model_type", None) or "").lower()
        guessed_name = (model_name or "").lower()

        print(f"Detected model_type='{model_type}' inferred from config; model_name='{guessed_name}'")

        # Try simple rules from model_type or model_name
        if "llama" in model_type or "llama" in guessed_name or "gemma" in guessed_name:
            print("Choosing LoRA target modules for Llama/Gemma family")
            return candidates["llama"]
        if "gpt2" in model_type or "gpt2" in guessed_name or "gptj" in model_type or "gpt_neox" in model_type or ("gpt" in model_type and "bloom" not in model_type):
            print("Choosing LoRA target modules for GPT-family (c_attn/c_proj)")
            return candidates["gpt-family"]
        if "bloom" in model_type or "bloom" in guessed_name:
            print("Choosing LoRA target modules for BLOOM family")
            return candidates["bloom"]

        # Fallback: inspect module names to find a matching candidate set
        module_names = "\n".join(name for name, _ in model.named_modules())
        for family, substrings in candidates.items():
            if any(any(sub in name for name in module_names.splitlines()) for sub in substrings):
                print(f"Auto-detected LoRA targets for family={family}: {substrings}")
                return substrings

        # As a last resort, fall back to the Llama-style targets which are
        # widely used and tend to be safe for many attention implementations.
        print("Could not auto-detect a model family; falling back to Llama-style target modules")
        return candidates["llama"]

    # Configure LoRA (Low Rank Adapters) for parameter efficient fine‑tuning.  We
    # target the projection layers of the attention mechanism (q_proj, k_proj,
    # v_proj, o_proj) as recommended in the literature.  On Mac the model is
    # loaded in full precision, but only a tiny set of trainable parameters are
    # introduced by LoRA.
    detected_targets = detect_target_modules(model, getattr(cfg, "model_name", None))
    lora_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        target_modules=detected_targets,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Set up training arguments.  With small batch sizes and gradient
    # accumulation the memory footprint remains low.  You can adjust the
    # evaluation strategy or number of epochs to suit your use case.
    training_args = TrainingArguments(
        output_dir=cfg.output_dir,
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        num_train_epochs=cfg.num_epochs,
        learning_rate=1e-4,
        fp16=use_fp16,
        bf16=use_bf16,
        logging_steps=10,
        save_strategy="no",
    )

    # Define a data collator that simply pads to the maximum length in the
    # batch; this is necessary because we have variable length sequences.
    def data_collator(features: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        batch = {}
        # Pad sequences to the maximum length in the batch
        max_length = max(len(f["input_ids"]) for f in features)
        for key in ["input_ids", "labels"]:
            batch[key] = torch.stack([
                torch.nn.functional.pad(
                    f[key], (0, max_length - len(f[key])), value=(tokenizer.pad_token_id if key == "input_ids" else -100)
                )
                for f in features
            ])
        return batch

    # Sanity check: ensure tokenized dataset contains labels
    if hasattr(tokenized_dataset, 'column_names'):
        cols = tokenized_dataset.column_names
    else:
        cols = list(tokenized_dataset.features.keys()) if hasattr(tokenized_dataset, 'features') else []
    if 'labels' not in cols:
        raise RuntimeError("Tokenized dataset is missing 'labels' column; ensure tokenization returns 'labels' for training.")

    # Initialise the Hugging Face Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=data_collator,
    )

    # Trainer cannot always infer label names from wrapped/prefixed models
    # (PEFT hides the base signature), so set them explicitly on the instance.
    trainer.label_names = ["labels"]

    # Start training.  Depending on the size of your model and dataset, this may
    # take a while.  On Apple Silicon the training will run on the GPU via the
    # MPS backend when available.
    trainer.train()

    # Save the LoRA adapter weights.  This file is small (tens of megabytes)
    # because only the LoRA parameters are stored.  You can later load them
    # alongside the base model to reproduce the fine‑tuned behaviour.
    os.makedirs(cfg.output_dir, exist_ok=True)
    model.save_pretrained(cfg.output_dir)
    print(f"Adapter weights saved to {cfg.output_dir}")


if __name__ == "__main__":
    main()