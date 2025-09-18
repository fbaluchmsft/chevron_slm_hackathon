"""
Prep and conversion utilities for Small Language Model (SLM) deployment.

This script packages a LoRA-fine-tuned adapter into a merged base+adapter
checkpoint and prepares the model for on-device/edge deployment by
converting or exporting to formats such as ONNX. The current implementation
handles packaging (merging the LoRA adapter into the base model and saving
the merged checkpoint).  The file is structured so conversion steps (ONNX
export, optimization, quantization) can be added to the workflow.
"""

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch
import onnx
import onnxruntime
import onnxscript
import os
import shutil
from pathlib import Path

# Load project config (so model selection is centralized in config.json)
try:
    import json
    _cfg_path = Path(__file__).resolve().parents[1] / "config.json"
    if _cfg_path.exists():
        _cfg = json.loads(_cfg_path.read_text())
        base_model_name = _cfg.get("model_name", "Qwen/Qwen3-0.6B")
    else:
        base_model_name = "Qwen/Qwen3-0.6B"
except Exception:
    base_model_name = "Qwen/Qwen3-0.6B"

adapter_path = "./models/llama32/ft/adapter"       # path to your LoRA adapter
output_dir = "./merged_model"


def package_merged_model(base_model: str, adapter_dir: str, out_dir: str) -> str:
    """Load the base model, attach the LoRA adapter, merge weights, save the merged
    model and ensure tokenizer files are included in the output directory.

    Returns the path to the saved merged model directory.
    """
    print(f"Packaging merged model from base '{base_model}' with adapter at '{adapter_dir}' into '{out_dir}'")

    # load the base model and attach the adapter
    model = AutoModelForCausalLM.from_pretrained(base_model)
    model = PeftModel.from_pretrained(model, adapter_dir)
    # merge LoRA weights into the base model (removes the PEFT wrapper)
    model = model.merge_and_unload()

    # save the merged model; ONNX conversion expects a directory with model files
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)

    print(f"Merged model saved to {out_dir}")

    # Clean up any LoRA-specific files that might have been copied
    lora_files_to_remove = [
        "adapter_config.json",
        "adapter_model.bin", 
        "adapter_model.safetensors",
        "peft_config.json"
    ]
    
    for file_name in lora_files_to_remove:
        file_path = Path(out_dir) / file_name
        if file_path.exists():
            file_path.unlink()
            print(f"Removed LoRA-specific file: {file_name}")

    # Helper: copy common tokenizer files from a local source directory to dest
    def _copy_tokenizer_files(src_dir: str, dst_dir: str) -> bool:
        src = Path(src_dir)
        dst = Path(dst_dir)
        if not src.exists() or not src.is_dir():
            return False
        copied_any = False
        # Candidate filename fragments and extensions to copy
        key_fragments = (
            "tokenizer",
            "vocab",
            "merges",
            "spiece",
            "sentencepiece",
            "added_tokens",
            "special_tokens",
        )
        # Skip LoRA-specific files when copying tokenizer files
        skip_files = {"adapter_config.json", "adapter_model.bin", "adapter_model.safetensors", "peft_config.json"}
        
        for p in src.iterdir():
            name = p.name.lower()
            if p.name in skip_files:
                continue
            try:
                if any(fragment in name for fragment in key_fragments) or p.suffix.lower() in (".json", ".txt", ".model", ".bin"):
                    shutil.copy2(p, dst / p.name)
                    copied_any = True
            except Exception:
                # Ignore individual copy failures but continue
                pass
        return copied_any

    # Rest of the tokenizer copying logic remains the same...
    tokenizer_included = False

    try:
        # Try adapter dir (local) first - but skip LoRA files
        if adapter_dir and Path(adapter_dir).exists():
            tokenizer_included = _copy_tokenizer_files(adapter_dir, out_dir)

        # If not found, try copying from a local base_model path (if base_model is a local folder)
        if not tokenizer_included and Path(base_model).exists():
            tokenizer_included = _copy_tokenizer_files(base_model, out_dir)

        # Last-resort: attempt to load tokenizer remotely and save it locally.
        if not tokenizer_included:
            try:
                tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=False)
                tokenizer.save_pretrained(out_dir)
                tokenizer_included = True
            except Exception as e:
                print(f"Warning: automatic tokenizer save failed: {e}")
                print("If your tokenizer requires additional packages (e.g. sentencepiece or tiktoken),\n"
                      "install them or copy tokenizer files manually into the merged model directory.")
    except Exception as e:
        print(f"Unexpected error while including tokenizer files: {e}")

    print(f"Tokenizer files included: {tokenizer_included}")
    return out_dir


def export_with_torch_onnx(merged_model_dir: str, export_dir: str = "./onnx_export", onnx_filename: str = "model.onnx", seq_len: int = 1, opset: int = 17) -> str:
    """Fallback ONNX export using torch.onnx.export that writes a logits-only graph.

    This is a generic exporter that should work even when Optimum's exporter
    does not have a custom config for the architecture. It exports a simple
    forward that maps `input_ids` (+ optional `attention_mask`) to `logits`.
    """
    export_path = os.path.join(export_dir, onnx_filename)
    os.makedirs(export_dir, exist_ok=True)

    print(f"Falling back to torch.onnx export for model at {merged_model_dir} -> {export_path}")

    # Load model and tokenizer on CPU for export
    # Try to load the model using the 'eager' attention implementation
    # which avoids SDPA/vmap-based masking. This can make ONNX tracing
    # and export more reliable for some Gemma-like models.
    try:
        model = AutoModelForCausalLM.from_pretrained(merged_model_dir, attn_implementation="eager")
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(merged_model_dir)
        try:
            # Some models admit a config-level switch that controls attention
            # internals; set it as a best-effort attempt to simplify tracing.
            setattr(model.config, "attn_implementation", "eager")
            print("Set model.config.attn_implementation='eager' to simplify export")
        except Exception:
            pass
    # Attempt to force any attention modules to use an eager implementation
    # by setting an attribute on submodules when it exists. This is a
    # best-effort approach and harmless if modules do not expose this attr.
    try:
        for mod in model.modules():
            if hasattr(mod, "attn_implementation"):
                try:
                    setattr(mod, "attn_implementation", "eager")
                except Exception:
                    pass
    except Exception:
        pass
    model.eval()
    model.to("cpu")
    # Avoid loading / saving the tokenizer here because some tokenizers
    # (SentencePiece / tiktoken based) may attempt slow->fast conversion
    # during save and raise errors if dependent packages are not present.
    # For ONNX export we only need numeric input IDs; save the tokenizer
    # separately if required.

    # Create a short dummy input using integer token ids. Using randomly
    # generated token ids avoids relying on tokenizer conversion (SentencePiece
    # / tiktoken) for the export dummy input and is sufficient for shape-only
    # ONNX export of the logits head.
    vocab_size = getattr(model.config, "vocab_size", None)
    if vocab_size is None:
        vocab_size = model.get_input_embeddings().num_embeddings
    input_ids = torch.randint(low=0, high=vocab_size, size=(1, seq_len), dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)

    # Wrap model so ONNX export produces a single tensor (logits)
    class _LogitsOnly(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
        def forward(self, input_ids, attention_mask=None):
            out = self.m(input_ids=input_ids, attention_mask=attention_mask)
            return out.logits

    wrapper = _LogitsOnly(model)

    # Export to ONNX. Try the new Dynamo-based exporter first (better LLM
    # support). If that fails fall back to the legacy exporter and emit the
    # full traceback to aid debugging.
    import traceback
    with torch.no_grad():
        dynamic_axes = {
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "logits": {0: "batch", 1: "seq"},
        }
        # Prepare dynamic axes and call the ONNX exporter below.

        try:
            # Try Dynamo-based exporter (recommended for large models)
            torch.onnx.export(
                wrapper,
                (input_ids, attention_mask),
                export_path,
                input_names=("input_ids", "attention_mask"),
                output_names=("logits",),
                opset_version=opset,
                do_constant_folding=True,
                dynamic_axes=dynamic_axes,
                dynamo=True,
            )
        except Exception:
            print("Dynamo-based ONNX export failed; retrying with legacy exporter and printing traceback")
            traceback.print_exc()
            try:
                torch.onnx.export(
                    wrapper,
                    (input_ids, attention_mask),
                    export_path,
                    input_names=("input_ids", "attention_mask"),
                    output_names=("logits",),
                    opset_version=opset,
                    do_constant_folding=True,
                    dynamic_axes=dynamic_axes,
                )
            except Exception:
                print("Legacy ONNX export also failed; see traceback below")
                traceback.print_exc()
                raise

    # If you need to export the tokenizer as well, run `AutoTokenizer.from_pretrained`
    # and save it in an environment with the required tokenizer dependencies
    # (e.g. sentencepiece or tiktoken). Skipping tokenizer saving in this
    # generic exporter to avoid conversion errors.
    print(f"Torch ONNX export completed: {export_path}")
    return export_path


def main() -> None:
    # Package the merged model; further conversion steps (ONNX export, etc.)
    # can be appended here in future.
    merged_dir = package_merged_model(base_model_name, adapter_path, output_dir)
    # Export the merged model to ONNX using Optimum/ORT; if the export fails
    # (missing dependency or other runtime error) we print an informative
    # message but don't crash the entire script.
    #try:
        # Use simple torch-based logits-only ONNX exporter (simpler and
        # architecture-agnostic). This avoids relying on Optimum's custom
        # export configs for unsupported models.
      #  export_with_torch_onnx(merged_dir, "./onnx_export", onnx_filename="model.onnx", seq_len=8, opset=17)
    #except Exception as exc:
    #    print(f"Torch ONNX export failed: {exc}")


if __name__ == "__main__":
    main()
