#!/usr/bin/env python3
"""
Working ONNX export using PyTorch's new torch.export-based exporter
This solves the "unordered_map::at: key not found" error
"""
import torch
import os
from transformers import AutoModelForCausalLM, AutoTokenizer

def export_with_torch_export():
    """Use the new torch.export-based ONNX exporter"""
    
    model_path = "./merged-model"
    output_path = "./onnx-model"
    
    print("Using PyTorch's new export-based ONNX exporter...")
    
    try:
        # Load model and tokenizer
        print("Loading model...")
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float32,
            device_map="cpu",
            trust_remote_code=True,
            attn_implementation="eager"  # Use eager attention (more ONNX-compatible)
        )
        model.eval()
        
        print("Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            "meta-llama/Llama-3.2-1B",
            trust_remote_code=True
        )
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # Create input
        sample_text = "Hello world"
        inputs = tokenizer(
            sample_text,
            return_tensors="pt",
            padding=True,
            max_length=32  # Keep it small for compatibility
        )
        
        print("Exporting with new dynamo=True exporter...")
        os.makedirs(output_path, exist_ok=True)
        
        # Use the new exporter
        torch.onnx.export(
            model,
            (inputs["input_ids"], inputs["attention_mask"]),
            os.path.join(output_path, "model.onnx"),
            dynamo=True,  # Use the new exporter
            export_params=True,
            opset_version=18,
            input_names=['input_ids', 'attention_mask'],
            output_names=['logits'],
            dynamic_axes={
                'input_ids': {0: 'batch_size', 1: 'sequence_length'},
                'attention_mask': {0: 'batch_size', 1: 'sequence_length'},
                'logits': {0: 'batch_size', 1: 'sequence_length'}
            }
        )
        
        tokenizer.save_pretrained(output_path)
        print("✅ Export successful with new exporter!")
        return True
        
    except Exception as e:
        print(f"New exporter failed: {e}")
        return export_with_optimum()

def export_with_optimum():
    """Fallback using optimum library"""
    try:
        print("Trying with optimum library...")
        os.system("pip install optimum[onnxruntime] --quiet")
        
        from optimum.onnxruntime import ORTModelForCausalLM
        from transformers import AutoTokenizer
        
        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B")
        
        # Convert using optimum
        model = ORTModelForCausalLM.from_pretrained(
            "./merged-model",
            from_transformers=True,
            use_cache=False,  # Disable KV cache for simpler ONNX
            attn_implementation="eager"
        )
        
        output_path = "./onnx-model"
        os.makedirs(output_path, exist_ok=True)
        
        model.save_pretrained(output_path)
        tokenizer.save_pretrained(output_path)
        
        print("✅ Export successful with optimum!")
        return True
        
    except Exception as e:
        print(f"Optimum export failed: {e}")
        return try_torchscript()

def try_torchscript():
    """Fallback to TorchScript format"""
    try:
        print("Trying TorchScript as alternative to ONNX...")
        
        from transformers import AutoModelForCausalLM, AutoTokenizer
        
        model = AutoModelForCausalLM.from_pretrained(
            "./merged-model",
            torch_dtype=torch.float32,
            device_map="cpu"
        )
        tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B")
        
        model.eval()
        
        # Create example input
        inputs = tokenizer("Hello", return_tensors="pt", max_length=16)
        
        # Trace the model
        with torch.no_grad():
            traced_model = torch.jit.trace(
                model,
                (inputs["input_ids"], inputs["attention_mask"]),
                strict=False
            )
        
        output_path = "./torchscript-model"
        os.makedirs(output_path, exist_ok=True)
        
        # Save TorchScript model
        traced_model.save(os.path.join(output_path, "model.pt"))
        tokenizer.save_pretrained(output_path)
        
        print("✅ TorchScript export successful!")
        print("Note: This creates a .pt file instead of .onnx")
        return True
        
    except Exception as e:
        print(f"TorchScript export failed: {e}")
        return False

if __name__ == "__main__":
    print("🚀 Starting export with multiple fallback methods...")
    
    success = (
        export_with_torch_export() or
        export_with_optimum() or 
        try_torchscript()
    )
    
    if success:
        print("\n🎉 Export completed!")
        print("Your model is ready for deployment")
    else:
        print("\n❌ All export methods failed")
        print("The model architecture may be too complex for current ONNX support")
        print("Consider using the model in PyTorch format for edge deployment")