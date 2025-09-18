#!/usr/bin/env python3
"""
Minimal ONNX Text Generation Model Validator
Usage: python validate_onnx.py /path/to/model/directory --tokenizer microsoft/phi-2
"""

import sys
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer


def validate_onnx_model(model_dir, tokenizer_name):
    """Validate an ONNX text generation model."""
    model_dir = Path(model_dir)
    
    # Find ONNX file
    onnx_files = list(model_dir.glob("*.onnx"))
    if not onnx_files:
        print(f"❌ No ONNX files found in {model_dir}")
        return False
    
    onnx_path = onnx_files[0]
    print(f"Found ONNX model: {onnx_path.name}")
    
    # Load model
    try:
        session = ort.InferenceSession(str(onnx_path))
        print("✅ Model loaded successfully")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return False
    
    # Print model inputs
    print("\nModel inputs:")
    for inp in session.get_inputs():
        print(f"  - {inp.name}: {inp.shape}")
    
    # Load tokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        print(f"\n✅ Tokenizer loaded: {tokenizer_name}")
    except Exception as e:
        print(f"❌ Failed to load tokenizer: {e}")
        return False
    
    # Test inference
    test_text = "Hello, how are you"
    print(f"\nTesting with: '{test_text}'")
    
    # Tokenize
    encoded = tokenizer(test_text, return_tensors="np")
    
    # Prepare inputs
    input_names = [inp.name for inp in session.get_inputs()]
    feed_dict = {}
    
    if 'input_ids' in input_names:
        feed_dict['input_ids'] = encoded['input_ids'].astype(np.int64)
    
    if 'attention_mask' in input_names:
        feed_dict['attention_mask'] = encoded['attention_mask'].astype(np.int64)
    
    if 'position_ids' in input_names:
        # Create position IDs for the sequence
        seq_length = encoded['input_ids'].shape[1]
        position_ids = np.arange(seq_length).reshape(1, -1).astype(np.int64)
        feed_dict['position_ids'] = position_ids
    
    # Handle any other required inputs with zeros (with correct dtype)
    for inp in session.get_inputs():
        if inp.name not in feed_dict:
            # Create zero tensor with proper shape and dtype
            shape = [1 if isinstance(dim, str) else dim for dim in inp.shape]
            # Determine dtype based on input type
            if 'int64' in inp.type:
                dtype = np.int64
            elif 'float' in inp.type:
                dtype = np.float32
            else:
                dtype = np.float32
            feed_dict[inp.name] = np.zeros(shape, dtype=dtype)
    
    # Run inference
    try:
        outputs = session.run(None, feed_dict)
        print(f"✅ Inference successful! Output shape: {outputs[0].shape}")
        
        # Decode next token
        logits = outputs[0]
        next_token = np.argmax(logits[0, -1, :])
        decoded = tokenizer.decode([next_token])
        print(f"Next token: '{decoded}'")
        
    except Exception as e:
        print(f"❌ Inference failed: {e}")
        return False
    
    # Check for Foundry Local config
    if not (model_dir / "inference_model.json").exists():
        print("\n⚠️  Creating inference_model.json for Foundry Local...")
        config = {
            "model_name": model_dir.name,
            "prompt_template": {"template": "{Content}"}
        }
        with open(model_dir / "inference_model.json", 'w') as f:
            json.dump(config, f, indent=2)
        print("✅ Created inference_model.json")
    
    print("\n✅ Validation complete!")
    return True


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python validate_onnx.py /path/to/model --tokenizer model-name")
        print("Example: python validate_onnx.py ./my-model --tokenizer microsoft/phi-2")
        sys.exit(1)
    
    model_path = sys.argv[1]
    
    # Parse tokenizer argument
    tokenizer = None
    if '--tokenizer' in sys.argv:
        idx = sys.argv.index('--tokenizer')
        if idx + 1 < len(sys.argv):
            tokenizer = sys.argv[idx + 1]
    
    if not tokenizer:
        print("Error: --tokenizer argument required")
        sys.exit(1)
    
    validate_onnx_model(model_path, tokenizer)
