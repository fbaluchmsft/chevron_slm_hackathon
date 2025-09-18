#!/usr/bin/env python3
"""
ONNX Model Q&A Agent
Usage: python qa_agent.py /path/to/model/directory --tokenizer model-name
"""

import sys
from pathlib import Path
import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer


class ONNXChatAgent:
    def __init__(self, model_dir, tokenizer_name):
        """Initialize the ONNX chat agent."""
        model_dir = Path(model_dir)
        
        # Find ONNX file
        onnx_files = list(model_dir.glob("*.onnx"))
        if not onnx_files:
            raise FileNotFoundError(f"No ONNX files found in {model_dir}")
        
        # Load model
        print(f"Loading model: {onnx_files[0].name}")
        self.session = ort.InferenceSession(str(onnx_files[0]))
        
        # Load tokenizer
        print(f"Loading tokenizer: {tokenizer_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Get input names
        self.input_names = [inp.name for inp in self.session.get_inputs()]
        print("✅ Model loaded and ready!\n")
    
    def generate(self, prompt, max_new_tokens=100, temperature=0.7):
        """Generate response for a given prompt."""
        # Tokenize input
        inputs = self.tokenizer(prompt, return_tensors="np", padding=True)
        input_ids = inputs['input_ids'].astype(np.int64)
        attention_mask = inputs['attention_mask'].astype(np.int64)
        
        # Generate tokens one by one
        generated_ids = input_ids.copy()
        generated_attention = attention_mask.copy()
        
        for _ in range(max_new_tokens):
            # Prepare inputs
            feed_dict = {}
            
            if 'input_ids' in self.input_names:
                feed_dict['input_ids'] = generated_ids
            
            if 'attention_mask' in self.input_names:
                feed_dict['attention_mask'] = generated_attention
            
            if 'position_ids' in self.input_names:
                seq_length = generated_ids.shape[1]
                position_ids = np.arange(seq_length).reshape(1, -1).astype(np.int64)
                feed_dict['position_ids'] = position_ids
            
            # Handle any KV cache inputs
            for inp in self.session.get_inputs():
                if inp.name not in feed_dict:
                    shape = [1 if isinstance(dim, str) else dim for dim in inp.shape]
                    dtype = np.int64 if 'int64' in inp.type else np.float32
                    feed_dict[inp.name] = np.zeros(shape, dtype=dtype)
            
            # Run inference
            outputs = self.session.run(None, feed_dict)
            logits = outputs[0]
            
            # Get next token (with temperature)
            next_token_logits = logits[0, -1, :] / temperature
            
            # Simple softmax
            exp_logits = np.exp(next_token_logits - np.max(next_token_logits))
            probs = exp_logits / np.sum(exp_logits)
            
            # Sample from distribution
            next_token_id = np.random.choice(len(probs), p=probs)
            
            # Check for EOS token
            if next_token_id == self.tokenizer.eos_token_id:
                break
            
            # Append to sequence
            generated_ids = np.concatenate([
                generated_ids,
                np.array([[next_token_id]], dtype=np.int64)
            ], axis=1)
            
            generated_attention = np.concatenate([
                generated_attention,
                np.array([[1]], dtype=np.int64)
            ], axis=1)
        
        # Decode only the new tokens
        response = self.tokenizer.decode(
            generated_ids[0][len(input_ids[0]):],
            skip_special_tokens=True
        )
        
        return response.strip()
    
    def chat(self):
        """Run interactive chat loop."""
        print("Chat started! (Type 'quit', 'exit', or 'q' to stop)\n")
        print("-" * 50)
        
        conversation_history = []
        
        while True:
            # Get user input
            user_input = input("\n👤 You: ").strip()
            
            # Check for quit commands
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Goodbye!")
                break
            
            if not user_input:
                continue
            
            # Build conversation prompt (simple format)
            if conversation_history:
                # Include some context from previous exchanges
                context = "\n".join(conversation_history[-4:])  # Last 2 exchanges
                prompt = f"{context}\nUser: {user_input}\nAssistant:"
            else:
                prompt = f"User: {user_input}\nAssistant:"
            
            # Generate response
            print("\n🤖 Bot: ", end="", flush=True)
            try:
                response = self.generate(prompt, max_new_tokens=100)
                print(response)
                
                # Update conversation history
                conversation_history.append(f"User: {user_input}")
                conversation_history.append(f"Assistant: {response}")
                
            except Exception as e:
                print(f"\n❌ Error generating response: {e}")
            
            print("-" * 50)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python qa_agent.py /path/to/model --tokenizer model-name")
        print("Example: python qa_agent.py ./my-model --tokenizer microsoft/phi-2")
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
    
    try:
        # Initialize agent
        agent = ONNXChatAgent(model_path, tokenizer)
        
        # Start chat
        agent.chat()
        
    except Exception as e:
        print(f"❌ Failed to start agent: {e}")
        sys.exit(1)
