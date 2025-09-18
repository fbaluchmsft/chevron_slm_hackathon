#!/usr/bin/env python3
"""
Microsoft Foundry Local SDK - SLM Runner

A comprehensive script to interact with Small Language Models using 
Microsoft's Foundry Local SDK and OpenAI Python SDK.
"""

import sys
import json
import logging
import argparse
from typing import List, Dict, Any, Optional
from pathlib import Path

import openai
from foundry_local import FoundryLocalManager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class FoundryLocalClient:
    """Client wrapper for Microsoft Foundry Local SDK"""
    
    def __init__(self, model_alias: str = "phi-3.5-mini"):
        """
        Initialize the Foundry Local client
        
        Args:
            model_alias: Model alias to load (e.g., "phi-3.5-mini")
        """
        self.model_alias = model_alias
        self.manager = None
        self.client = None
        
        logger.info(f"Initializing Foundry Local with model: {model_alias}")
        self._initialize_client()
    
    def _initialize_client(self):
        """Initialize the Foundry Local manager and OpenAI client"""
        try:
            # Create a FoundryLocalManager instance
            self.manager = FoundryLocalManager(self.model_alias)
            
            # Configure OpenAI client to use local Foundry service
            self.client = openai.OpenAI(
                base_url=self.manager.endpoint,
                api_key=self.manager.api_key  # API key is not required for local usage
            )
            
            logger.info(f"✅ Foundry Local initialized successfully")
            logger.info(f"Endpoint: {self.manager.endpoint}")
            
        except Exception as e:
            logger.error(f"❌ Failed to initialize Foundry Local: {e}")
            raise
    
    def list_catalog_models(self) -> List[Dict[str, Any]]:
        """
        List available models in the catalog (not necessarily loaded)
        
        Returns:
            List[Dict]: Catalog model information
        """
        try:
            logger.info("Listing catalog models...")
            
            # Get catalog model info
            catalog = self.manager.list_catalog_models()
            
            models = []
            for m in catalog:
                models.append({
                    "id": getattr(m, 'id', None) or getattr(m, 'model_id', None),
                    "alias": getattr(m, 'alias', None) or getattr(m, 'name', None),
                    "name": getattr(m, 'name', None) or getattr(m, 'alias', None),
                    "size": getattr(m, 'size', None),
                    "description": getattr(m, 'description', 'N/A'),
                })
            
            logger.info(f"Found {len(models)} catalog models")
            return models
        except Exception as e:
            logger.error(f"Failed to list catalog models: {e}")
            return []
    
    def list_loaded_models(self) -> List[Dict[str, Any]]:
        """
        List models currently loaded locally
        
        Returns:
            List[Dict]: Loaded model information
        """
        try:
            logger.info("Listing loaded models...")
            
            # Get loaded model info
            loaded = self.manager.list_loaded_models()
            
            models = []
            for m in loaded:
                models.append({
                    "id": getattr(m, 'id', None) or getattr(m, 'model_id', None),
                    "alias": getattr(m, 'alias', None) or getattr(m, 'name', None),
                    "name": getattr(m, 'name', None) or getattr(m, 'alias', None),
                    "status": getattr(m, 'status', 'loaded'),
                })
            
            logger.info(f"Found {len(models)} loaded models")
            return models
        except Exception as e:
            logger.error(f"Failed to list loaded models: {e}")
            return []
    
    def chat_completion(self, messages: List[Dict[str, str]], **kwargs) -> Optional[str]:
        """
        Perform chat completion using the loaded model
        
        Args:
            messages: List of chat messages with 'role' and 'content' keys
            **kwargs: Additional parameters for chat completion
            
        Returns:
            Optional[str]: Chat response or None if failed
        """
        try:
            # Set default parameters
            params = {
                "max_tokens": 1000,
                "temperature": 0.7,
                "top_p": 0.9,
                **kwargs
            }
            
            logger.info(f"Generating chat completion with {len(messages)} messages")
            
            # Get model ID
            model_id = self.manager.get_model_info(self.model_alias).id
            
            # Create chat completion
            response = self.client.chat.completions.create(
                model=model_id,
                messages=messages,
                **params
            )
            
            # Extract response content
            response_content = response.choices[0].message.content
            
            logger.info(f"Generated response with {len(response_content)} characters")
            return response_content
            
        except Exception as e:
            logger.error(f"Chat completion failed: {e}")
            return None
    
    def single_prompt(self, prompt: str, **kwargs) -> Optional[str]:
        """
        Generate a response for a single prompt
        
        Args:
            prompt: Input prompt
            **kwargs: Additional parameters
            
        Returns:
            Optional[str]: Generated response
        """
        messages = [{"role": "user", "content": prompt}]
        return self.chat_completion(messages, **kwargs)

def list_catalog_models_command(client: FoundryLocalClient):
    """Command to list available models in the catalog"""
    print("\n📦 Catalog Models:")
    print("=" * 60)
    
    models = client.list_catalog_models()
    
    if not models:
        print("(none)")
        return
    
    for i, m in enumerate(models, 1):
        print(f"{i}. {m.get('name')}")
        print(f"   ID: {m.get('id')}")
        if m.get('alias'): print(f"   Alias: {m.get('alias')}")
        if m.get('size'): print(f"   Size: {m.get('size')}")
        if m.get('description'): print(f"   Desc: {m.get('description')}")
        print()

def list_loaded_models_command(client: FoundryLocalClient):
    """Command to list models currently loaded locally"""
    print("\n🧠 Loaded Models:")
    print("=" * 60)
    
    models = client.list_loaded_models()
    
    if not models:
        print("(none loaded)")
        return
    
    for i, m in enumerate(models, 1):
        print(f"{i}. {m.get('name')} (status: {m.get('status')})")
        print(f"   ID: {m.get('id')}")
        if m.get('alias'): print(f"   Alias: {m.get('alias')}")
        print()

def chat_completion_command(client: FoundryLocalClient, prompt: str = None, **kwargs):
    """Command to perform chat completion"""
    if prompt:
        # Single prompt mode
        print(f"\n🤖 Prompt: {prompt}")
        print("=" * 60)
        
        response = client.single_prompt(prompt, **kwargs)
        
        if response:
            print(f"Response: {response}")
        else:
            print("❌ Failed to generate response")
    else:
        # Interactive chat mode
        interactive_chat(client, **kwargs)

def interactive_chat(client: FoundryLocalClient, **kwargs):
    """Interactive chat mode"""
    print("\n💬 Interactive Chat Mode")
    print("Commands: quit | clear | catalog | loaded")
    print("=" * 60)
    
    history: List[Dict[str, str]] = []
    
    while True:
        try:
            text = input("You: ").strip()
            if not text:
                continue
            low = text.lower()
            if low in {"q", "quit", "exit"}:
                print("Bye 👋")
                break
            if low == "clear":
                history.clear()
                print("History cleared")
                continue
            if low == "catalog":
                list_catalog_models_command(client)
                continue
            if low == "loaded":
                list_loaded_models_command(client)
                continue
            history.append({"role": "user", "content": text})
            resp = client.chat_completion(history, **kwargs)
            if resp:
                print(f"Assistant: {resp}")
                history.append({"role": "assistant", "content": resp})
            else:
                print("❌ Generation failed")
                history.pop()
        except KeyboardInterrupt:
            print("\nInterrupted. Bye 👋")
            break
        except Exception as e:
            print(f"Error: {e}")

def load_config(config_path: str = "config.json") -> Dict[str, Any]:
    """Load configuration from file"""
    if not Path(config_path).exists():
        return {
            "default_model": "phi-3.5-mini",
            "generation_params": {
                "max_tokens": 1000,
                "temperature": 0.7,
                "top_p": 0.9
            }
        }
    
    try:
        with open(config_path, 'r') as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Failed to load config: {e}")
        return {}

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Microsoft Foundry Local SLM Runner")
    parser.add_argument("--model", default="phi-3.5-mini", help="Model alias to use")
    parser.add_argument("--prompt", help="Single prompt to run")
    parser.add_argument("--interactive", "-i", action="store_true", help="Run in interactive mode")
    parser.add_argument("--list-catalog", action="store_true", help="List available models in the catalog")
    parser.add_argument("--list-loaded", action="store_true", help="List models currently loaded locally")
    parser.add_argument("--config", default="config.json", help="Configuration file path")
    parser.add_argument("--max-tokens", type=int, default=1000, help="Maximum tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.7, help="Temperature for generation")
    parser.add_argument("--top-p", type=float, default=0.9, help="Top-p for generation")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Load configuration
    config = load_config(args.config)
    
    # Override config with command line arguments
    model_alias = args.model or config.get("default_model", "phi-3.5-mini")
    
    # Generation parameters
    gen_params = {
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        **config.get("generation_params", {})
    }
    
    # Initialize client
    try:
        client = FoundryLocalClient(model_alias)
        logger.info("✅ Foundry client initialized successfully")
    except Exception as e:
        logger.error(f"❌ Failed to initialize Foundry client: {e}")
        sys.exit(1)
    
    # Execute commands based on arguments
    if args.list_catalog:
        list_catalog_models_command(client)
    elif args.list_loaded:
        list_loaded_models_command(client)
    elif args.prompt:
        chat_completion_command(client, args.prompt, **gen_params)
    elif args.interactive:
        interactive_chat(client, **gen_params)
    else:
        # Default to interactive mode
        print("No specific command provided, starting interactive mode...")
        interactive_chat(client, **gen_params)

if __name__ == "__main__":
    print("🚀 Microsoft Foundry Local SLM Runner")
    print("=" * 60)
    main()