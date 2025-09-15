# Microsoft Foundry Local SLM Runner

Minimal single-file utility (`main.py`) to interact with Small Language Models through the Microsoft Foundry Local SDK + OpenAI-compatible client.

## ✅ Features
- List catalog models (`--list-catalog`)
- List currently loaded models (`--list-loaded`)
- Run a single prompt (`--prompt ...`)
- Interactive chat mode (default or `--interactive`)
- Adjustable generation params: `--max-tokens`, `--temperature`, `--top-p`
- Config file overrides (`config.json`)

## 📦 Prerequisites
- Python 3.8+
- Foundry Local SDK installed and accessible as `foundry_local`
- A model alias available in Foundry Local (default: `phi-3.5-mini`)

## 🚀 Install
```bash
pip install -r requirements.txt
```

## 🏁 Quick Start
Interactive chat (default):
```bash
python main.py
```

Single prompt:
```bash
python main.py --prompt "Explain the purpose of embeddings"
```

List catalog models:
```bash
python main.py --list-catalog
```

List loaded models:
```bash
python main.py --list-loaded
```

Specify model + params:
```bash
python main.py --model phi-3.5-mini --prompt "Summarize transformers" --max-tokens 200 --temperature 0.6
```

Verbose (debug logging):
```bash
python main.py -v --prompt "Health of the system?"
```

## 🧩 Interactive Commands
When in interactive mode you can type:
- `catalog` – list catalog models
- `loaded` – list currently loaded models
- `clear` – clear conversation history
- `quit` / `exit` / `q` – exit

## ⚙️ Configuration (`config.json`)
Optional file; CLI args override it.
Example:
```json
{
  "default_model": "phi-3.5-mini",
  "generation_params": {
    "max_tokens": 800,
    "temperature": 0.7,
    "top_p": 0.9
  }
}
```

## 📋 CLI Reference
```
--model            Model alias to use (default: phi-3.5-mini)
--prompt           Single prompt text
--interactive, -i  Interactive chat mode
--list-catalog     List catalog models (not necessarily loaded)
--list-loaded      List currently loaded models
--config           Path to config file (default: config.json)
--max-tokens       Max tokens to generate (default: 1000)
--temperature      Sampling temperature (default: 0.7)
--top-p            Top-p nucleus sampling (default: 0.9)
--verbose, -v      Enable debug logging
```

## 🗂 Project Layout
```
chevron_slm_hackathon/
├── main.py
├── config.json        # Optional
├── requirements.txt
└── README.md
```

## 🔍 How It Works
`FoundryLocalClient` wraps `FoundryLocalManager`, obtains the local endpoint, and uses the OpenAI SDK for chat completions. Model alias provided at startup determines which model to reference.

## 🆘 Troubleshooting
| Issue | Tips |
|-------|------|
| ImportError: foundry_local | Verify SDK installation in your active venv |
| No models listed | Ensure Foundry Local service is running and catalog accessible |
| Empty responses | Lower temperature, increase max tokens, check logs with `-v` |

## 📄 License
Internal / Demo use. Add license text if distributing.

---
Happy building 🚀
