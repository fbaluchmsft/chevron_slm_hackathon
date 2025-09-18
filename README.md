# SLM Edge Hackathon – ONNX Runtime

This project was created as part of a **hackathon** to explore the feasibility of running **Small Language Models (SLMs) on the edge** using **ONNX Runtime**.  
The workflow demonstrates fine-tuning, merging adapters, converting to ONNX, validating the model, and finally wrapping the SLM in an agent.

---

## Project Workflow

1. **Fine-tune the base model**  
   - Use [`fine_tune_slm_demo.py`](src/fine_tune_slm_demo.py) to fine-tune a base model pulled via the Hugging Face CLI.  
   - Relies on `datasets`, `peft`, and `accelerate` for parameter-efficient fine-tuning.

2. **Merge base and LoRA adapter**  
   - After fine-tuning, run [`prep_and_convert_slm.py`](src/prep_and_convert_slm.py) to merge the base model with its LoRA adapter into a single model directory.

3. **Convert to ONNX**  
   - Use the shell script [`onnx_conversion.sh`](scripts/onnx_conversion.sh) to export the merged model into **ONNX format**.  
   - Internally, this leverages [`onnx_conversion.py`](src/onnx_conversion.py).

4. **Validate ONNX model**  
   - Run [`onnx_load_validation.py`](src/onnx_load_validation.py) to ensure the newly converted ONNX model can be loaded and used for inference.

5. **Run an SLM agent on the edge**  
   - Wrap the ONNX model into an agent with [`slm_qa_agent.py`](src/slm_qa_agent.py).  
   - This script provides a simple QA-style agent interface, enabling you to interact with the SLM running locally.

6. **Optional: Foundry Local Client test**  
   - [`foundry_local_client.py`](src/foundry_local_client.py) contains a test of the Microsoft Foundry Local SDK integration. This is not the primary flow but can be used for local experiments.

---

## Repository Structure

```
├── README.md
├── requirements.txt
├── scripts
│   └── onnx_conversion.sh
└── src
    ├── fine_tune_slm_demo.py
    ├── foundry_local_client.py
    ├── onnx_conversion.py
    ├── onnx_load_validation.py
    ├── prep_and_convert_slm.py
    └── slm_qa_agent.py
```

---

## Requirements

Key dependencies are listed in [`requirements.txt`](requirements.txt):

- **Model + Training:** `torch`, `transformers`, `datasets`, `peft`, `accelerate`
- **ONNX Runtime:** `onnx`, `onnxruntime`, `optimum[onnxruntime]`, `onnx-simplifier`, `onnxruntime-tools`, `onnxscript`
- **Foundry SDK:** `foundry-local-sdk`
- **Other utilities:** `requests`, `timm`

Install them with:

```bash
pip install -r requirements.txt
```

---

## Example Usage

```bash
# 1. Fine-tune model
python src/fine_tune_slm_demo.py --model meta-llama/Llama-3.2-1B --dataset my_dataset

# 2. Merge base and adapter
python src/prep_and_convert_slm.py --base ./base_model --adapter ./lora_adapter --output ./merged_model

# 3. Convert to ONNX
bash scripts/onnx_conversion.sh ./merged_model ./onnx_model

# 4. Validate ONNX model
python src/onnx_load_validation.py --model ./onnx_model

# 5. Run SLM QA agent
python src/slm_qa_agent.py --model ./onnx_model
```
