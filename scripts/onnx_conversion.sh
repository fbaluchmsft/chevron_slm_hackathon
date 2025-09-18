#convert to onnx with optimum
.venv/bin/optimum-cli export onnx --model merged_model --task text-generation ./merged-onnx-optimum/