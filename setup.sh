#!/usr/bin/env bash
# One-time setup on a rented NVIDIA GPU box (RunPod or similar). Run from the repo root:
#   bash setup.sh
set -euo pipefail

if ! command -v uv >/dev/null 2>&1; then
  echo "Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

# Keep the HF model cache on the big volume if there is one (RunPod mounts /workspace).
if [ -d /workspace ]; then
  export HF_HOME=/workspace/hf_cache
  echo "HF_HOME=$HF_HOME (add 'export HF_HOME=$HF_HOME' to your shell to reuse it)"
fi

echo "Syncing dependencies (including the train group)..."
uv sync --group train

echo "Checking the GPU..."
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
uv run --group train python - <<'EOF'
import torch, bitsandbytes, transformers, peft, trl
assert torch.cuda.is_available(), "CUDA is not visible to PyTorch"
p = torch.cuda.get_device_properties(0)
print(f"torch {torch.__version__} (CUDA {torch.version.cuda}): {p.name}, {p.total_memory / 2**30:.0f} GiB")
print(f"bf16 supported: {torch.cuda.is_bf16_supported()}")
print(f"transformers {transformers.__version__}, peft {peft.__version__}, trl {trl.__version__}, "
      f"bitsandbytes {bitsandbytes.__version__}")
if p.total_memory < 22 * 2**30:
    print("WARNING: under 24 GB; max_length 8192 may not fit.")
EOF

if [ ! -f data/train/train_pc.jsonl ] || [ ! -f data/eval/eval_pc.jsonl ]; then
  uv run python convert.py
fi
echo "Setup OK."
