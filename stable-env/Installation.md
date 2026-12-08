# 1. Install PyTorch
python -m pip install \
  --index-url https://download.pytorch.org/whl/cu128 \
  "torch==2.11.0"

# 2. Install matching Torchvision
python -m pip install \
  --force-reinstall --no-deps \
  --index-url https://download.pytorch.org/whl/cu128 \
  "torchvision==0.26.0"

# 3. Install the remaining dependencies
python -m pip install -r requirements.txt

# 4. Install the exact FlashAttention wheel
python -m pip install \
  "https://github.com/lesj0610/flash-attention/releases/download/v2.8.3-cu12-torch2.11/flash_attn-2.8.3+cu12torch2.11cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"

# 5. Check dependencies
python -m pip check

**NOTE: tested on an NVIDIA L40 with CUDA 12.8 and 13.0.**
**NOTE: VLLM experiment was not performed using this environment since vllm was clashing with unsloth in our setup. A vllm based env is also provided in vllm-requiremets.txt**

# How to run: 
```bash
git clone https://github.com/shivrajanand/poetrygen_new.git

cd poetrygen_new

cd stable-env

bash install.sh
```