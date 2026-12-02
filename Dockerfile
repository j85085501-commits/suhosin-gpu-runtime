# ==============================================================================
# Suhosin Unified GPU Runtime Image (Stage-1 H3 736p + Stage-2 FlashVSR 2K + 48kHz Audio)
# - Base: CUDA 13.0 + PyTorch 2.13 + Python 3.12 (Blackwell RTX PRO 6000 / RTX 5090 SM120)
# - Zero runtime apt/pip/nvcc compilation -> Fixed ~1m 30s boot (Stage-1) / ~30s boot (Stage-2)
# - Published at: ghcr.io/j85085501-commits/suhosin-h3-cu130:v1
# ==============================================================================
FROM public.ecr.aws/a2b7e2y7/ecolink/gpu-base-cu130:v0.1.0

LABEL org.opencontainers.image.source="https://github.com/j85085501-commits/suhosin-gpu-runtime" \
      org.opencontainers.image.description="Suhosin Unified Blackwell SM120 GPU Runtime (ComfyUI + SageAttention 2.2 + FlashVSR v1.1 + Resemble Enhance 48kHz + NVENC 0px Save)" \
      org.opencontainers.image.licenses="MIT"

ARG MAX_JOBS=4

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    CUDA_HOME=/usr/local/cuda \
    PATH="/usr/local/cuda/bin:/root/.local/bin:${PATH}" \
    TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    NVIDIA_DRIVER_CAPABILITIES=all \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    SUHOSIN_ROLE=stage1

# 1. System tools (aria2 16-split downloader, ffmpeg, libsndfile, build tools for SM120 SageAttention)
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
      aria2 git ffmpeg ca-certificates curl libsndfile1 build-essential ninja-build \
    && rm -rf /var/lib/apt/lists/* \
    && curl -LsSf https://astral.sh/uv/install.sh | sh

WORKDIR /workspace

# 2. Core ComfyUI + KJNodes + FlashVSR_Ultra_Fast (system Python 3.12, preserving PyTorch 2.13+cu130)
RUN git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git /workspace/ComfyUI \
 && git clone --depth 1 https://github.com/kijai/ComfyUI-KJNodes.git /workspace/ComfyUI/custom_nodes/ComfyUI-KJNodes \
 && git clone --depth 1 https://github.com/lihaoyun6/ComfyUI-FlashVSR_Ultra_Fast.git /workspace/ComfyUI/custom_nodes/ComfyUI-FlashVSR_Ultra_Fast \
 && grep -Ev '^(torch|torchvision|torchaudio|triton|comfyui-workflow-templates|comfyui-embedded-docs)\b' \
      /workspace/ComfyUI/requirements.txt > /tmp/req_comfy.txt \
 && grep -Ev '^(torch|torchvision|torchaudio|triton)\b' \
      /workspace/ComfyUI/custom_nodes/ComfyUI-KJNodes/requirements.txt > /tmp/req_kj.txt \
 && grep -Ev '^(torch|torchvision|torchaudio|triton)\b' \
      /workspace/ComfyUI/custom_nodes/ComfyUI-FlashVSR_Ultra_Fast/requirements.txt > /tmp/req_fvr.txt \
 && uv pip install --system --break-system-packages --no-upgrade --no-cache \
      -r /tmp/req_comfy.txt -r /tmp/req_kj.txt -r /tmp/req_fvr.txt \
      av imageio-ffmpeg einops huggingface_hub hf_transfer \
 && rm -rf /tmp/req_*.txt /root/.cache/uv /root/.cache/pip

# 3. Native Blackwell SM120 SageAttention 2.2 (compiled ONCE against exact PyTorch 2.13+cu130 -> 0s at runtime!)
#    Installs CUDA 13.0 nvcc build tools temporarily and purges them in the SAME layer to keep final image lean!
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends python3.12-dev \
 && curl -fsSL "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb" -o /tmp/cuda-keyring.deb \
 && dpkg -i /tmp/cuda-keyring.deb && rm -f /tmp/cuda-keyring.deb \
 && apt-get update -qq \
 && apt-get install -y -qq --no-install-recommends cuda-minimal-build-13-0 cuda-libraries-dev-13-0 cuda-cccl-13-0 \
 && git clone --depth 1 https://github.com/thu-ml/SageAttention.git /tmp/SageAttention \
 && cd /tmp/SageAttention \
 && CUDA_HOME=/usr/local/cuda-13.0 PATH="/usr/local/cuda-13.0/bin:${PATH}" \
      TORCH_CUDA_ARCH_LIST="12.0" MAX_JOBS="${MAX_JOBS}" EXT_PARALLEL=2 NVCC_APPEND_FLAGS="--threads 4" \
      python3 -m pip install --no-build-isolation --no-deps --no-cache-dir --break-system-packages . \
 && cd /workspace && rm -rf /tmp/SageAttention /root/.cache/pip \
 && python3 -c "import torch; from sageattention import sageattn_qk_int8_pv_fp16_cuda; print('SAGE22_SM120_OK:', torch.__version__, sageattn_qk_int8_pv_fp16_cuda)" \
 && apt-get purge -y -qq cuda-minimal-build-13-0 cuda-libraries-dev-13-0 cuda-cccl-13-0 \
 && apt-get autoremove -y -qq && rm -rf /var/lib/apt/lists/*

# 4. Isolated 48kHz AI Studio Audio Restore (Resemble Enhance + NumPy 2.x fix + 681MB weights pre-baked!)
RUN mkdir -p /opt/suhosin/audio_restore_pkgs /opt/suhosin/models/resemble_enhance \
 && uv pip install --system --no-deps --no-cache --target /opt/suhosin/audio_restore_pkgs \
      resemble-enhance omegaconf antlr4-python3-runtime soundfile cffi pycparser \
      scipy rich markdown-it-py mdurl pygments joblib librosa audioread pooch \
      decorator soxr msgpack lazy-loader \
 && python3 -c "from pathlib import Path; \
      p = Path('/opt/suhosin/audio_restore_pkgs/resemble_enhance/enhancer/lcfm/cfm.py'); \
      s = p.read_text('utf-8'); \
      old = 'a = float(scipy.optimize.fsolve(lambda a: h(1 / n, a) - 0.5, x0=0))'; \
      new = 'a = float(scipy.optimize.fsolve(lambda a: h(1 / n, a) - 0.5, x0=0)[0])'; \
      assert old in s or new in s, 'cfm.py pattern not found'; \
      p.write_text(s.replace(old, new), 'utf-8'); \
      print('RESEMBLE_NUMPY2_PATCH_OK')" \
 && python3 -c "from huggingface_hub import snapshot_download; \
      snapshot_download('ResembleAI/resemble-enhance', \
        allow_patterns=['enhancer_stage2/**'], \
        local_dir='/opt/suhosin/models/resemble_enhance')" \
 && rm -rf /root/.cache/huggingface /root/.cache/uv /root/.cache/pip

# 5. Suhosin Built-in Custom Nodes & Zero-Install Boot Script
COPY custom_nodes/ComfyUI-SuhosinAudioRestore /workspace/ComfyUI/custom_nodes/ComfyUI-SuhosinAudioRestore
COPY custom_nodes/SuhosinFastNodes /workspace/ComfyUI/custom_nodes/SuhosinFastNodes
COPY entrypoint_suhosin.sh /opt/suhosin/entrypoint_suhosin.sh
RUN sed -i 's/\r$//' /opt/suhosin/entrypoint_suhosin.sh \
 && chmod +x /opt/suhosin/entrypoint_suhosin.sh \
 && mkdir -p /workspace/ComfyUI/models/diffusion_models \
             /workspace/ComfyUI/models/loras \
             /workspace/ComfyUI/models/text_encoders \
             /workspace/ComfyUI/models/vae \
             /workspace/ComfyUI/models/FlashVSR-v1.1 \
             /workspace/ComfyUI/input /workspace/ComfyUI/output /workspace/ComfyUI/temp \
 && python3 -c "import sys; sys.path.insert(0, '/workspace/ComfyUI/custom_nodes/ComfyUI-SuhosinAudioRestore'); \
      import __init__ as aud_mod; import torch, sageattention; \
      from resemble_enhance.enhancer.inference import enhance; \
      from pathlib import Path; \
      w = Path('/opt/suhosin/models/resemble_enhance/enhancer_stage2/ds/G/default/mp_rank_00_model_states.pt'); \
      assert w.is_file() and w.stat().st_size > 100_000_000, f'Missing weights: {w}'; \
      print('BUILD_SELFTEST_OK: torch=', torch.__version__, 'node=', aud_mod.SuhosinCloudAudioRestore.__name__, 'resemble_weights_mb=', round(w.stat().st_size/1e6, 1))"

EXPOSE 8188 8189
