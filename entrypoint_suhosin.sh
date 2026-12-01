#!/usr/bin/env bash
# ==============================================================================
# Suhosin Unified Zero-Install Boot Script (Vast.ai / Any Cloud GPU Compatible)
#   SUHOSIN_ROLE=stage1    -> Downloads H3 BF16 + Pika 8-step HD + Qwen 8-bit + Sol VAE (82.43 GB, ~90s @ 8Gbps)
#   SUHOSIN_ROLE=stage2_2k -> Downloads FlashVSR-v1.1 weights only (6.95 GB, ~18-21s @ 3Gbps)
#   SUHOSIN_ROLE=all       -> Downloads both (89.38 GB)
# Starts live HTTP status server on :8189 (/boot.log, /ready_meta.json) and ComfyUI on :8188.
# ==============================================================================
set -uo pipefail

ROLE="${SUHOSIN_ROLE:-stage1}"
M="/workspace/ComfyUI/models"
SRV="/workspace/srv"
LOG="$SRV/boot.log"
T0=$(date +%s)

mkdir -p "$SRV" "$M/diffusion_models" "$M/loras" "$M/text_encoders" "$M/vae" "$M/FlashVSR-v1.1" \
         /workspace/ComfyUI/input /workspace/ComfyUI/output /workspace/ComfyUI/temp

# Start lightweight status server on :8189 if not already running
if ! ss -tln 2>/dev/null | grep -q ':8189 '; then
  cat << 'PYSRV' > /tmp/suhosin_status_srv.py
import http.server, os, socketserver
os.makedirs("/workspace/srv", exist_ok=True)
os.chdir("/workspace/srv")
class H(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a): pass
socketserver.TCPServer.allow_reuse_address = True
with socketserver.TCPServer(("0.0.0.0", 8189), H) as httpd:
    httpd.serve_forever()
PYSRV
  nohup python3 /tmp/suhosin_status_srv.py >/dev/null 2>&1 &
fi

exec > "$LOG" 2>&1

dl_safe() {
  local dir="$1" out="$2" url="$3"
  local dst="$dir/$out"
  for attempt in 1 2 3 4 5; do
    if [ -s "$dst" ] && [ ! -f "${dst}.aria2" ]; then
      echo "[$(date -Iseconds)] [DL HIT] $out ($(stat -c%s "$dst") bytes)"
      return 0
    fi
    if aria2c -c -x 16 -s 16 -k 2M --file-allocation=none --auto-file-renaming=false \
      --max-tries=10 --retry-wait=2 --connect-timeout=15 --timeout=60 \
      --console-log-level=warn -d "$dir" -o "$out" "$url"; then
      if [ -s "$dst" ] && [ ! -f "${dst}.aria2" ]; then
        echo "[$(date -Iseconds)] [DL OK] $out ($(stat -c%s "$dst") bytes)"
        return 0
      fi
    fi
    sleep 2
  done
  echo "[FATAL] Failed to download $out after 5 retries"
  return 1
}

echo "[$(date -Iseconds)] === SUHOSIN CUSTOM DOCKER ZERO-INSTALL BOOT (ROLE=$ROLE) ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

T_DL0=$(date +%s)
PIDS=()

if [ "$ROLE" = "stage1" ] || [ "$ROLE" = "all" ]; then
  dl_safe "$M/diffusion_models" "minimax_h3_ref2va_pruned_bf16.safetensors" \
    "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_ref2va_pruned_bf16.safetensors" & PIDS+=($!)
  dl_safe "$M/text_encoders" "qwen3vl_32b_minimax_h3_int8_convrot.safetensors" \
    "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors" & PIDS+=($!)
  dl_safe "$M/loras" "pika_h3_flex_turbo_8step_hd_ref2va.safetensors" \
    "https://huggingface.co/Pika-Labs/Pika-H3-Flex-Turbo-LoRA/resolve/main/pika_h3_flex_turbo_8step_hd_ref2va.safetensors" & PIDS+=($!)
  dl_safe "$M/vae" "minimax_h3_sol_vae_fp16.safetensors" \
    "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_sol_vae_fp16.safetensors" & PIDS+=($!)
  dl_safe "$M/vae" "minimax_h3_audio_vae_fp32.safetensors" \
    "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors" & PIDS+=($!)
fi

if [ "$ROLE" = "stage2_2k" ] || [ "$ROLE" = "all" ]; then
  dl_safe "$M/FlashVSR-v1.1" "diffusion_pytorch_model_streaming_dmd.safetensors" \
    "https://huggingface.co/JunhaoZhuang/FlashVSR-v1.1/resolve/main/diffusion_pytorch_model_streaming_dmd.safetensors" & PIDS+=($!)
  dl_safe "$M/FlashVSR-v1.1" "LQ_proj_in.ckpt" \
    "https://huggingface.co/JunhaoZhuang/FlashVSR-v1.1/resolve/main/LQ_proj_in.ckpt" & PIDS+=($!)
  dl_safe "$M/FlashVSR-v1.1" "TCDecoder.ckpt" \
    "https://huggingface.co/JunhaoZhuang/FlashVSR-v1.1/resolve/main/TCDecoder.ckpt" & PIDS+=($!)
  dl_safe "$M/FlashVSR-v1.1" "Wan2.1_VAE.pth" \
    "https://huggingface.co/JunhaoZhuang/FlashVSR-v1.1/resolve/main/Wan2.1_VAE.pth" & PIDS+=($!)
fi

DL_FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || DL_FAIL=1
done
if [ "$DL_FAIL" -ne 0 ]; then
  echo "[FATAL] Model download failed!"
  exit 1
fi
T_DL1=$(date +%s)
DL_SEC=$((T_DL1 - T_DL0))

# Probe capabilities & write ready_meta.json
python3 - << PYMETA
import json, os, pathlib, subprocess, torch
role = os.environ.get("SUHOSIN_ROLE", "stage1")
dl_sec = int("${DL_SEC}")
total_bytes = sum(p.stat().st_size for p in pathlib.Path("/workspace/ComfyUI/models").rglob("*") if p.is_file())
sage_ok = False
try:
    import sageattention
    sage_ok = True
except Exception:
    sage_ok = False
audio_ok = pathlib.Path("/opt/suhosin/models/resemble_enhance/enhancer_stage2/ds/G/default/mp_rank_00_model_states.pt").is_file()
nvenc_ok = False
try:
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.1", "-c:v", "h264_nvenc", "-f", "null", "-"], capture_output=True, timeout=10)
    nvenc_ok = (r.returncode == 0)
except Exception:
    nvenc_ok = False
meta = {
    "customDocker": True,
    "role": role,
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
    "vramGb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2) if torch.cuda.is_available() else 0,
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "installSec": 0,
    "dlSec": dl_sec,
    "dlGb": round(total_bytes / 1e9, 2),
    "avgSpeedMBs": round((total_bytes / 1e6) / max(dl_sec, 1), 1),
    "sage22Ok": sage_ok,
    "resemble48kBaked": audio_ok,
    "nvencOk": nvenc_ok,
}
pathlib.Path("/workspace/srv/ready_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("READY_META:", json.dumps(meta))
PYMETA

echo "[$(date -Iseconds)] Models ready in ${DL_SEC}s (install=0s, ROLE=$ROLE) — launching ComfyUI :8188..."

EXTRA_FLAGS=""
if [ "$ROLE" = "stage1" ] || [ "$ROLE" = "all" ]; then
  EXTRA_FLAGS="--use-sage-attention"
fi

exec env TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python3 /workspace/ComfyUI/main.py \
  --listen 0.0.0.0 --port 8188 \
  --disable-dynamic-vram --disable-smart-memory \
  $EXTRA_FLAGS
