# -*- coding: utf-8 -*-
"""ComfyUI-SuhosinAudioRestore (Unified Docker & Vast.ai Edition):
48kHz AI Studio Audio Restoration (Resemble Enhance) with multi-path pre-baked weights lookup.
Dialogue-only guard (<d>) is enforced at workflow-graph level (EV-356) so ambient cuts keep natural SFX.
"""
import os
import sys
import types
from pathlib import Path

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
for _pkg_dir in ("/opt/suhosin/audio_restore_pkgs", "/workspace/audio_restore_pkgs"):
    if os.path.isdir(_pkg_dir) and _pkg_dir not in sys.path:
        sys.path.append(_pkg_dir)

import torch
import torchaudio


class _StubMeta(type):
    def __getattr__(cls, _n):
        return _StubCls


class _StubCls(metaclass=_StubMeta):
    def __init__(self, *a, **k):
        pass

    def __call__(self, *a, **k):
        return self

    def __getattr__(self, _n):
        return self

    def __str__(self):
        return ""


class _StubMod(types.ModuleType):
    def __getattr__(self, name):
        return _StubCls


for _opt in (
    "deepspeed", "deepspeed.accelerator", "deepspeed.runtime",
    "deepspeed.runtime.engine", "deepspeed.runtime.utils",
    "celluloid", "ptflops", "tabulate",
    "matplotlib", "matplotlib.pyplot", "pandas", "augment", "parselmouth",
):
    if _opt not in sys.modules:
        sys.modules[_opt] = _StubMod(_opt)


def _resolve_weights_dir() -> Path | None:
    for cand in (
        Path("/opt/suhosin/models/resemble_enhance/enhancer_stage2"),
        Path("/workspace/ComfyUI/models/resemble_enhance/enhancer_stage2"),
        Path("/mnt/suhosin_shared/models/resemble_enhance/enhancer_stage2"),
    ):
        if cand.is_dir():
            return cand
    return None


class SuhosinCloudAudioRestore:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "mode": (["enhance_48k", "denoise_only_48k", "bypass"], {"default": "enhance_48k"}),
                "nfe": ("INT", {"default": 64, "min": 16, "max": 128, "step": 8}),
                "solver": (["midpoint", "rk4", "euler"], {"default": "midpoint"}),
                "lambd": ("FLOAT", {"default": 0.65, "min": 0.0, "max": 1.0, "step": 0.05}),
                "tau": ("FLOAT", {"default": 0.50, "min": 0.0, "max": 1.0, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "restore"
    CATEGORY = "suhosin/audio"

    def restore(self, audio, mode="enhance_48k", nfe=64, solver="midpoint", lambd=0.65, tau=0.50):
        if not isinstance(audio, dict) or "waveform" not in audio or mode == "bypass":
            return (audio,)
        wav = audio["waveform"]
        sr = int(audio.get("sample_rate") or 32000)
        if wav.numel() == 0:
            return (audio,)
        try:
            from resemble_enhance.enhancer.inference import denoise as re_denoise, enhance as re_enhance

            run_dir = _resolve_weights_dir()
            device = "cuda" if torch.cuda.is_available() else "cpu"
            orig_b, orig_c = int(wav.shape[0]), int(wav.shape[1])
            out_batches = []
            for bi in range(orig_b):
                mono = wav[bi].float().mean(dim=0).cpu()
                if mode == "denoise_only_48k":
                    enh, out_sr = re_denoise(mono, sr, device, run_dir=run_dir)
                else:
                    enh, out_sr = re_enhance(
                        mono, sr, device,
                        nfe=int(nfe), solver=str(solver), lambd=float(lambd), tau=float(tau),
                        run_dir=run_dir,
                    )
                enh = enh.detach().float().cpu()
                if enh.dim() == 1:
                    enh = enh.unsqueeze(0)
                if int(out_sr) != 48000:
                    enh = torchaudio.functional.resample(enh, int(out_sr), 48000)
                pk = float(enh.abs().max().item())
                if pk > 0.891:
                    enh = enh * (0.891 / pk)
                if orig_c > 1 and enh.shape[0] == 1:
                    enh = enh.repeat(orig_c, 1)
                out_batches.append(enh)
            out_tensor = torch.stack(out_batches, dim=0)
            return ({"waveform": out_tensor, "sample_rate": 48000},)
        except Exception as exc:
            print(f"[SuhosinCloudAudioRestore] WARN fallback: {exc}", flush=True)
            return (audio,)


NODE_CLASS_MAPPINGS = {"SuhosinCloudAudioRestore": SuhosinCloudAudioRestore}
NODE_DISPLAY_NAME_MAPPINGS = {"SuhosinCloudAudioRestore": "Suhosin Cloud AI Audio Restore (Resemble 48kHz)"}
