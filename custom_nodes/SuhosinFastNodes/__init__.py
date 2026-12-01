# -*- coding: utf-8 -*-
"""SuhosinFastNodes:
GPU-batched aspect-preserving 2560x1440 bicubic resize + ffmpeg h264_nvenc (with ultra-fast
multithreaded libx264 veryfast fallback when host Docker omits NVENC video capabilities).
Replaces ComfyUI's 309s single-threaded software CreateVideo/SaveVideo with a ~5-15s save step.
"""
import os
import subprocess
import tempfile
import time
import wave

import folder_paths
import numpy as np
import torch
import torch.nn.functional as F


def _probe_nvenc() -> bool:
    try:
        r = subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                "-i", "color=c=black:s=256x256:d=0.1",
                "-c:v", "h264_nvenc", "-f", "null", "-",
            ],
            capture_output=True,
            timeout=10,
        )
        return r.returncode == 0
    except Exception:
        return False


class SuhosinNvencSaveVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0}),
                "filename_prefix": ("STRING", {"default": "suhosin/nvenc_2k"}),
                "target_w": ("INT", {"default": 2560, "min": 64, "max": 7680}),
                "target_h": ("INT", {"default": 1440, "min": 64, "max": 4320}),
                "cq": ("INT", {"default": 16, "min": 10, "max": 30}),
            },
            "optional": {
                "audio": ("AUDIO",),
            },
        }

    RETURN_TYPES = ()
    FUNCTION = "save_video"
    OUTPUT_NODE = True
    CATEGORY = "Suhosin"

    def save_video(
        self,
        images,
        fps=24.0,
        filename_prefix="suhosin/nvenc_2k",
        target_w=2560,
        target_h=1440,
        cq=16,
        audio=None,
    ):
        t0 = time.time()
        out_root = folder_paths.get_output_directory()
        full_out_folder, fname, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, out_root, target_w, target_h
        )
        os.makedirs(full_out_folder, exist_ok=True)
        mp4_name = f"{fname}_{counter:05}_.mp4"
        mp4_path = os.path.join(full_out_folder, mp4_name)

        wav_path = None
        if audio is not None and isinstance(audio, dict) and "waveform" in audio:
            wf = audio["waveform"]
            sr = int(audio.get("sample_rate") or 32000)
            if isinstance(wf, torch.Tensor):
                arr = wf.detach().cpu().float().numpy()
                if arr.ndim == 3:
                    arr = arr[0]
                if arr.ndim == 1:
                    arr = arr[None, :]
                arr = np.clip(arr.T, -1.0, 1.0)
                pcm = (arr * 32767.0).astype(np.int16)
                wav_path = os.path.join(tempfile.gettempdir(), f"shs_aud_{int(time.time()*1000)}.wav")
                with wave.open(wav_path, "wb") as wf_out:
                    wf_out.setnchannels(pcm.shape[1])
                    wf_out.setsampwidth(2)
                    wf_out.setframerate(sr)
                    wf_out.writeframes(pcm.tobytes())

        use_nvenc = _probe_nvenc()
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{target_w}x{target_h}", "-pix_fmt", "rgb24",
            "-r", f"{float(fps):.6f}", "-i", "-",
        ]
        if wav_path:
            cmd += ["-i", wav_path, "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "256k", "-shortest"]
        if use_nvenc:
            cmd += [
                "-c:v", "h264_nvenc", "-preset", "p4", "-tune", "hq",
                "-rc", "vbr", "-cq", str(int(cq)), "-b:v", "0",
                "-maxrate", "30M", "-bufsize", "60M",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", mp4_path,
            ]
        else:
            cmd += [
                "-c:v", "libx264", "-preset", "veryfast", "-crf", str(int(cq)),
                "-threads", "0", "-pix_fmt", "yuv420p", "-movflags", "+faststart", mp4_path,
            ]

        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        N, H, W, C = images.shape
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        need_resize = (H != target_h or W != target_w)
        chunk_sz = 24
        for start in range(0, N, chunk_sz):
            sub = images[start : start + chunk_sz].to(device, dtype=torch.float32, non_blocking=True)
            if need_resize:
                sub = sub.permute(0, 3, 1, 2)
                src_ar = W / float(H)
                dst_ar = target_w / float(target_h)
                if src_ar > dst_ar + 1e-4:
                    new_w = int(round(H * dst_ar))
                    x0 = max(0, (W - new_w) // 2)
                    sub = sub[:, :, :, x0 : x0 + new_w]
                elif src_ar < dst_ar - 1e-4:
                    new_h = int(round(W / dst_ar))
                    y0 = max(0, (H - new_h) // 2)
                    sub = sub[:, :, y0 : y0 + new_h, :]
                if sub.shape[2] != target_h or sub.shape[3] != target_w:
                    sub = F.interpolate(sub, size=(target_h, target_w), mode="bicubic", align_corners=False)
                sub = sub.permute(0, 2, 3, 1)
            buf = (sub.clamp_(0.0, 1.0) * 255.0).round_().to(torch.uint8).cpu().numpy().tobytes()
            proc.stdin.write(buf)
        proc.stdin.close()
        stderr_b = proc.stderr.read().decode("utf-8", "ignore")
        rc = proc.wait()
        if wav_path and os.path.exists(wav_path):
            try:
                os.remove(wav_path)
            except Exception:
                pass
        if rc != 0:
            raise RuntimeError(f"SuhosinNvencSaveVideo ffmpeg rc={rc}: {stderr_b[:600]}")
        dt = round(time.time() - t0, 2)
        sz_mb = round(os.path.getsize(mp4_path) / 1e6, 2)
        print(
            f"[SuhosinNvencSaveVideo] DONE encoder={'h264_nvenc' if use_nvenc else 'libx264_fast'} "
            f"frames={N} src={W}x{H} -> {target_w}x{target_h} in {dt}s ({sz_mb}MB)",
            flush=True,
        )
        return {"ui": {"videos": [{"filename": mp4_name, "subfolder": subfolder, "type": "output"}]}}


class SuhosinPadToMultiple64:
    """Reflect-pads 1280x736 -> 1280x768 so FlashVSR tiled_dit (768x768 -> 1536x1536, divisible by 128)
    produces ZERO bottom black-bar pixels and 1:1 native 2560x1440 center-crop with only 2 tiles."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "multiple": ("INT", {"default": 64, "min": 16, "max": 256}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "pad_frames"
    CATEGORY = "Suhosin"

    def pad_frames(self, images, multiple=64):
        N, H, W, C = images.shape
        tgt_h = ((H + multiple - 1) // multiple) * multiple
        tgt_w = ((W + multiple - 1) // multiple) * multiple
        if tgt_h == H and tgt_w == W:
            return (images,)
        ph = tgt_h - H
        pw = tgt_w - W
        pt, pb = ph // 2, ph - (ph // 2)
        pl, pr = pw // 2, pw - (pw // 2)
        out = []
        for s in range(0, N, 64):
            chunk = images[s : s + 64].permute(0, 3, 1, 2)
            chunk = F.pad(chunk, (pl, pr, pt, pb), mode="reflect")
            out.append(chunk.permute(0, 2, 3, 1))
        return (torch.cat(out, dim=0),)


NODE_CLASS_MAPPINGS = {
    "SuhosinNvencSaveVideo": SuhosinNvencSaveVideo,
    "SuhosinPadToMultiple64": SuhosinPadToMultiple64,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "SuhosinNvencSaveVideo": "Suhosin NVENC Fast Save Video",
    "SuhosinPadToMultiple64": "Suhosin Pad To Multiple 64 (0px FlashVSR Fix)",
}
