#!/usr/bin/env python3
"""
transcribe.py — Extract audio from a video and transcribe it locally with Whisper.

Usage:
    python transcribe.py input_video.mp4 [--model medium] [--lang en] [--srt] [--hf-token YOUR_TOKEN]

The Hugging Face token can also be set via the HF_TOKEN environment variable
instead of passing --hf-token, e.g.:
    export HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxx
    python transcribe.py input_video.mp4
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from faster_whisper import WhisperModel


def extract_audio(video_path: Path, audio_path: Path) -> None:
    """Extract mono 16kHz WAV audio using ffmpeg — the format Whisper expects."""
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-vn",                 # no video
        "-ac", "1",            # mono
        "-ar", "16000",        # 16kHz sample rate
        "-acodec", "pcm_s16le",
        str(audio_path),
    ]
    print(f"Extracting audio -> {audio_path}")
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def transcribe(audio_path: Path, model_size: str, language: str | None):
    print(f"Loading Whisper model: {model_size}")
    # device="cpu" with compute_type="int8" works fine without a GPU
    # if you have an NVIDIA GPU: device="cuda", compute_type="float16"
    model = WhisperModel(model_size, device="cpu", compute_type="int8")

    print("Transcribing (this can take a while for long videos)...")
    segments, info = model.transcribe(
        str(audio_path),
        language=language,     # None = auto-detect
        beam_size=5,
        vad_filter=True,       # skips silence, improves speed/accuracy
    )

    print(f"Detected language: {info.language} (p={info.language_probability:.2f})")
    return list(segments)  # materialize generator so we can use it twice


def write_txt(segments, out_path: Path):
    with open(out_path, "w", encoding="utf-8") as f:
        for seg in segments:
            f.write(seg.text.strip() + " ")
    print(f"Transcript saved -> {out_path}")


def write_srt(segments, out_path: Path):
    def fmt(t: float) -> str:
        h, rem = divmod(t, 3600)
        m, s = divmod(rem, 60)
        ms = int((s - int(s)) * 1000)
        return f"{int(h):02}:{int(m):02}:{int(s):02},{ms:03}"

    with open(out_path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, 1):
            f.write(f"{i}\n{fmt(seg.start)} --> {fmt(seg.end)}\n{seg.text.strip()}\n\n")
    print(f"SRT saved -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--model", default="medium",
                         choices=["tiny", "base", "small", "medium", "large-v3"],
                         help="Bigger = more accurate, slower. 'medium' is a good default.")
    parser.add_argument("--lang", default=None, help="e.g. 'en', 'ru', 'es'. Omit to auto-detect.")
    parser.add_argument("--srt", action="store_true", help="Also output an .srt subtitle file")
    parser.add_argument("--hf-token", default=None,
                         help="Hugging Face access token. Suppresses the 'unauthenticated "
                              "requests' warning and raises rate limits when downloading "
                              "model weights. Can also be set via the HF_TOKEN env var.")
    args = parser.parse_args()

    if not args.video.exists():
        sys.exit(f"File not found: {args.video}")

    # Resolve token: CLI flag takes priority over an existing env var.
    token = args.hf_token or os.environ.get("HF_TOKEN")
    if token:
        os.environ["HF_TOKEN"] = token
        # huggingface_hub also recognizes this older var name in some versions.
        os.environ["HUGGING_FACE_HUB_TOKEN"] = token
    else:
        print(
            "Note: no HF token provided. This is fine — model download will still work — "
            "but you'll see a warning about unauthenticated requests. Pass --hf-token or "
            "set HF_TOKEN to silence it.",
            file=sys.stderr,
        )

    audio_path = args.video.with_suffix(".wav")
    txt_path = args.video.with_suffix(".txt")
    srt_path = args.video.with_suffix(".srt")

    extract_audio(args.video, audio_path)
    segments = transcribe(audio_path, args.model, args.lang)
    write_txt(segments, txt_path)
    if args.srt:
        write_srt(segments, srt_path)

    audio_path.unlink()  # cleanup intermediate wav


if __name__ == "__main__":
    main()