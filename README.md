# transcribe.py

Extract audio from a video file and transcribe it locally using [faster-whisper](https://github.com/SYSTRAN/faster-whisper) — no video upload, no external API calls, works fully offline after the model is downloaded.

## Requirements

- Python 3.9+
- [ffmpeg](https://ffmpeg.org/) installed and available on your `PATH`
- `faster-whisper` Python package

### Install

```bash
# ffmpeg
brew install ffmpeg          # macOS
sudo apt install ffmpeg      # Ubuntu / Debian

# Python package
pip install faster-whisper
```

## Usage

```bash
python transcribe.py my_video.mp4
```

This produces `my_video.txt` next to the video (plain text transcript).

### Options

| Flag | Description | Default |
|---|---|---|
| `--model` | Model size: `tiny`, `base`, `small`, `medium`, `large-v3`. Bigger = more accurate, slower. | `medium` |
| `--lang` | Force a language code (e.g. `en`, `ru`, `es`). Omit to auto-detect. | auto-detect |
| `--srt` | Also write an `.srt` subtitle file with timestamps. | off |
| `--hf-token` | Hugging Face access token, used when downloading model weights. Suppresses the "unauthenticated requests" warning and gives higher rate limits. Can also be set via the `HF_TOKEN` environment variable. | none |

### Examples

Transcribe with default settings:

```bash
python transcribe.py lecture.mp4
```

Use a larger, more accurate model and also generate subtitles:

```bash
python transcribe.py lecture.mp4 --model large-v3 --srt
```

Force Russian language and suppress the HF Hub warning:

```bash
python transcribe.py lecture.mp4 --lang ru --hf-token hf_xxxxxxxxxxxxxxxxxxxx
```

Or set the token once per shell session:

```bash
export HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxx
python transcribe.py lecture.mp4
```

Get a free token at https://huggingface.co/settings/tokens (read-only scope is sufficient).

## How it works

1. **Audio extraction** — `ffmpeg` pulls the audio track out of the video and converts it to mono 16kHz WAV, the format Whisper expects.
2. **Transcription** — `faster-whisper` (a fast CTranslate2-based reimplementation of OpenAI's Whisper) transcribes the audio, with voice-activity detection (VAD) enabled to skip silence and speed things up.
3. **Output** — a `.txt` transcript is always written; pass `--srt` for a timestamped subtitle file too.
4. The intermediate `.wav` file is deleted automatically after transcription.

## Performance notes

- Runs on CPU by default (`compute_type="int8"`), which works fine but is slower for large models.
- If you have an NVIDIA GPU with CUDA installed, edit the `WhisperModel(...)` call in the script to use `device="cuda", compute_type="float16"` for a significant speed boost.
- For a rough guide: `medium` on CPU processes a 10–20 minute video in about 5–15 minutes, depending on your hardware. Use `small` for faster/rougher results, or `large-v3` (ideally with a GPU) for best accuracy.

## Troubleshooting

- **`ffmpeg: command not found`** — ffmpeg isn't installed or isn't on your `PATH`. Reinstall it and restart your terminal.
- **Warning about unauthenticated Hugging Face requests** — pass `--hf-token` or set `HF_TOKEN`; see [Options](#options) above.
- **Wrong language detected** — pass `--lang` explicitly with the correct ISO 639-1 code.
