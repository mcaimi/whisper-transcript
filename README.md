# whisper-transcript

Speech-to-text transcription and translation using OpenAI Whisper models, with a REST API (OpenAPI/Swagger) and a web UI built with React and shadcn/ui. Models run either on HuggingFace `transformers` (PyTorch) or, optionally, on [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (CTranslate2).

Upload an audio or video file, inspect its waveform and spectrograms, transcribe or translate it, follow the timeline in sync with playback, and export the result as plain text, Markdown, SRT, WebVTT or JSON.

This project is a direct continuation/rewrite effort of the Speech2Text demo found in [LlamaChat](https://github.com/mcaimi/llamachat)

![Screenshot](assets/screenshot.png)

## Architecture

```
whisper-transcript/
├── src/whisper_transcript/
│   ├── __main__.py           # `whisper_transcript` command: starts the server
│   ├── parameters.yaml       # default configuration
│   ├── core/                 # framework-independent logic
│   │   ├── config.py         # YAML + environment configuration (pydantic)
│   │   ├── device.py         # accelerator detection (CUDA / MPS / CPU)
│   │   ├── audio.py          # decoding, 16 kHz mono resampling, WAV encoding
│   │   ├── analysis.py       # waveform peaks, power / mel spectrogram images
│   │   ├── models.py         # HuggingFace download + engine lifecycle
│   │   ├── engines/          # inference backends (transformers, faster-whisper)
│   │   ├── transcribe.py     # decode options, results, long-form decoding (transformers)
│   │   ├── languages.py      # Whisper language names <-> codes
│   │   └── export.py         # txt / md / srt / vtt / json exporters
│   ├── api/                  # FastAPI application
│   │   ├── app.py            # app factory, serves the built web UI
│   │   ├── schemas.py        # request/response models (OpenAPI)
│   │   ├── services.py       # shared services wiring
│   │   ├── jobs.py           # background job queue (one job at a time)
│   │   ├── storage.py        # temporary media storage with expiry
│   │   └── routes/           # system, media and transcription endpoints
│   └── static/               # built web UI (generated, not versioned)
├── frontend/                 # React + TypeScript + Tailwind + shadcn/ui (Vite)
└── tests/                    # pytest suite (no model download required)
```

### How it works

**Audio pipeline**: files are decoded with `torchcodec`, downmixed and resampled to 16 kHz mono once at upload time. Video containers (mp4) are supported through their audio track.

**Inference backends**: every model in the configuration declares a backend.

| | transformers | faster-whisper |
|---|---|---|
| Runtime | PyTorch | CTranslate2 |
| Devices | CUDA, Apple Silicon (MPS), CPU | CUDA, CPU (no MPS: runs on CPU on Apple Silicon) |
| Precision | `float16` on CUDA, `float32` otherwise | `float16` / `int8_float16` on CUDA, `int8` on CPU; configurable per model |
| Long audio | sequential windows (see below) | handled by the library |
| Beam search | yes (default: greedy) | yes (default: 5) |
| Skip silence (VAD) | no | yes (Silero VAD) |
| Language detection | yes | yes, with confidence |
| Checkpoints | `openai/whisper-*` | CTranslate2 conversions, e.g. `Systran/faster-whisper-*` |

faster-whisper is an optional extra. Its models are listed only when it is installed.

**Long-form transcription (transformers)**: audio is decoded in sequential 30 second windows with timestamps enabled. Unless a window is the last one, its final segment is assumed to be cut by the window boundary: it is discarded and the next window starts where that segment began. This avoids both truncated sentences and duplicated text at window boundaries, and yields globally consistent timestamps.

**Model management**: checkpoints are downloaded from the HuggingFace Hub into `huggingface.local_dir/<repo_id>` on first use and loaded by the model's backend. A single model is kept in memory; switching model releases the previous one.

**Jobs**: transcriptions run on a single background worker since they share one accelerator. Progress is streamed to clients through Server-Sent Events.

**Hardware acceleration**: available devices are detected automatically; the sidebar shows the device and precision of the selected model.

## Installation

Requires Python 3.11+, [uv](https://github.com/astral-sh/uv), and Node.js 20+ to build the web UI.

```bash
git clone <repo-url>
cd whisper-transcript

# Python backend
uv sync
# ...or, to also enable faster-whisper models
uv sync --extra faster

# web UI (outputs into src/whisper_transcript/static)
cd frontend
npm install
npm run build
```

## Usage

```bash
uv run whisper_transcript                 # http://127.0.0.1:8000
uv run whisper_transcript --host 0.0.0.0 --port 9000
```

| URL | Description |
|---|---|
| `/` | Web UI |
| `/api/docs` | Swagger UI |
| `/api/redoc` | ReDoc API reference |
| `/api/openapi.json` | OpenAPI schema |

If the web UI has not been built, the server starts in API-only mode.

### Web interface

1. **Pick a model** in the sidebar, grouped by backend. It is downloaded on first use; use *Preload model* to fetch and load it ahead of time.
2. **Drop a file** (mp3, wav, mp4 by default) on the upload area.
3. **Review the file**: properties, a preview of the exact signal fed to the model, and in *Clip analysis* the waveform, power spectrogram and mel spectrogram.
4. **Choose the parameters**: a source language (or *Auto* to let Whisper detect it), *Transcribe* or *Translate to English*, the beam size, and for faster-whisper models *Skip silence (VAD)*.
5. **Run it** and follow progress. In the result, the *Timeline* tab highlights the segment being played; click a segment (or the waveform) to jump there.
6. **Download** as plain text, timestamped Markdown, SRT, WebVTT or JSON.

**Low VRAM mode** loads transformers weights with `low_cpu_mem_usage` to reduce peak memory, and makes faster-whisper use `int8_float16` instead of `float16` on CUDA. Enable it if you run into out-of-memory errors.

## API

Typical flow:

```bash
# 1. upload
curl -F file=@talk.mp3 http://127.0.0.1:8000/api/media
# -> {"id": "<media_id>", "duration": 312.4, ...}

# 2. queue a transcription
curl -H 'Content-Type: application/json' \
     -d '{"media_id": "<media_id>", "model": "faster-whisper-small", "language": "en", "beam_size": 5, "vad_filter": true}' \
     http://127.0.0.1:8000/api/transcriptions
# -> {"id": "<job_id>", "status": "queued", ...}

# 3. follow progress (SSE) or poll
curl -N http://127.0.0.1:8000/api/transcriptions/<job_id>/events
curl http://127.0.0.1:8000/api/transcriptions/<job_id>

# 4. export
curl -OJ 'http://127.0.0.1:8000/api/transcriptions/<job_id>/export?format=srt'
```

Or in one blocking request:

```bash
curl -F file=@talk.mp3 -F format=txt -F language=English http://127.0.0.1:8000/api/transcribe
```

| Method | Path | Description |
|---|---|---|
| GET | `/api/health` | Liveness check |
| GET | `/api/info` | Installed backends, models, languages, accepted formats, limits |
| GET | `/api/models` | Models with backend, device, precision, capabilities and status (`available`, `downloading`, `downloaded`, `loading`, `loaded`, `error`) |
| POST | `/api/models/{id}/load` | Download and load a model in the background |
| POST | `/api/media` | Upload a file, returns its metadata |
| GET / DELETE | `/api/media/{id}` | Media metadata / delete |
| GET | `/api/media/{id}/audio` | 16 kHz mono WAV used for inference |
| GET | `/api/media/{id}/waveform` | Min/max peaks for drawing |
| GET | `/api/media/{id}/spectrogram?kind=power\|mel` | Spectrogram PNG |
| POST | `/api/transcriptions` | Queue a transcription |
| GET | `/api/transcriptions` | List recent transcriptions |
| GET / DELETE | `/api/transcriptions/{id}` | Status and result / cancel |
| GET | `/api/transcriptions/{id}/events` | Server-Sent Events progress stream |
| GET | `/api/transcriptions/{id}/export?format=txt\|md\|srt\|vtt\|json` | Download |
| POST | `/api/transcribe` | Upload and transcribe in one call |

`language` accepts names or codes (`"Italian"`, `"it"`); omit it to auto-detect, and the result reports `detected_language` (and `language_probability` on faster-whisper). `vad_filter` is only accepted by models with the `vad` capability.

Uploaded media and its renditions are kept in a temporary directory and removed after `server.media_ttl_minutes`.

## Configuration

Settings are read from `src/whisper_transcript/parameters.yaml`. To use a different file, set `CONFIG_FILE`.

| Field | Description | Default |
|---|---|---|
| `whisper.model` | Default model (a key of `supported_models`) | `"Whisper Tiny"` |
| `whisper.supported_models` | Display name -> HuggingFace repo id, or a mapping (see below) | 4 transformers + 6 faster-whisper models |
| `whisper.revision` | Model branch/revision | `"main"` |
| `faster_whisper.cpu_threads` | CTranslate2 CPU threads (0 = library default) | `0` |
| `faster_whisper.num_workers` | Parallel CTranslate2 workers per model | `1` |
| `huggingface.apitoken` | HuggingFace token (prefer `HF_TOKEN`) | empty |
| `huggingface.local_dir` | Where checkpoints are stored | `/tmp/cache/huggingface/local_repo` |
| `huggingface.cache_dir` | HuggingFace cache directory | `/tmp/cache/huggingface` |
| `features.supported_audio_formats` | Accepted audio extensions | `["mp3", "wav"]` |
| `features.supported_video_formats` | Accepted video extensions | `["mp4"]` |
| `features.languages` | Source languages offered in the UI | 5 languages |
| `server.host` / `server.port` | Bind address | `127.0.0.1:8000` |
| `server.max_upload_mb` | Upload size limit | `500` |
| `server.media_ttl_minutes` | Lifetime of uploaded media | `120` |
| `server.upload_dir` | Media storage directory | a new temp directory |
| `server.cors_origins` | Origins allowed to call the API cross-site | `[]` |

Models are declared either as a plain repo id (transformers) or as a mapping:

```yaml
whisper:
  supported_models:
    "Whisper Small": "openai/whisper-small"
    "Faster Whisper Small":
      repo: "Systran/faster-whisper-small"
      backend: "faster-whisper"       # transformers | faster-whisper
      compute_type: "int8_float16"    # optional, faster-whisper only
```

If the default `whisper.model` uses a backend that is not installed, the first available model becomes the default.

### Environment variables

Read from the environment or from a `.env` file in the working directory (see `src/whisper_transcript/env.template`):

| Variable | Description |
|---|---|
| `CONFIG_FILE` | Path to an alternative YAML configuration |
| `HF_TOKEN` | HuggingFace token, overrides `huggingface.apitoken` |

## Development

```bash
# backend with auto-reload
uv run whisper_transcript --reload

# frontend dev server with hot reload (proxies /api to 127.0.0.1:8000)
cd frontend && npm run dev

# regenerate the typed API client after changing the API (backend must be running)
cd frontend && npm run gen:api

# tests (models are stubbed; no download, faster-whisper not required)
uv run pytest
```

The frontend talks to the backend through a client generated from the OpenAPI schema (`openapi-typescript` + `openapi-fetch`), so request and response types stay in sync with the Python models. Set `API_URL` to point the dev server proxy at another backend.

## Troubleshooting (known issues)

### macOS: `torchcodec` import errors / missing ffmpeg libraries

On macOS (notably macOS 26+), importing `torchcodec` can fail if dynamic libraries for ffmpeg are not visible.

Workaround (Homebrew + temporary `DYLD_LIBRARY_PATH`):

```bash
brew install ffmpeg@7
DYLD_LIBRARY_PATH="/opt/homebrew/opt/ffmpeg@7/lib:$DYLD_LIBRARY_PATH" uv run whisper_transcript
```

### faster-whisper on GPU

CTranslate2 4.x requires CUDA 12 and cuDNN 9 on the host. Without a usable CUDA device, faster-whisper models run on the CPU.

### Keeping the faster extra installed

`uv sync` without `--extra faster` removes faster-whisper from the environment. Use `uv sync --extra faster` (or `uv run --extra faster ...`) consistently.
