# Finnish &rarr; English Live Translator

Real-time speech translation that captures Finnish audio from your microphone, transcribes it, and translates it to English — all streamed over a WebSocket.

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-blue)

![Screenshot](sample.jpeg)

## How It Works

```
Microphone (16 kHz PCM) ──WebSocket──> FastAPI Server
                                         ├─ faster-whisper (Finnish ASR)
                                         └─ MarianMT (fi → en translation)
                                              │
Browser UI <──────────JSON──────────────────────┘
  ├─ Finnish transcript
  └─ English translation
```

1. The browser captures microphone audio at 16 kHz via the Web Audio API (AudioWorklet).
2. Raw PCM float32 chunks are streamed to the backend over a WebSocket every 100 ms.
3. The server buffers audio and processes it when it detects a pause after speech (Silero voice detection) or the buffer reaches 15 seconds.
4. Speech recognition (faster-whisper) transcribes the Finnish audio to text.
5. Machine translation (MarianMT) converts the Finnish text to English.
6. Results are pushed back as JSON: `{"finnish": "...", "english": "..."}`.

## Models

| Task | Model | Source |
|------|-------|--------|
| Speech Recognition | faster-whisper `large-v3-turbo` | [OpenAI Whisper](https://github.com/openai/whisper) |
| Translation | MarianMT `opus-mt-fi-en` | [Helsinki-NLP](https://huggingface.co/Helsinki-NLP/opus-mt-fi-en) |

## Project Structure

```
finnish-translator/
├── backend/
│   ├── server.py            # FastAPI WebSocket server with ASR + translation
│   ├── modal_app.py         # Modal GPU deployment
│   ├── requirements.txt     # Python dependencies
│   ├── requirements-dev.txt # Extra dependencies for tests
│   └── tests/               # WebSocket tests
├── frontend/
│   ├── index.html           # Main UI
│   ├── app.js               # Audio capture, WebSocket client, UI logic
│   └── style.css            # Dark theme styling
├── pytest.ini               # Test settings
└── README.MD
```

## Prerequisites

- **Python 3.11+**
- **~2 GB disk space** for model downloads (Whisper ~1.6 GB, MarianMT ~300 MB)
- A modern browser with microphone access (Chrome, Firefox, Edge)
- Optional: NVIDIA GPU with CUDA for faster inference

## Setup

Run these from the project root. A virtual environment is required on Arch-based systems, and [uv](https://docs.astral.sh/uv/) handles both it and Python 3.12.

### 1. Install dependencies (first time only)

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate

# No NVIDIA GPU? Install CPU-only PyTorch first to skip the large CUDA download.
# Skip this line if you have an NVIDIA GPU.
uv pip install torch --index-url https://download.pytorch.org/whl/cpu

uv pip install -r backend/requirements.txt
```

### 2. Start the server (every time)

```bash
source .venv/bin/activate
cd backend
uvicorn server:app
```

The first launch downloads the models. Wait for this log message:

```
All models ready (device=cpu).
```

With an NVIDIA GPU it says `device=cuda`. The `HF_TOKEN` warning is harmless.

### 3. Use it

Open **http://localhost:8000/static/index.html**, click the microphone button and speak Finnish. The backend serves the frontend, so no second server is needed. Press `Ctrl+C` in the terminal to stop.

## Tests

The tests send audio over the WebSocket and check the messages that come back. Voice detection is real; transcription and translation are stand-ins, so no GPU or model download is needed. From the project root:

```bash
source .venv/bin/activate
uv pip install -r backend/requirements-dev.txt   # first time only
pytest
```

## Deploy to Modal (GPU, use from your phone)

Modal requires a payment method for GPU use. Set a spend limit at https://modal.com/settings/usage.

First time, from the project root:

```bash
source .venv/bin/activate
uv pip install modal
modal setup                      # log in through the browser
python -c "import secrets; print(secrets.token_urlsafe(24))"   # your token, save it
modal secret create translator-token APP_TOKEN=<your-token>
modal deploy backend/modal_app.py
```

Open `https://<url-printed-by-deploy>/static/index.html#token=<your-token>`. Keep that link private.

After changing the code, run `modal deploy backend/modal_app.py` again. To take it offline: `modal app stop finnish-translator`.

## Configuration

Audio processing parameters can be adjusted in `backend/server.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `SAMPLE_RATE` | 16000 | Expected audio sample rate (Hz) |
| `PAUSE_MS` | 600 | Silence after speech that ends an utterance (ms) |
| `MAX_BUFFER_SECONDS` | 15 | Force processing if the speaker never pauses |
| `IDLE_KEEP_SECONDS` | 0.5 | Audio kept while nobody speaks |
| `VAD_INTERVAL_SECONDS` | 0.3 | How often to check for speech |

## API

### `GET /health`

Health check endpoint. Returns `{"status": "ok"}` when the server and models are loaded.

### `WebSocket /ws`

Streaming speech translation endpoint.

- **Client sends:** Raw PCM float32 binary frames (16 kHz, mono)
- **Client sends:** `"flush"` text message to process remaining audio on stop
- **Server sends:** `{"finnish": "...", "english": "..."}` JSON messages
- **Server sends:** `{"done": true}` after flush completes

## License

MIT
