"""
Finnish-to-English real-time speech translator — backend server.

Accepts streaming audio over a WebSocket, performs Finnish speech recognition
using faster-whisper, then translates the recognized text to English with
Gemma 4 E4B running on llama.cpp. Results are pushed back over the same WebSocket.

Architecture:
    Browser (PCM float32 @ 16 kHz)  --WebSocket-->  server
    server: accumulate audio buffer
            -> on a speech pause or max duration, run ASR + translation in thread pool
            -> send {finnish, english} JSON back to client

Usage:
    Local:  uvicorn server:app
    Modal:  modal deploy modal_app.py
"""

import asyncio
import os
import secrets
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

# ---------------------------------------------------------------------------
# Audio processing configuration
# ---------------------------------------------------------------------------
SAMPLE_RATE = 16000             # Expected sample rate from the client (Hz)
PAUSE_MS = 600                  # Silence after speech that ends an utterance
MAX_BUFFER_SECONDS = 15         # Force processing if the speaker never pauses
IDLE_KEEP_SECONDS = 0.5         # Audio kept while nobody speaks, so word onsets survive
VAD_INTERVAL_SECONDS = 0.3      # How often to look for speech in the buffer

# ---------------------------------------------------------------------------
# Translation model (modal_app.py downloads the same file into its image)
# ---------------------------------------------------------------------------
MT_REPO = "unsloth/gemma-4-E4B-it-GGUF"
MT_FILE = "gemma-4-E4B-it-Q4_K_M.gguf"
MT_PROMPT = (
    "Translate the user's Finnish into English. It is a speech transcript and may be colloquial. "
    "Reply with the translation only."
)

# ---------------------------------------------------------------------------
# Models (loaded during startup via lifespan)
# ---------------------------------------------------------------------------
transcribe = None   # Finnish audio -> Finnish text ("" when nothing was said)
translate = None    # Finnish text -> English text

# Thread pool for running synchronous model inference without blocking the event loop
executor = ThreadPoolExecutor(max_workers=2)


def load_models():
    """
    Load the real models, auto-detecting GPU if available.

    Returns:
        (transcribe, translate) functions. Tests replace this function to
        start the server with stand-ins instead.
    """
    import ctranslate2
    import llama_cpp
    from faster_whisper import WhisperModel
    from huggingface_hub import hf_hub_download

    # Auto-detect device: use GPU if available, otherwise CPU
    use_cuda = ctranslate2.get_cuda_device_count() > 0
    device = "cuda" if use_cuda else "cpu"

    # Try compute types in order of preference; some older GPUs don't support float16
    compute_types = ["float16", "int8_float16", "int8"] if use_cuda else ["int8"]
    whisper_model = None
    for compute_type in compute_types:
        try:
            print(f"Loading Whisper model (large-v3-turbo) on {device} ({compute_type})...")
            whisper_model = WhisperModel("large-v3-turbo", device=device, compute_type=compute_type)
            break
        except ValueError as e:
            print(f"  {compute_type} not supported: {e}, trying next...")
    if whisper_model is None:
        raise RuntimeError("No supported compute type found for Whisper on this device.")

    print(f"Loading translation model ({MT_FILE})...")
    if use_cuda and not llama_cpp.llama_supports_gpu_offload():
        print("  llama-cpp-python was built without CUDA: translating on the CPU.")
    llm = llama_cpp.Llama(
        hf_hub_download(MT_REPO, MT_FILE),
        n_gpu_layers=-1 if use_cuda else 0,
        n_ctx=4096,
        verbose=False,
    )
    llm_lock = threading.Lock()  # A llama.cpp context serves one call at a time

    def transcribe(audio: np.ndarray) -> str:
        segments, _ = whisper_model.transcribe(
            audio,
            language="fi",
            beam_size=5 if use_cuda else 1,     # Greedy on CPU for speed
            vad_filter=True,                    # Filter out non-speech segments
            condition_on_previous_text=False,   # Stops repetition loops
        )
        # Drop a segment only when it looks like both non-speech and a poor guess
        return " ".join(
            seg.text.strip() for seg in segments
            if not (seg.no_speech_prob > 0.6 and seg.avg_logprob < -1.0)
        ).strip()

    def translate(text: str) -> str:
        with llm_lock:
            llm.reset()
            reply = llm.create_chat_completion(
                [{"role": "system", "content": MT_PROMPT}, {"role": "user", "content": text}],
                max_tokens=512,
                temperature=0,
            )
        return reply["choices"][0]["message"]["content"].strip()

    print(f"All models ready (device={device}).")
    return transcribe, translate


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load ML models on startup."""
    global transcribe, translate

    transcribe, translate = load_models()
    yield
    print("Shutting down.")


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Finnish-to-English Live Translator API",
    description=(
        "Real-time Finnish speech recognition and translation service.\n\n"
        "## How it works\n\n"
        "1. Connect to the `/ws` WebSocket endpoint.\n"
        "2. Stream raw **PCM float32** audio frames (16 kHz, mono) as binary messages.\n"
        "3. The server buffers audio and automatically triggers processing when it "
        "detects a speech pause or the buffer reaches 15 seconds.\n"
        "4. Results are pushed back as JSON: `{\"finnish\": \"...\", \"english\": \"...\"}`.\n\n"
        "## Models\n\n"
        "| Task | Model | Source |\n"
        "|------|-------|--------|\n"
        "| Speech recognition | faster-whisper `large-v3-turbo` | [OpenAI Whisper](https://github.com/openai/whisper) |\n"
        "| Translation | Gemma 4 E4B (4-bit GGUF) | [Google](https://huggingface.co/google/gemma-4-E4B-it) |\n"
    ),
    version="0.1.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")
app.mount("/static", StaticFiles(directory=_FRONTEND_DIR), name="static")


@app.get("/")
async def index():
    return FileResponse(os.path.join(_FRONTEND_DIR, "index.html"))


def _sync_process(audio: np.ndarray) -> tuple[str | None, str | None]:
    """
    Run the full ASR + translation pipeline synchronously.

    Called inside the thread pool executor so it doesn't block the async loop.

    Args:
        audio: NumPy float32 array of raw PCM samples at 16 kHz.

    Returns:
        (finnish_text, english_translation) or (None, None) if no speech found.
    """
    text = transcribe(audio)
    if not text:
        return None, None
    return text, translate(text)


def _find_speech(audio: np.ndarray) -> list[dict]:
    """Return speech spans (sample offsets) found by the Silero voice detector."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    return get_speech_timestamps(
        audio, VadOptions(min_silence_duration_ms=PAUSE_MS, speech_pad_ms=200)
    )


@app.get(
    "/health",
    tags=["System"],
    summary="Health check",
    response_description="Returns ok when the server and all models are loaded.",
)
async def health():
    """Simple health-check endpoint to verify the server is running and models are loaded."""
    return {"status": "ok"}


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):  # noqa: D401
    """
    Streaming speech-translation WebSocket endpoint.

    Protocol:
        Client sends: raw PCM float32 binary frames (16 kHz, mono).
        Server sends: JSON messages {"finnish": "...", "english": "..."}.

    Audio is buffered and processed when either:
        - The voice detector hears a pause after speech, or
        - The buffer exceeds MAX_BUFFER_SECONDS.
    Processing is offloaded to a thread pool so the WebSocket can keep
    receiving audio during inference.
    """
    # When APP_TOKEN is set (hosted deployments), require it as ?token=...
    expected = os.environ.get("APP_TOKEN")
    if expected and not secrets.compare_digest(
        ws.query_params.get("token", "").encode(), expected.encode()
    ):
        await ws.close(code=1008)
        return
    await ws.accept()
    print("WebSocket connected")
    loop = asyncio.get_running_loop()

    audio_buffer = np.array([], dtype=np.float32)
    idle_samples = int(IDLE_KEEP_SECONDS * SAMPLE_RATE)
    vad_interval = int(VAD_INTERVAL_SECONDS * SAMPLE_RATE)
    unchecked = 0  # Samples received since the last voice check
    max_samples = int(MAX_BUFFER_SECONDS * SAMPLE_RATE)
    active_tasks: set[asyncio.Task] = set()
    ws_open = True

    async def process_and_send(audio: np.ndarray):
        """Run ASR + translation in a background thread, then send the result."""
        try:
            print(f"Processing {len(audio)/SAMPLE_RATE:.1f}s of audio...")
            finnish, english = await loop.run_in_executor(executor, _sync_process, audio)
            if finnish and english:
                print(f"Result: {finnish!r} -> {english!r}")
                if ws_open:
                    await ws.send_json({"finnish": finnish, "english": english})
                else:
                    print("WebSocket already closed — result dropped")
            else:
                print("No speech detected in segment")
        except Exception as e:
            print(f"Processing error: {e}")

    async def wait_for_tasks():
        """Wait for all in-flight processing tasks to complete."""
        if active_tasks:
            print(f"Waiting for {len(active_tasks)} in-flight task(s)...")
            await asyncio.gather(*active_tasks, return_exceptions=True)

    async def flush_remaining():
        """Wait for in-flight tasks, then process whatever audio is left in the buffer."""
        await wait_for_tasks()
        # At least 0.3s, and never silence or noise
        if len(audio_buffer) >= SAMPLE_RATE * 0.3 and _find_speech(audio_buffer):
            finnish, english = await loop.run_in_executor(
                executor, _sync_process, audio_buffer
            )
            if finnish and english:
                print(f"Final result: {finnish!r} -> {english!r}")
                if ws_open:
                    await ws.send_json({"finnish": finnish, "english": english})

    try:
        while True:
            message = await ws.receive()

            # Handle client disconnect (raw ASGI message before Starlette raises)
            if message.get("type") == "websocket.disconnect":
                print("Client disconnected")
                break

            # Handle "flush" command: finish everything, signal done, then exit
            if "text" in message and message["text"] == "flush":
                print("Flush requested — processing remaining audio...")
                await flush_remaining()
                if ws_open:
                    await ws.send_json({"done": True})
                break

            # Normal path: binary audio data
            if "bytes" in message:
                chunk = np.frombuffer(message["bytes"], dtype=np.float32)
                audio_buffer = np.concatenate([audio_buffer, chunk])

                # Clean up completed tasks
                active_tasks.difference_update({t for t in active_tasks if t.done()})

                unchecked += len(chunk)
                if unchecked < vad_interval:
                    continue
                unchecked = 0

                speech = _find_speech(audio_buffer)
                if not speech:
                    # Silence or noise: never send it to Whisper
                    audio_buffer = audio_buffer[-idle_samples:]
                    continue

                # The detector ends a span early only after a real pause
                paused = speech[-1]["end"] < len(audio_buffer)
                if not active_tasks and (paused or len(audio_buffer) >= max_samples):
                    task = asyncio.create_task(process_and_send(audio_buffer))
                    active_tasks.add(task)
                    audio_buffer = np.array([], dtype=np.float32)

    except WebSocketDisconnect:
        print("WebSocket disconnected by client")
    except Exception as e:
        print(f"WebSocket error: {type(e).__name__}: {e}")
    finally:
        ws_open = False
        # Ensure any in-flight tasks finish (results won't be sent but won't crash)
        await wait_for_tasks()
