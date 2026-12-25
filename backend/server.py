"""
Finnish-to-English real-time speech translator — backend server.

Accepts streaming audio over a WebSocket, performs Finnish speech recognition
using faster-whisper, then translates the recognized text to English with
Gemma 4 E4B running on llama.cpp. Results are pushed back over the same WebSocket.

Architecture:
    Browser (PCM float32 @ 16 kHz)  --WebSocket-->  server
    server: accumulate audio buffer
            -> on a speech pause or max duration (cut at a short pause), run ASR + translation in thread pool
            -> send {finnish, english, final} JSON back to client
            -> meanwhile, while someone speaks, send provisional text for the utterance so far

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
MAX_BUFFER_SECONDS = 15         # Longest utterance; longer speech is cut
SHORT_PAUSE_MS = 200            # Shortest silence that long speech may be cut in
IDLE_KEEP_SECONDS = 0.5         # Audio kept while nobody speaks, so word onsets survive
VAD_INTERVAL_SECONDS = 0.3      # How often to look for speech in the buffer
PROVISIONAL_INTERVAL_SECONDS = 1.0  # New audio needed before the next provisional text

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

running_jobs = 0    # Inference jobs of all connections; provisional work waits for zero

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
        "detects a speech pause or the buffer reaches 15 seconds (long speech is "
        "cut at a short pause).\n"
        "4. Results are pushed back as JSON: "
        "`{\"finnish\": \"...\", \"english\": \"...\", \"final\": true}`. While someone "
        "is still speaking, messages with `\"final\": false` carry provisional text.\n\n"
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


def _find_cut(audio: np.ndarray) -> int:
    """Return the middle of the latest short pause in the audio, or its length if there is none."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    spans = get_speech_timestamps(
        audio, VadOptions(min_silence_duration_ms=SHORT_PAUSE_MS, speech_pad_ms=0)
    )
    next_starts = [span["start"] for span in spans[1:]] + [len(audio)]
    for span, next_start in reversed(list(zip(spans, next_starts))):
        if next_start > span["end"]:
            return (span["end"] + next_start) // 2
    return len(audio)


def _still_talking(audio: np.ndarray) -> bool:
    """Whether the audio ends in speech, not in the start of a pause."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    spans = get_speech_timestamps(
        audio, VadOptions(min_silence_duration_ms=SHORT_PAUSE_MS, speech_pad_ms=0)
    )
    return bool(spans) and spans[-1]["end"] == len(audio)


def _sync_process(
    audio: np.ndarray, stale: threading.Event | None = None
) -> tuple[str | None, str | None]:
    """
    Run the full ASR + translation pipeline synchronously.

    Called inside the thread pool executor so it doesn't block the async loop.

    Args:
        audio: NumPy float32 array of raw PCM samples at 16 kHz.
        stale: set when the result is no longer wanted; translation is then skipped.

    Returns:
        (finnish_text, english_translation), or (None, None) if no speech was
        found or the result went stale.
    """
    if not _find_speech(audio):  # Silence and noise never reach the transcription model
        return None, None
    text = transcribe(audio)
    if not text or (stale and stale.is_set()):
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
        Server sends: JSON messages {"finnish": "...", "english": "...", "final": bool}.

    Audio is buffered and processed when either:
        - The voice detector hears a pause after speech, or
        - The buffer reaches MAX_BUFFER_SECONDS. It is then cut in the latest
          short pause, and the rest starts the next utterance.
    Processing is offloaded to a thread pool so the WebSocket can keep
    receiving audio during inference.

    While an utterance is open, the audio so far is also processed now and then
    and sent with "final": false. Each such message supersedes the previous one,
    and the utterance's final message replaces it (with empty text if the
    utterance turned out to hold nothing). A connection runs one job at a time.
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
    provisional_interval = int(PROVISIONAL_INTERVAL_SECONDS * SAMPLE_RATE)
    since_job = 0  # Samples received since the last inference job started
    provisional_shown = False  # The client holds provisional text not yet replaced
    final_task: asyncio.Task | None = None
    abandon_provisional = threading.Event()  # Belongs to the latest provisional job

    async def run_job(audio: np.ndarray, stale: threading.Event | None = None):
        """Run ASR + translation in a background thread."""
        global running_jobs
        running_jobs += 1
        try:
            return await loop.run_in_executor(executor, _sync_process, audio, stale)
        finally:
            running_jobs -= 1

    async def send_text(finnish: str, english: str, final: bool):
        nonlocal provisional_shown
        if ws_open:
            provisional_shown = not final
            await ws.send_json({"finnish": finnish, "english": english, "final": final})
        else:
            print("WebSocket already closed — result dropped")

    async def clear_provisional():
        """The utterance ended without text: take its provisional text off the screen."""
        if provisional_shown:
            await send_text("", "", final=True)

    async def send_provisional(audio: np.ndarray, stale: threading.Event):
        """Send text for an utterance that is still open, unless it ends meanwhile."""
        try:
            finnish, english = await run_job(audio, stale)
            if finnish and english and not stale.is_set():
                await send_text(finnish, english, final=False)
        except Exception as e:
            print(f"Provisional processing error: {e}")

    async def send_result(audio: np.ndarray):
        """Run ASR + translation in a background thread, then send the result."""
        print(f"Processing {len(audio)/SAMPLE_RATE:.1f}s of audio...")
        finnish, english = await run_job(audio)
        if finnish and english:
            print(f"Result: {finnish!r} -> {english!r}")
            await send_text(finnish, english, final=True)
        else:
            print("No speech detected in segment")
            await clear_provisional()

    async def process_and_send(audio: np.ndarray, earlier: list[asyncio.Task]):
        """send_result for a background task: log an error and keep listening."""
        if earlier:  # A provisional job still running: one job at a time
            await asyncio.wait(earlier)
        try:
            await send_result(audio)
        except Exception as e:
            print(f"Processing error: {e}")
            await clear_provisional()

    async def wait_for_tasks():
        """Wait for all in-flight processing tasks to complete."""
        if active_tasks:
            print(f"Waiting for {len(active_tasks)} in-flight task(s)...")
            await asyncio.gather(*active_tasks, return_exceptions=True)

    async def flush_remaining():
        """Wait for in-flight tasks, then process whatever audio is left in the buffer."""
        abandon_provisional.set()
        await wait_for_tasks()
        pending = audio_buffer
        while len(pending) > max_samples:  # Speech that piled up while the models were busy
            cut = _find_cut(pending[:max_samples])
            await send_result(pending[:cut])  # An error here must not be followed by "done"
            pending = pending[cut:]
        if len(pending):
            await send_result(pending)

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
                since_job += len(chunk)
                if unchecked < vad_interval:
                    continue
                unchecked = 0

                speech = _find_speech(audio_buffer)
                if not speech:
                    # Silence or noise: never send it to Whisper
                    audio_buffer = audio_buffer[-idle_samples:]
                    abandon_provisional.set()
                    if not active_tasks:
                        await clear_provisional()
                    continue

                # The detector ends a span early only after a real pause
                paused = speech[-1]["end"] < len(audio_buffer)
                due = paused or len(audio_buffer) >= max_samples
                if due:
                    abandon_provisional.set()  # Final text comes next: don't translate
                    if final_task and not final_task.done():
                        continue
                    # Cut now even if a provisional job is running, or the pause may be lost
                    if paused and len(audio_buffer) <= max_samples:
                        cut = len(audio_buffer)
                    else:
                        cut = _find_cut(audio_buffer[:max_samples])
                    final_task = asyncio.create_task(
                        process_and_send(audio_buffer[:cut], list(active_tasks))
                    )
                    active_tasks.add(final_task)
                    audio_buffer = audio_buffer[cut:]  # Starts the next utterance
                    since_job = 0
                elif (
                    not active_tasks
                    and not running_jobs
                    and since_job >= provisional_interval
                    and _still_talking(audio_buffer)
                ):
                    abandon_provisional = threading.Event()
                    active_tasks.add(
                        asyncio.create_task(send_provisional(audio_buffer, abandon_provisional))
                    )
                    since_job = 0

    except WebSocketDisconnect:
        print("WebSocket disconnected by client")
    except Exception as e:
        print(f"WebSocket error: {type(e).__name__}: {e}")
    finally:
        ws_open = False
        abandon_provisional.set()
        # Ensure any in-flight tasks finish (results won't be sent but won't crash)
        await wait_for_tasks()
