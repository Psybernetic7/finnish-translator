"""
Modal GPU deployment for the Finnish-to-English live translator.

    modal deploy backend/modal_app.py

Requires a Modal secret named "translator-token" containing APP_TOKEN.
"""

import os
import sys
from pathlib import Path

import modal

BACKEND = Path(__file__).resolve().parent
FRONTEND = BACKEND.parent / "frontend"
SITE = "/usr/local/lib/python3.12/site-packages/nvidia"


def download_models():
    """Bake the models into the image so a cold start doesn't download them."""
    from faster_whisper import download_model
    from transformers import MarianMTModel, MarianTokenizer

    download_model("large-v3-turbo")
    name = "Helsinki-NLP/opus-mt-fi-en"
    MarianTokenizer.from_pretrained(name)
    MarianMTModel.from_pretrained(name, use_safetensors=True)


image = (
    modal.Image.debian_slim(python_version="3.12")
    # CUDA 12 build: faster-whisper needs CUDA 12 cuBLAS and cuDNN, which it brings along.
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cu126")
    .pip_install_from_requirements(str(BACKEND / "requirements.txt"))
    .env({"LD_LIBRARY_PATH": f"{SITE}/cublas/lib:{SITE}/cudnn/lib"})
    .run_function(download_models)
    .add_local_file(str(BACKEND / "server.py"), "/root/app/backend/server.py")
    .add_local_dir(str(FRONTEND), "/root/app/frontend")
)

app = modal.App("finnish-translator", image=image)


@app.function(
    gpu="T4",
    secrets=[modal.Secret.from_name("translator-token", required_keys=["APP_TOKEN"])],
    max_containers=1,       # cost cap: never more than one GPU
    scaledown_window=300,   # stay warm for 5 minutes after the last use
    timeout=3600,           # longest single listening session
)
@modal.concurrent(max_inputs=10)
@modal.asgi_app()
def web():
    if not os.environ.get("APP_TOKEN"):
        raise RuntimeError("APP_TOKEN is empty; refusing to serve without a token.")
    sys.path.insert(0, "/root/app/backend")
    from server import app as fastapi_app

    return fastapi_app
