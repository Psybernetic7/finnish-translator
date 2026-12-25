"""
Tests for the /ws endpoint: send audio as the phone does, check what comes back.

Voice detection is real. Transcription and translation are stand-ins, so no GPU
or model download is needed. The speech sample is the public JFK clip from the
faster-whisper test data.
"""

import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi import WebSocketDisconnect
from fastapi.testclient import TestClient

import server

SAMPLE_RATE = 16000
CHUNK = 1600  # 100 ms, as the browser sends it

with wave.open(str(Path(__file__).parent / "data" / "jfk.wav")) as wav:
    SPEECH = np.frombuffer(wav.readframes(wav.getnframes()), np.int16).astype(np.float32) / 32768
RESULT = {"finnish": "hei", "english": "hello"}


@pytest.fixture
def heard():
    """Every piece of audio the transcription stand-in was given."""
    return []


@pytest.fixture
def client(monkeypatch, heard):
    monkeypatch.delenv("APP_TOKEN", raising=False)

    def transcribe(audio):
        heard.append(audio.copy())
        return "hei"

    monkeypatch.setattr(server, "load_models", lambda: (transcribe, lambda text: "hello"))
    with TestClient(server.app) as test_client:
        yield test_client


def silence(seconds):
    return np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)


def send_audio(ws, audio):
    for start in range(0, len(audio), CHUNK):
        ws.send_bytes(audio[start:start + CHUNK].tobytes())


def test_speech_followed_by_a_pause_returns_text(client):
    with client.websocket_connect("/ws") as ws:
        send_audio(ws, np.concatenate([SPEECH[:2 * SAMPLE_RATE], silence(1.5)]))

        assert ws.receive_json() == RESULT


def test_silence_and_noise_return_no_text(client, heard):
    noise = np.random.default_rng(0).normal(0, 0.05, 3 * SAMPLE_RATE).astype(np.float32)
    with client.websocket_connect("/ws") as ws:
        send_audio(ws, np.concatenate([silence(3), noise]))  # Stopped mid-noise
        ws.send_text("flush")

        assert ws.receive_json() == {"done": True}
    assert heard == []


def test_flush_returns_the_remaining_speech_then_done(client, heard):
    speech = SPEECH[:2 * SAMPLE_RATE]  # No pause: nothing is final yet
    with client.websocket_connect("/ws") as ws:
        send_audio(ws, speech)
        ws.send_text("flush")

        assert ws.receive_json() == RESULT
        assert ws.receive_json() == {"done": True}
    np.testing.assert_array_equal(np.concatenate(heard), speech)


@pytest.mark.parametrize("query", ["", "?token=wrong"])
def test_wrong_or_missing_token_is_rejected(client, monkeypatch, query):
    monkeypatch.setenv("APP_TOKEN", "secret")

    with pytest.raises(WebSocketDisconnect) as rejected:
        with client.websocket_connect("/ws" + query):
            pass

    assert rejected.value.code == 1008


def test_right_token_is_accepted(client, monkeypatch):
    monkeypatch.setenv("APP_TOKEN", "secret")

    with client.websocket_connect("/ws?token=secret") as ws:
        ws.send_text("flush")

        assert ws.receive_json() == {"done": True}
