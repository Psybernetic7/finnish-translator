"""
Tests for the /ws endpoint: send audio as the phone does, check what comes back.

Voice detection is real. Transcription and translation are stand-ins, so no GPU
or model download is needed. The speech sample is the public JFK clip from the
faster-whisper test data.
"""

import time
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


def test_long_speech_is_cut_at_the_latest_short_pause(client, heard, monkeypatch):
    monkeypatch.setattr(server, "PAUSE_MS", 2000)  # No pause in the clip ends an utterance
    monkeypatch.setattr(server, "MAX_BUFFER_SECONDS", 9)  # Short pauses at 2.8, 4.9 and 7.9 s
    with client.websocket_connect("/ws") as ws:
        send_audio(ws, SPEECH)
        ws.send_text("flush")

        assert ws.receive_json() == RESULT
        assert ws.receive_json() == RESULT
        assert ws.receive_json() == {"done": True}
    assert 7.62 < len(heard[0]) / SAMPLE_RATE < 8.22
    np.testing.assert_array_equal(np.concatenate(heard), SPEECH)


def test_long_speech_without_a_pause_is_cut_at_the_limit(client, heard, monkeypatch):
    monkeypatch.setattr(server, "MAX_BUFFER_SECONDS", 1.5)
    speech = SPEECH[int(5.5 * SAMPLE_RATE):int(7.1 * SAMPLE_RATE)]  # One unbroken phrase, 0.1 s over
    with client.websocket_connect("/ws") as ws:
        send_audio(ws, speech)
        ws.send_text("flush")

        assert ws.receive_json() == RESULT
        assert ws.receive_json() == RESULT
        assert ws.receive_json() == {"done": True}
    assert len(heard[0]) == 1.5 * SAMPLE_RATE
    np.testing.assert_array_equal(np.concatenate(heard), speech)


def test_speech_that_piles_up_while_busy_is_still_cut(client, heard, monkeypatch):
    monkeypatch.setattr(server, "MAX_BUFFER_SECONDS", 4)

    def slow_transcribe(audio):
        heard.append(audio.copy())
        time.sleep(0.5)  # The rest of the clip arrives meanwhile
        return "hei"

    monkeypatch.setattr(server, "transcribe", slow_transcribe)
    with client.websocket_connect("/ws") as ws:
        send_audio(ws, SPEECH)
        ws.send_text("flush")
        while ws.receive_json() != {"done": True}:
            pass

    assert max(map(len, heard)) <= 4 * SAMPLE_RATE
    np.testing.assert_array_equal(np.concatenate(heard), SPEECH)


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
