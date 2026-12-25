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
RESULT = {"finnish": "hei", "english": "hello", "final": True}
PROVISIONAL = {**RESULT, "final": False}


@pytest.fixture
def heard():
    """Every piece of audio the transcription stand-in was given."""
    return []


@pytest.fixture
def client(monkeypatch, heard):
    monkeypatch.delenv("APP_TOKEN", raising=False)
    # Off unless a test asks for it: provisional work would add to `heard`
    monkeypatch.setattr(server, "PROVISIONAL_INTERVAL_SECONDS", 1000)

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


def test_provisional_text_arrives_during_speech_and_is_followed_by_final_text(client, monkeypatch):
    monkeypatch.setattr(server, "PROVISIONAL_INTERVAL_SECONDS", 1)
    with client.websocket_connect("/ws") as ws:
        send_audio(ws, SPEECH[:2 * SAMPLE_RATE])

        assert ws.receive_json() == PROVISIONAL  # Nobody has paused yet

        send_audio(ws, silence(1.5))
        while (message := ws.receive_json()) == PROVISIONAL:
            pass
        assert message == RESULT

        ws.send_text("flush")
        assert ws.receive_json() == {"done": True}  # Nothing after the final text


def test_newer_provisional_text_covers_more_of_the_utterance(client, heard, monkeypatch):
    monkeypatch.setattr(server, "PROVISIONAL_INTERVAL_SECONDS", 0.5)
    with client.websocket_connect("/ws") as ws:
        send_audio(ws, SPEECH[:SAMPLE_RATE])
        assert ws.receive_json() == PROVISIONAL
        send_audio(ws, SPEECH[SAMPLE_RATE:2 * SAMPLE_RATE])
        assert ws.receive_json() == PROVISIONAL

    assert len(heard[-1]) > len(heard[0])
    np.testing.assert_array_equal(heard[-1], SPEECH[:len(heard[-1])])


def test_flush_abandons_provisional_work_in_progress(client, monkeypatch):
    monkeypatch.setattr(server, "PROVISIONAL_INTERVAL_SECONDS", 1)
    running, most_at_once, translated = [], [], []

    def slow_transcribe(audio):
        running.append(audio)
        most_at_once.append(len(running))
        time.sleep(1)  # The rest of the audio and the flush arrive meanwhile
        running.pop()
        return "hei"

    monkeypatch.setattr(server, "transcribe", slow_transcribe)
    monkeypatch.setattr(server, "translate", lambda text: translated.append(text) or "hello")
    with client.websocket_connect("/ws") as ws:
        send_audio(ws, SPEECH[:int(2.5 * SAMPLE_RATE)])
        ws.send_text("flush")

        assert ws.receive_json() == RESULT
        assert ws.receive_json() == {"done": True}
    assert len(translated) == 1  # Only the final text was translated
    assert max(most_at_once) == 1


@pytest.mark.parametrize("ending", ["pause", "flush"])
def test_provisional_text_is_cleared_when_the_utterance_holds_nothing(client, monkeypatch, ending):
    monkeypatch.setattr(server, "PROVISIONAL_INTERVAL_SECONDS", 1)
    texts = iter(["hei"])
    monkeypatch.setattr(server, "transcribe", lambda audio: next(texts, ""))
    with client.websocket_connect("/ws") as ws:
        send_audio(ws, SPEECH[:int(1.5 * SAMPLE_RATE)])
        assert ws.receive_json() == PROVISIONAL

        if ending == "pause":
            send_audio(ws, silence(1.5))
        else:
            ws.send_text("flush")

        assert ws.receive_json() == {"finnish": "", "english": "", "final": True}


def test_no_provisional_work_once_the_speaker_pauses(client, heard, monkeypatch):
    monkeypatch.setattr(server, "PROVISIONAL_INTERVAL_SECONDS", 2.3)
    with client.websocket_connect("/ws") as ws:
        # 2 s of speech: the interval is reached in the silence before the pause is confirmed
        send_audio(ws, np.concatenate([SPEECH[:2 * SAMPLE_RATE], silence(1.5)]))

        assert ws.receive_json() == RESULT
    assert len(heard) == 1


def test_a_pause_during_provisional_work_still_ends_the_utterance(client, heard, monkeypatch):
    monkeypatch.setattr(server, "PROVISIONAL_INTERVAL_SECONDS", 1)

    def slow_transcribe(audio):
        heard.append(audio.copy())
        time.sleep(1)  # The pause and the next utterance arrive meanwhile
        return "hei"

    monkeypatch.setattr(server, "transcribe", slow_transcribe)
    first, second = SPEECH[:int(1.5 * SAMPLE_RATE)], SPEECH[:2 * SAMPLE_RATE]
    with client.websocket_connect("/ws") as ws:
        send_audio(ws, np.concatenate([first, silence(1.0), second]))
        ws.send_text("flush")

        assert ws.receive_json() == RESULT
        assert ws.receive_json() == RESULT
        assert ws.receive_json() == {"done": True}


def test_provisional_text_is_cleared_when_the_final_work_fails(client, monkeypatch):
    monkeypatch.setattr(server, "PROVISIONAL_INTERVAL_SECONDS", 1)
    texts = iter(["hei"])

    def failing_transcribe(audio):
        if text := next(texts, None):
            return text
        raise RuntimeError("model failed")

    monkeypatch.setattr(server, "transcribe", failing_transcribe)
    with client.websocket_connect("/ws") as ws:
        send_audio(ws, SPEECH[:int(1.5 * SAMPLE_RATE)])
        assert ws.receive_json() == PROVISIONAL
        send_audio(ws, silence(0.9))  # Ends the utterance, with no silence left over

        assert ws.receive_json() == {"finnish": "", "english": "", "final": True}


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
