import array
import asyncio
import json
import math

from freefall.audio import EnergyVAD, FakeSTT, VoicePipeline, read_wav, write_wav
from freefall.audio.sources import resample, wav_chunks
from freefall.cli import build_parser, main
from freefall.decide.fake import FakeDecider

RATE = 16000


def tone(seconds, amp=8000, freq=220):
    n = int(RATE * seconds)
    return array.array("h", (int(amp * math.sin(2 * math.pi * freq * i / RATE)) for i in range(n))).tobytes()


def silence(seconds):
    return b"\x00\x00" * int(RATE * seconds)


def test_vad_finds_one_utterance():
    vad = EnergyVAD(rate=RATE)
    pcm = silence(0.5) + tone(1.0) + silence(1.0)
    events = []
    step = RATE * 30 // 1000 * 2
    for i in range(0, len(pcm), step):
        events += vad.feed(pcm[i : i + step])
    kinds = [e.kind for e in events if e.kind != "speech"]
    assert kinds == ["start", "end"]
    end = [e for e in events if e.kind == "end"][0]
    assert 0.9 < len(end.pcm) / 2 / RATE < 2.0


def test_vad_wav_hangover_uses_actual_samples(tmp_path):
    rate = 22050
    chunk = rate * 30 // 1000  # 661 samples, slightly less than 30 ms
    path = tmp_path / "speech.wav"
    write_wav(path, b"\x00\x20" * (4 * chunk) + bytes(2 * 17 * chunk), rate)
    vad = EnergyVAD(rate=rate)

    async def boundaries():
        events = []
        async for pcm, _ in wav_chunks(path, realtime=False):
            events.extend((e.kind, e.t) for e in vad.feed(pcm) if e.kind != "speech")
        return events

    # Three chunks fall short of 90 ms, but 17 silent chunks exceed 500 ms.
    assert asyncio.run(boundaries()) == [("start", 4 * chunk / rate), ("end", 21 * chunk / rate)]


def test_vad_counts_partial_milliseconds_at_thresholds():
    rate = 44100
    vad = EnergyVAD(rate=rate)
    voiced = b"\x00\x20"
    assert not vad.feed(voiced * 3968)  # One sample short of 90 ms.
    start, = vad.feed(voiced)
    assert (start.kind, start.t) == ("start", 0.09)
    speech, = vad.feed(bytes(2 * 22049))  # One sample short of 500 ms.
    assert speech.kind == "speech"
    assert [(e.kind, e.t) for e in vad.feed(bytes(2))] == [("speech", 0.59), ("end", 0.59)]


def test_vad_flush_timestamp_includes_idle_samples():
    vad = EnergyVAD(rate=RATE)
    for _ in range(1000):
        vad.feed(bytes(2 * 17))
    vad.feed(tone(0.09))
    end, = vad.flush()
    assert end.t == (17000 + 1440) / RATE


def test_wav_roundtrip_and_resample(tmp_path):
    path = tmp_path / "a.wav"
    write_wav(path, tone(0.2), RATE)
    pcm, rate = read_wav(path)
    assert rate == RATE and len(pcm) == len(tone(0.2))
    assert abs(len(resample(pcm, RATE, 24000)) / 2 - 0.2 * 24000) <= 2


def test_voice_pipeline_acts_before_utterance_ends(tmp_path):
    path = tmp_path / "speech.wav"
    write_wav(path, silence(0.3) + tone(2.5) + silence(0.8), RATE)
    intents, finals = [], []
    pipe = VoicePipeline(
        FakeSTT("search for jev in the browser please"),
        FakeDecider({"addressed_to_agent": 0.95, "intent_complete": 0.9}),
        partial_every_s=0.3,
        on_intent=intents.append,
        on_final=finals.append,
    )
    events = asyncio.run(pipe.run(wav_chunks(path, realtime=True, chunk_ms=30)))
    intent = [e for e in events if e.kind == "intent"]
    final = [e for e in events if e.kind == "final"]
    assert intent and final
    assert intent[0].t < final[0].t  # started acting before the final transcript
    assert intents[0] != finals[0]  # the intent came from a partial
    assert finals == ["search for jev in the browser please"]


def test_voice_pipeline_ignores_background_talk(tmp_path):
    path = tmp_path / "talk.wav"
    write_wav(path, tone(0.8) + silence(0.8), RATE)
    intents = []
    pipe = VoicePipeline(FakeSTT("yeah see you tomorrow"), FakeDecider({"addressed_to_agent": 0.1}), on_intent=intents.append)
    events = asyncio.run(pipe.run(wav_chunks(path, realtime=False)))
    assert intents == [] and [e.kind for e in events][-1] == "ignored"


def test_cli_parser_and_replay(tmp_path, capsys):
    args = build_parser().parse_args(["run", "--text", "x", "--provider", "fake:s"])
    assert args.live is False and args.text == "x"
    run = tmp_path / "r.jsonl"
    lines = [
        {"t": 0, "type": "session", "provider": "fake:s", "decider": "local", "live": False},
        {"t": 0.1, "type": "turn", "turn": 1, "frame_seq": 1},
        {"t": 0.5, "type": "turn_done", "turn": 1, "text": "click 1 1\n"},
        {"t": 0.6, "type": "timing", "turn": 1, "index": 1, "command": "click 1 1", "frame_t": 0.0,
         "request_t": 0.1, "headers_t": 0.2, "line_start_t": 0.3, "line_done_t": 0.35, "dispatched_t": 0.4,
         "app_response_t": None, "feedback_t": None, "extra": {}},
        {"t": 0.7, "type": "run_done", "status": "done", "summary": "ok"},
    ]
    run.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    assert main(["replay", str(run)]) == 0
    out = capsys.readouterr().out
    assert "click 1 1" in out and "done: ok" in out and "400" in out


def test_voice_source_failure_is_reported_not_hung(monkeypatch):
    """A mic source that fails (e.g. sounddevice missing) must end the wait
    with its error instead of hanging the run silently. No real microphone:
    the source is a stub that raises."""
    import types

    import pytest

    from freefall import audio, cli
    from freefall.config import Config

    async def broken_mic(*_a, **_k):
        raise RuntimeError("live mic needs the voice extra")
        yield  # pragma: no cover - makes this an async generator

    monkeypatch.setattr(audio, "mic_chunks", broken_mic)
    cfg = Config()
    cfg.stt = "fake:hi"
    args = types.SimpleNamespace(voice_file=None)
    brain = types.SimpleNamespace()

    async def go():
        return await asyncio.wait_for(cli._voice_start(args, cfg, FakeDecider(), brain, lambda _line: None), 2)

    with pytest.raises(RuntimeError, match="live mic needs the voice extra"):
        asyncio.run(go())


def test_gemini_stt_mocked(monkeypatch):
    from unittest.mock import patch

    import httpx

    from freefall.audio import stt as stt_mod
    from freefall.config import Config

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["url"] = str(req.url)
        seen["key"] = req.headers.get("x-goog-api-key")
        body = json.loads(req.content)
        seen["mime"] = body["contents"][0]["parts"][0]["inline_data"]["mime_type"]
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "open settings"}]}}]})

    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        with patch.object(stt_mod, "client", return_value=mock_client):
            rec = stt_mod.make_stt("gemini:gemini-3.5-flash-lite", Config())
            text = asyncio.run(rec.transcribe(tone(0.1), RATE))
    finally:
        asyncio.run(mock_client.aclose())

    assert text == "open settings"
    assert seen["url"].endswith("/models/gemini-3.5-flash-lite:generateContent")
    assert seen["key"] == "test-key"
    assert seen["mime"] == "audio/wav"


def test_deepseek_stt_mocked_and_resolve(monkeypatch):
    from unittest.mock import patch

    import httpx

    from freefall.audio import stt as stt_mod
    from freefall.config import Config

    for env in ("OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "DEEPSEEK_API_KEY"):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "ds-test-key")
    cfg = Config(provider="deepseek:deepseek-flash")
    assert stt_mod.resolve_stt(cfg) == "deepseek:deepseek-asr"

    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["url"] = str(req.url)
        seen["auth"] = req.headers.get("authorization")
        seen["ctype"] = req.headers.get("content-type", "")
        seen["has_riff"] = b"RIFF" in req.content
        return httpx.Response(200, json={"request_id": "r1", "text": "打开设置", "duration_ms": 120})

    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        with patch.object(stt_mod, "client", return_value=mock_client):
            rec = stt_mod.make_stt("deepseek:deepseek-asr", cfg)
            text = asyncio.run(rec.transcribe(tone(0.1), RATE))
    finally:
        asyncio.run(mock_client.aclose())

    assert text == "打开设置"
    assert seen["url"] == "https://api.deepseek.com/v1/tools/asr"
    assert seen["auth"] == "Bearer ds-test-key"
    assert "multipart/form-data" in seen["ctype"] and seen["has_riff"]
