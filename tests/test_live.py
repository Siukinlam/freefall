"""Live mode: offline tests (fake backend, local session, no network)."""
import array
import asyncio
import json
import math
from io import BytesIO
from unittest.mock import AsyncMock, Mock

import pytest
from PIL import Image

from freefall.config import Config
from freefall.live import make_backend, match_ax
from freefall.live.agent import voiced
from freefall.live.base import Usage, resample_pcm16
from freefall.live.fake import FakeLiveBackend
from freefall.live.gemini import GeminiLiveBackend, usage_from
from freefall.live.openai import OpenAIRealtimeBackend
from freefall.live.openai import usage_from as oa_usage
from freefall.server.session import Session
from freefall.types import Frame

FIXTURE = [
    dict(role="AXStaticText", value="Fixture", x=907, y=526, w=54, h=20),
    dict(role="AXTextField", placeholder="Search", id="search-field", x=907, y=558, w=259, h=20),
    dict(role="AXButton", label="Search", id="search-button", x=1172, y=558, w=57, h=20),
    dict(role="AXStaticText", id="result-label", value="Results for Jev", x=907, y=590, w=120, h=15),
    dict(role="AXButton", title="Jev result 1", id="result-1", x=907, y=612, w=90, h=16),
    dict(role="AXButton", title="Jev result 2", id="result-2", x=907, y=632, w=90, h=16),
    dict(role="AXButton", title="Jev result 3", id="result-3", x=907, y=652, w=90, h=16),
]


def tone(seconds, amp=0.3, rate=24000):
    a = array.array("h", (int(amp * 32767 * math.sin(2 * math.pi * 220 * i / rate)) for i in range(int(seconds * rate))))
    return a.tobytes()


def silence(seconds, rate=24000):
    return b"\0" * (int(seconds * rate) * 2)


def jpeg(w=1280, h=831):
    b = BytesIO()
    Image.new("RGB", (w, h), "black").save(b, "JPEG")
    return b.getvalue()


def test_match_ax_targets_and_ordinals():
    get = lambda t: (match_ax(t, FIXTURE) or ({},))[0].get("id")  # noqa: E731
    assert get("search field") == "search-field"
    assert get("the Search button") == "search-button"
    assert get("second result") == "result-2"
    assert get("the second result in the list") == "result-2"
    assert get("last result") == "result-3"
    assert get("send button") is None


def test_voiced_and_resample():
    assert voiced(tone(0.04)) and not voiced(silence(0.04))
    out = resample_pcm16(tone(0.1), 24000, 16000)
    assert abs(len(out) // 2 - 1600) <= 1


def test_usage_cost():
    u = usage_from({"promptTokensDetails": [{"modality": "AUDIO", "tokenCount": 1000}, {"modality": "IMAGE", "tokenCount": 2000},
                                            {"modality": "TEXT", "tokenCount": 500}], "responseTokenCount": 30, "thoughtsTokenCount": 20})
    assert (u.in_audio, u.in_image, u.in_text, u.out_text) == (1000, 2000, 500, 50)
    assert abs(u.cost("gemini-4-live") - (1000 * 3 + 2000 * 1 + 500 * 0.75 + 50 * 4.5) / 1e6) < 1e-12
    o = oa_usage({"input_token_details": {"audio_tokens": 10, "image_tokens": 5}, "output_token_details": {"text_tokens": 3}})
    assert (o.in_audio, o.in_image, o.out_text) == (10, 5, 3)
    assert Usage().cost("unknown-model") == 0.0


class StubGeminiSession:
    def __init__(self, msgs):
        self.msgs = list(msgs)

    async def recv_message(self):
        if not self.msgs:
            from freefall.providers.base import ProviderError

            raise ProviderError("closed")
        return self.msgs.pop(0)


def test_gemini_events_parsing():
    b = GeminiLiveBackend(api_key="k")
    b.session = StubGeminiSession([
        {"voiceActivity": {"type": "ACTIVITY_START"}},
        {"serverContent": {"inputTranscription": {"text": "search for Jev"}}},
        {"toolCall": {"functionCalls": [{"id": "c1", "name": "act", "args": {"lines": ["press enter"]}}]}},
        {"serverContent": {"interrupted": True}},
        {"serverContent": {"outputTranscription": {"text": "Done."}, "turnComplete": True},
         "usageMetadata": {"promptTokenCount": 10, "responseTokenCount": 2}},
    ])

    async def run():
        return [e async for e in b.events()]

    kinds = [(e.kind, e.name or e.text) for e in asyncio.run(run())]
    assert ("activity", "") in kinds
    assert ("transcript_in", "search for Jev") in kinds
    assert ("tool_call", "act") in kinds
    assert ("interrupted", "") in kinds
    assert ("transcript_out", "Done.") in kinds and ("turn_complete", "") in kinds
    assert kinds[-1][0] == "closed"


def test_openai_session_update_has_tools_and_vad():
    b = OpenAIRealtimeBackend(api_key="k")
    from freefall.live import TOOLS

    s = b.session_update("sys", TOOLS)["session"]
    assert {t["name"] for t in s["tools"]} == {"act", "find", "check", "say", "task"}
    assert s["audio"]["input"]["turn_detection"]["interrupt_response"] is True
    assert b.prefers_crops and b.max_fps <= 1


@pytest.mark.parametrize(("limit", "expected"), [(1, "FFFFF"), (2, "FCFFC"), (3, "FCCFC")])
def test_openai_crops_keep_a_full_screen_in_context(limit, expected):
    from freefall.live.agent import LiveAgent

    # F = full screen, C = crop. Two small changes, a new screen, then a small change.
    screen = Image.new("RGB", (320, 160))
    frames = []
    boxes = [None, (16, 16, 48, 48), (256, 96, 288, 128), (0, 0, 320, 160), (80, 64, 112, 96)]
    for seq, box in enumerate(boxes, 1):
        if box:
            screen.paste("black" if seq == 5 else "white", box)
        buf = BytesIO()
        screen.save(buf, "JPEG")
        frames.append(Frame(buf.getvalue(), *screen.size, t=float(seq), seq=seq))

    async def run():
        session = Mock()
        session.ring.wait_for = AsyncMock(side_effect=frames)
        session.ring.newest.side_effect = frames
        backend = OpenAIRealtimeBackend(api_key="k")
        backend.keep_images = limit
        backend._ws = AsyncMock()
        agent = LiveAgent(session, backend, None, None)
        agent.frame_gap = lambda: 0
        with pytest.raises(StopAsyncIteration):
            await agent._frames()
        return [json.loads(call.args[0]) for call in backend._ws.send.await_args_list]

    # Replay the wire messages. Even between deletes a crop needs its full screen.
    retained = {}
    sent = ""
    for message in asyncio.run(run()):
        if message["type"] == "conversation.item.delete":
            del retained[message["item_id"]]
        else:
            assert len(retained) <= limit
            item = message["item"]
            content = item["content"]
            kind = "C" if content[0]["type"] == "input_text" else "F"
            if kind == "F":
                assert content[-1]["image_url"] == frames[len(sent)].data_url()
            retained[item["id"]] = kind
            sent += kind
        assert next(iter(retained.values())) == "F"
    assert sent == expected
    assert len(retained) <= limit


def test_openai_crops_cannot_outlive_their_screen(monkeypatch):
    cm = AsyncMock()
    first, second = AsyncMock(), AsyncMock()
    cm.__aenter__.side_effect = [first, second]
    monkeypatch.setattr("freefall.live.openai.connect", Mock(return_value=cm))

    async def run():
        backend = OpenAIRealtimeBackend(api_key="k")
        full = Frame(jpeg(320, 160), 320, 160, 0)
        crop = Frame(jpeg(16, 16), 16, 16, 1, meta={"crop": [8, 8, 16, 16]})
        await backend.connect("sys", [])
        assert await backend.send_frame(full)
        assert await backend.send_frame(crop, "update")
        assert not await backend.send_frame(crop, "update")
        await backend.close()
        await backend.connect("sys", [])
        assert not await backend.send_frame(crop, "update")
        assert await backend.send_frame(full)
        await backend.close()

    asyncio.run(run())
    # No deletes referencing image IDs from the old connection.
    assert [json.loads(c.args[0])["type"] for c in second.send.await_args_list] == [
        "session.update", "conversation.item.create"
    ]


def local_session():
    cfg = Config(provider="fake:scripted", decider="local", grounder="", live_provider="fake:fixture")
    s = Session(cfg)
    s.capabilities = {"ax.query"}
    s.ring.push(Frame(jpeg(), 1280, 831, s.clock.now()))
    seen = []

    async def ax_query():
        seen.append(1)
        return FIXTURE

    s.ax_query = ax_query
    return s, seen


def test_live_agent_end_to_end_with_fake_backend():
    async def run():
        s, seen = local_session()
        await s.live_start()
        assert isinstance(s.live.backend, FakeLiveBackend)
        # utterance 1, pause, utterance 2, pause: sent like a client mic
        for chunk in (tone(0.6), silence(0.5), tone(0.6), silence(0.5)):
            for i in range(0, len(chunk), 1920):
                s.media(bytes([2]) + b"\0" * 12 + chunk[i : i + 1920])
            await asyncio.sleep(0.05)
        for _ in range(100):
            if len(s.live.backend.results) >= 3:
                break
            await asyncio.sleep(0.05)
        results = s.live.backend.results
        trace = s.live.trace
        await s.live_stop()
        return results, trace, seen

    results, trace, seen = asyncio.run(run())
    acts = [r for n, r in results if n == "act"]
    assert len(acts) == 2 and all(a["ok"] for a in acts), results
    assert acts[0]["done"][0].startswith("click 1036 568")  # search field center
    assert acts[1]["done"][0].startswith("click 952 640")  # second result center
    assert seen and any(t.get("vad") == "end" for t in trace)


def test_act_rejects_raw_coordinates_and_unknown_refs():
    async def run():
        s, _ = local_session()
        await s.live_start()
        a = s.live
        raw = await a.tool_act(["click 100 100"])
        ref = await a.tool_act(["click @t9"])
        found = await a.tool_find("Search button")
        by_ref = await a.tool_act([f"click @{found['ref']}"])
        near = await a.tool_act(["click 1200 567"])  # within 16 px of a find result
        await s.live_stop()
        return raw, ref, found, by_ref, near

    raw, ref, found, by_ref, near = asyncio.run(run())
    assert not raw["ok"] and "raw coordinates" in raw["error"]
    assert not ref["ok"] and "unknown ref" in ref["error"]
    assert found["found"] and found["via"] == "ax"
    assert by_ref["ok"] and near["ok"]


def test_frame_pacing_fast_when_speaking_slow_when_idle():
    async def run():
        s, _ = local_session()
        await s.live_start()
        a = s.live
        idle = a.frame_gap()
        a.last_voice_t = s.clock.now()
        talking = a.frame_gap()
        await s.live_stop()
        return idle, talking

    idle, talking = asyncio.run(run())
    assert idle == 3.0 and talking == 1.0


def test_live_protocol_events_route_audio_and_stop():
    class WS:
        def __init__(self):
            self.sent = []

        async def send(self, m):
            self.sent.append(m)

    async def run():
        s, _ = local_session()
        s.ws, s.local = WS(), False
        await s.receive(json.dumps({"type": "live.start", "data": {}}))
        s.media(bytes([2]) + b"\0" * 12 + tone(0.04))
        await asyncio.sleep(0.05)
        heard = s.live.metrics.audio_s
        await s.receive(json.dumps({"type": "computer.input.nack", "data": {"scope": "escape", "cmd_ids": [], "released": []}}))
        types = [json.loads(m)["type"] for m in s.ws.sent if isinstance(m, str)]
        return heard, s.live, types, len(s.audio)

    heard, live, types, buffered = asyncio.run(run())
    assert heard > 0 and buffered == 0  # live audio is not buffered for push-to-talk
    assert live is None  # Esc twice ends the live session
    assert types.count("live.state") == 2


def test_scripted_models_need_dry_run_or_a_declared_target_app():
    async def run():
        s, _ = local_session()
        s.local = False
        s.modes = {"dry-run", "background", "drive"}
        s.mode = "background"
        out = {"dry": s.scripted_ok("dry-run"), "bg_no_target": s.scripted_ok("background")}
        await s.live_start()
        out["live_act_no_target"] = await s.live_act(["press enter"])
        s.target_app = "FixtureApp"
        out["bg_target"] = s.scripted_ok("background")
        s.consent = True
        out["drive_target"] = s.scripted_ok("drive")
        await s.live_stop()
        return out

    out = asyncio.run(run())
    assert out["dry"] and not out["bg_no_target"] and out["bg_target"] and not out["drive_target"]
    assert out["live_act_no_target"][0].startswith("denied")


def test_grounder_follows_the_provider_coordinate_space():
    from freefall.live.resolve import ProviderGrounder

    class Stub:
        def __init__(self, space, reply):
            self.coordinate_space, self.reply, self.prompt = space, reply, ""

        async def stream(self, msgs, images=None, max_tokens=0):
            self.prompt = msgs[-1].content
            yield self.reply

    def grounder(provider):
        g = ProviderGrounder.__new__(ProviderGrounder)
        g.provider, g.calls, g.input_tokens, g.output_tokens = provider, 0, 0, 0
        return g

    frame = Frame(jpeg(1000, 800), 1000, 800, 0.0)
    grid = Stub("norm1000", "click 500 500")
    assert asyncio.run(grounder(grid).locate("Search", frame)) == (500, 400)
    assert "0-1000 grid" in grid.prompt
    px = Stub("pixels", "click 500 500")
    assert asyncio.run(grounder(px).locate("Search", frame)) == (500, 500)
    assert "1000x800" in px.prompt


def test_make_backend_specs():
    cfg = Config()
    assert make_backend("fake:fixture", cfg).name == "fake:fixture"
    try:
        make_backend("nope:x", cfg)
    except ValueError as exc:
        assert "unknown live provider" in str(exc)
    else:
        raise AssertionError


def test_deepseek_live_end_to_end_asr_tools_and_tts(monkeypatch):
    from unittest.mock import patch

    import httpx

    from freefall.audio import stt as stt_mod
    from freefall.live import deepseek as ds_live

    for env in ("OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "ds-live-key")

    calls = []
    chat_turn = {"n": 0}
    pcm_reply = b"\x01\x02" * 600  # 1200 bytes even PCM16

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(req.url.path)
        assert req.headers.get("authorization") == "Bearer ds-live-key"
        if req.url.path.endswith("/tools/asr"):
            return httpx.Response(200, json={"request_id": "a1", "text": "click the search field", "duration_ms": 500})
        if req.url.path.endswith("/chat/completions"):
            body = json.loads(req.content)
            chat_turn["n"] += 1
            if chat_turn["n"] == 1:
                assert body["model"] == "deepseek-flash"
                assert body["thinking"] == {"type": "disabled"}
                assert any(
                    isinstance(m.get("content"), list)
                    and any(p.get("type") == "image_url" for p in m["content"])
                    for m in body["messages"]
                )
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "call_ds_1",
                                            "type": "function",
                                            "function": {
                                                "name": "act",
                                                "arguments": json.dumps({"lines": ['click @"search field"']}),
                                            },
                                        }
                                    ],
                                }
                            }
                        ],
                        "usage": {"prompt_tokens": 120, "completion_tokens": 18},
                    },
                )
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"role": "assistant", "content": "Clicked the search field."}}],
                    "usage": {"prompt_tokens": 160, "completion_tokens": 9},
                },
            )
        if req.url.path.endswith("/tools/tts"):
            body = json.loads(req.content)
            assert body["format"] == "pcm" and body["text"] == "Clicked the search field."
            return httpx.Response(200, content=pcm_reply, headers={"content-type": "audio/pcm"})
        return httpx.Response(404)

    class WS:
        def __init__(self, session_ref):
            self.s = session_ref
            self.text_events = []
            self.media_frames = []

        async def send(self, m):
            if isinstance(m, bytes):
                self.media_frames.append(m)
            else:
                ev = json.loads(m)
                self.text_events.append(ev)
                if ev.get("type") == "computer.commands":
                    for cmd in ev["data"].get("cmds", []):
                        self.s.resolve(cmd["cmd_id"], {"cmd_id": cmd["cmd_id"], "ok": True, "at": 0.0})

    async def run():
        mock_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        cfg = Config(provider="deepseek:deepseek-flash", decider="local", live_silence_ms=200)
        s = Session(cfg)
        s.ws, s.local = WS(s), False
        s.mode, s.modes, s.capabilities = "dry-run", {"dry-run"}, {"ax.query", "live", "voice.out"}
        s.ring.push(Frame(jpeg(), 1280, 831, 0.0, seq=1), seq=1)

        async def ax_query():
            return FIXTURE

        s.ax_query = ax_query
        try:
            with patch.object(ds_live, "client", return_value=mock_client), patch.object(
                stt_mod, "client", return_value=mock_client
            ):
                # Default gemini-live auto-routes to deepseek-live when only DEEPSEEK_API_KEY is present
                await s.live_start("gemini-live:gemini-4-live")
                assert s.live is not None
                assert s.live.backend.name == "deepseek-live:deepseek-flash"
                assert s.live.resolver.grounder is not None
                assert s.live.resolver.grounder.name == "deepseek:deepseek-flash"

                # Feed a frame and one spoken utterance + trailing silence
                await asyncio.sleep(0.05)
                for chunk in (tone(0.3), silence(0.35)):
                    for i in range(0, len(chunk), 1920):
                        s.media(bytes([2]) + b"\0" * 12 + chunk[i : i + 1920])
                    await asyncio.sleep(0.02)

                for _ in range(100):
                    if any(
                        e.get("type") == "live.transcript"
                        and e.get("data", {}).get("role") == "agent"
                        and e.get("data", {}).get("final")
                        for e in s.ws.text_events
                    ):
                        break
                    await asyncio.sleep(0.03)
                await s.live_stop()
                return s.ws.text_events, s.ws.media_frames, s.live
        finally:
            await mock_client.aclose()

    events, media, live_after = asyncio.run(run())
    assert live_after is None
    assert calls.count("/v1/tools/asr") == 1
    assert calls.count("/v1/chat/completions") == 2
    assert calls.count("/v1/tools/tts") == 1
    assert any(e["type"] == "live.transcript" and e["data"]["role"] == "user" and e["data"]["text"] == "click the search field" for e in events)
    assert any(e["type"] == "live.transcript" and e["data"]["role"] == "agent" and "Clicked" in e["data"]["text"] for e in events)
    # Kind 3 (voice) PCM audio streamed back to client
    voice_bytes = b"".join(m[13:] for m in media if m[:1] == b"\x03")
    assert voice_bytes == pcm_reply


def test_live_start_missing_key_emits_error_without_raising(monkeypatch):
    for env in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(env, raising=False)

    class WS:
        def __init__(self):
            self.sent = []

        async def send(self, m):
            self.sent.append(json.loads(m))

    async def run():
        s = Session(Config(provider="deepseek:deepseek-flash", decider="local"))
        s.ws, s.local = WS(), False
        await s.live_start("deepseek-live:deepseek-flash")
        return s.live, s.ws.sent

    live, sent = asyncio.run(run())
    assert live is None
    assert sent and sent[-1]["type"] == "live.state"
    assert sent[-1]["data"]["on"] is False
    assert "DEEPSEEK_API_KEY" in sent[-1]["data"]["error"]


def test_deepseek_live_multi_turn_and_retoggle_and_tool_sanitization(monkeypatch):
    from unittest.mock import patch

    import httpx

    from freefall.audio import stt as stt_mod
    from freefall.live import deepseek as ds_live

    monkeypatch.setenv("DEEPSEEK_API_KEY", "ds-multi-key")

    # 1. Interrupted tool_call sanitization prevents HTTP 400 on subsequent turn
    bad_hist = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "orphan_1", "type": "function", "function": {"name": "act", "arguments": "{}"}}]},
        {"role": "user", "content": "second"},
    ]
    cleaned = ds_live._sanitize_tool_history(bad_hist)
    assert [m["role"] for m in cleaned] == ["user", "user"]

    # 2. Multi-turn inside one Live session + stop + restart Live again
    asr_n = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/tools/asr"):
            asr_n["n"] += 1
            return httpx.Response(200, json={"request_id": f"r{asr_n['n']}", "text": f"turn {asr_n['n']}", "duration_ms": 200})
        if req.url.path.endswith("/chat/completions"):
            return httpx.Response(
                200,
                json={"choices": [{"message": {"role": "assistant", "content": f"reply {asr_n['n']}"}}]},
            )
        if req.url.path.endswith("/tools/tts"):
            return httpx.Response(200, content=b"\x01\x00" * 100, headers={"content-type": "audio/pcm"})
        return httpx.Response(404)

    class WS:
        def __init__(self):
            self.events = []

        async def send(self, m):
            if isinstance(m, str):
                self.events.append(json.loads(m))

    async def speak_once(s):
        for chunk in (tone(0.25), silence(0.35)):
            for i in range(0, len(chunk), 1920):
                s.media(bytes([2]) + b"\0" * 12 + chunk[i : i + 1920])
            await asyncio.sleep(0.01)

    async def wait_agent_count(ws, target):
        for _ in range(100):
            finals = [
                e["data"]["text"]
                for e in ws.events
                if e.get("type") == "live.transcript" and e["data"].get("role") == "agent" and e["data"].get("final")
            ]
            if len(finals) >= target:
                return finals
            await asyncio.sleep(0.02)
        return []

    async def run():
        mock_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        cfg = Config(provider="deepseek:deepseek-flash", decider="local", live_silence_ms=180)
        s = Session(cfg)
        s.ws, s.local = WS(), False
        s.mode, s.modes, s.capabilities = "dry-run", {"dry-run"}, {"ax.query", "live", "voice.out"}
        s.ring.push(Frame(jpeg(), 1280, 831, 0.0, seq=1), seq=1)
        try:
            with patch.object(ds_live, "client", return_value=mock_client), patch.object(
                stt_mod, "client", return_value=mock_client
            ):
                # Session 1: two back-to-back turns
                await s.live_start("deepseek-live:deepseek-flash")
                await speak_once(s)
                f1 = await wait_agent_count(s.ws, 1)
                await asyncio.sleep(0.35)  # wait past brief TTS tail
                await speak_once(s)
                f2 = await wait_agent_count(s.ws, 2)
                await s.live_stop()

                # Session 2: toggle Live back ON and speak a 3rd turn
                await s.live_start("deepseek-live:deepseek-flash")
                await speak_once(s)
                f3 = await wait_agent_count(s.ws, 3)
                await s.live_stop()
                return f1, f2, f3
        finally:
            await mock_client.aclose()

    f1, f2, f3 = asyncio.run(run())
    assert f1 == ["reply 1"]
    assert f2 == ["reply 1", "reply 2"]
    assert f3 == ["reply 1", "reply 2", "reply 3"]
