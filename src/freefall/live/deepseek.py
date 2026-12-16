"""DeepSeek Live backend: always-on voice + screen session powered solely by DEEPSEEK_API_KEY.

Combines three DeepSeek API endpoints under one key:
  - Speech-to-text:  POST /v1/tools/asr          (24 kHz 16-bit PCM WAV -> text)
  - Vision + tools:  POST /v1/chat/completions   (deepseek-flash with image_url + tools)
  - Text-to-speech:  POST /v1/tools/tts          (streaming 24 kHz 16-bit mono PCM -> speaker)

Energy VAD segments utterances from the continuous 24 kHz mic stream with a short
pre-roll buffer and barge-in cancellation when the user speaks over a reply.
"""
from __future__ import annotations

import asyncio
import collections
import json
import sys
import time
from typing import Any, AsyncIterator, Sequence

import httpx

from ..audio.stt import DeepSeekTranscription
from ..providers._http import _safe_error_text, client
from ..providers.base import ProviderError
from ..redact import redact
from ..types import Frame, ToolSpec
from .agent import voiced
from .base import LiveEvent, Usage, resample_pcm16

DEFAULT_MODEL = "deepseek-flash"
DEFAULT_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_VOICE_ID = "stella"
MAX_UTTERANCE_BYTES = 24_000 * 2 * 20  # 20 s max single utterance before auto-flush
MIN_VOICED_S = 0.12
MAX_HISTORY_MESSAGES = 16
MAX_TOOL_ROUNDS = 6
TTS_CHUNK_BYTES = 3840  # 80 ms @ 24 kHz mono PCM16 (even byte count)


def _pcm_rms(pcm: bytes) -> float:
    import array
    import math

    a = array.array("h")
    a.frombytes(pcm[: len(pcm) // 2 * 2][:4800])
    if not a:
        return 0.0
    return math.sqrt(sum(x * x for x in a[::4]) / len(a[::4])) / 32768.0


def _sanitize_tool_history(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ensure every assistant message with tool_calls is immediately followed by
    matching tool results (drops dangling interrupted tool_calls so turn N+1 never 400s)."""
    out: list[dict[str, Any]] = []
    i = 0
    n = len(messages)
    while i < n:
        msg = messages[i]
        role = msg.get("role")
        if role == "tool":
            # Orphaned tool result without preceding assistant tool_calls
            i += 1
            continue
        if role == "assistant" and msg.get("tool_calls"):
            expected = {tc.get("id") for tc in msg["tool_calls"] if tc.get("id")}
            j = i + 1
            found: dict[str, dict[str, Any]] = {}
            while j < n and messages[j].get("role") == "tool":
                cid = messages[j].get("tool_call_id")
                if cid in expected:
                    found[cid] = messages[j]
                j += 1
            if expected and expected.issubset(found.keys()):
                out.append(msg)
                for tc in msg["tool_calls"]:
                    cid = tc.get("id")
                    if cid in found:
                        out.append(found[cid])
            elif msg.get("content"):
                out.append({"role": "assistant", "content": msg["content"]})
            i = j
            continue
        out.append(msg)
        i += 1
    return out


def _openai_tools(tools: Sequence[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            },
        }
        for t in tools
    ]


def _strip_old_images(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only the latest user image inline so multi-turn payloads stay small."""
    last_img_idx = -1
    for idx, msg in enumerate(messages):
        content = msg.get("content")
        if isinstance(content, list) and any(p.get("type") == "image_url" for p in content):
            last_img_idx = idx
    out: list[dict[str, Any]] = []
    for idx, msg in enumerate(messages):
        content = msg.get("content")
        if idx != last_img_idx and isinstance(content, list):
            parts = [
                {"type": "text", "text": "[earlier screen frame]"} if p.get("type") == "image_url" else p
                for p in content
            ]
            out.append({**msg, "content": parts})
        else:
            out.append(msg)
    return out


def _trim_history(history: list[dict[str, Any]], limit: int = MAX_HISTORY_MESSAGES) -> list[dict[str, Any]]:
    """Slice to the last `limit` messages without starting on an orphaned tool message."""
    if len(history) <= limit:
        return list(history)
    start = len(history) - limit
    while start < len(history) and history[start].get("role") == "tool":
        start += 1
    return list(history[start:])


class DeepSeekLiveBackend:
    max_fps = 1.0
    audio_rate = 24_000
    prefers_crops = False

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        api_key: str | None,
        base_url: str = DEFAULT_BASE_URL,
        silence_ms: int = 500,
        voice_id: str = DEFAULT_VOICE_ID,
        vad_threshold: float = 0.01,
        echo_threshold: float = 0.055,
    ):
        if not api_key:
            raise ProviderError("no DeepSeek API key (set DEEPSEEK_API_KEY)")
        self.model = model or DEFAULT_MODEL
        self.name = f"deepseek-live:{self.model}"
        self._key = api_key
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self.silence_s = max(0.15, silence_ms / 1000.0)
        self.voice_id = voice_id or DEFAULT_VOICE_ID
        self.vad_threshold = vad_threshold
        self.echo_threshold = echo_threshold
        self._stt = DeepSeekTranscription("deepseek-asr", api_key, self.base_url)

        self.q: asyncio.Queue[LiveEvent] = asyncio.Queue()
        self._system = ""
        self._tools: list[dict[str, Any]] = []
        self._history: list[dict[str, Any]] = []
        self._latest_frame: Frame | None = None
        self._latest_note = ""
        self._preroll: collections.deque[bytes] = collections.deque(maxlen=8)
        self._utterance = bytearray()
        self._speaking = False
        self._quiet_s = 0.0
        self._voiced_s = 0.0
        self._noise_floor = 0.002
        self._tts_until = 0.0
        self._send_thinking = True
        self._pending_tools: set[str] = set()
        self._tool_rounds = 0
        self._turn_task: asyncio.Task | None = None
        self._closed = False
        self._last_tx = time.monotonic()

    @property
    def idle_s(self) -> float:
        return time.monotonic() - self._last_tx

    async def connect(self, system: str, tools: Sequence[ToolSpec]) -> None:
        self._system = system
        self._tools = _openai_tools(tools)
        self._last_tx = time.monotonic()
        print(f"live: connected {self.name} (silence_s={self.silence_s:.2f})", file=sys.stderr, flush=True)

    def _cancel_active_turn(self) -> None:
        self._pending_tools.clear()
        if self._turn_task and not self._turn_task.done():
            self._turn_task.cancel()

    async def _flush_utterance(self) -> None:
        self._speaking = False
        audio = bytes(self._utterance)
        spoken_s = self._voiced_s
        self._utterance.clear()
        self._quiet_s = 0.0
        self._voiced_s = 0.0
        await self.q.put(LiveEvent("activity", active=False))
        if spoken_s >= MIN_VOICED_S and audio:
            print(f"live: utterance captured ({spoken_s:.2f}s voiced, {len(audio)} bytes)", file=sys.stderr, flush=True)
            self._start_turn(audio=audio)

    async def send_audio(self, pcm: bytes, rate: int) -> None:
        if self._closed or not pcm:
            return
        if rate != self.audio_rate:
            pcm = resample_pcm16(pcm, rate, self.audio_rate)
        dur = len(pcm) / 2 / self.audio_rate
        rms = _pcm_rms(pcm)
        adaptive = min(0.045, max(self.vad_threshold, self._noise_floor * 2.5))
        thresh = max(adaptive, self.echo_threshold) if time.monotonic() < self._tts_until else adaptive
        if rms > thresh:
            if not self._speaking:
                self._speaking = True
                self._quiet_s = 0.0
                self._voiced_s = dur
                self._utterance.clear()
                for pre in self._preroll:
                    self._utterance.extend(pre)
                self._preroll.clear()
                self._utterance.extend(pcm)
                if self._turn_task and not self._turn_task.done():
                    self._cancel_active_turn()
                    self._tts_until = 0.0
                    await self.q.put(LiveEvent("interrupted"))
                await self.q.put(LiveEvent("activity", active=True))
            else:
                self._utterance.extend(pcm)
                self._quiet_s = 0.0
                self._voiced_s += dur
                if len(self._utterance) >= MAX_UTTERANCE_BYTES:
                    await self._flush_utterance()
            return

        if not self._speaking:
            if time.monotonic() >= self._tts_until:
                # Slowly track ambient room noise floor while idle
                self._noise_floor = self._noise_floor * 0.95 + rms * 0.05
            self._preroll.append(pcm)
            return

        if len(self._utterance) + len(pcm) <= MAX_UTTERANCE_BYTES:
            self._utterance.extend(pcm)
        self._quiet_s += dur
        if self._quiet_s >= self.silence_s or len(self._utterance) >= MAX_UTTERANCE_BYTES:
            await self._flush_utterance()

    async def send_frame(self, frame: Frame, note: str = "") -> bool:
        if self._closed:
            return False
        self._latest_frame = frame
        self._latest_note = note
        self._last_tx = time.monotonic()
        return True

    async def send_text(self, text: str) -> None:
        if self._closed or not text.strip():
            return
        self._start_turn(text=text.strip())

    async def send_tool_result(self, call_id: str, name: str, result: dict) -> None:
        if self._closed:
            return
        self._history.append(
            {
                "role": "tool",
                "tool_call_id": call_id,
                "name": name,
                "content": json.dumps(result, ensure_ascii=False),
            }
        )
        self._pending_tools.discard(call_id)
        if not self._pending_tools:
            if self._tool_rounds >= MAX_TOOL_ROUNDS:
                await self.q.put(LiveEvent("turn_complete"))
                return
            self._tool_rounds += 1
            self._start_turn(continue_tools=True)

    def _start_turn(
        self,
        *,
        audio: bytes | None = None,
        text: str | None = None,
        continue_tools: bool = False,
    ) -> None:
        if not continue_tools:
            self._cancel_active_turn()
            self._tool_rounds = 0
        task = asyncio.create_task(self._run_turn(audio=audio, text=text, continue_tools=continue_tools))
        self._turn_task = task

    async def _run_turn(
        self,
        *,
        audio: bytes | None = None,
        text: str | None = None,
        continue_tools: bool = False,
    ) -> None:
        try:
            if audio is not None:
                transcript = await self._stt.transcribe(audio, self.audio_rate)
                print(f"live: asr ({self._stt.last_ms:.0f}ms) len={len(transcript)}", file=sys.stderr, flush=True)
                if not transcript:
                    return
                await self.q.put(LiveEvent("transcript_in", text=transcript, final=True))
                text = transcript

            if text is not None:
                self._history.append(self._user_message(text))
            elif continue_tools and self._latest_frame is not None:
                # Attach the freshest post-action screenshot only if no tool calls remain open.
                self._history.append(self._user_message("[Updated screen after tool execution]"))

            data = await self._chat_completion()
            usage = data.get("usage") or {}
            if usage:
                await self.q.put(
                    LiveEvent(
                        "usage",
                        usage=Usage(
                            in_text=int(usage.get("prompt_tokens") or 0),
                            out_text=int(usage.get("completion_tokens") or 0),
                        ),
                    )
                )

            choices = data.get("choices") or []
            if not choices:
                await self.q.put(LiveEvent("turn_complete"))
                return

            msg = choices[0].get("message") or {}
            content = (msg.get("content") or "").strip()
            tool_calls = msg.get("tool_calls") or []

            assistant_msg: dict[str, Any] = {"role": "assistant", "content": content}
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            self._history.append(assistant_msg)
            self._history = _trim_history(self._history, MAX_HISTORY_MESSAGES * 2)

            if content:
                await self.q.put(LiveEvent("transcript_out", text=content, final=not tool_calls))
                await self._speak(content)

            if tool_calls:
                self._pending_tools = {tc["id"] for tc in tool_calls if tc.get("id")}
                for tc in tool_calls:
                    fn = tc.get("function") or {}
                    raw_args = fn.get("arguments") or "{}"
                    try:
                        args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except (ValueError, TypeError):
                        args = {}
                    if not isinstance(args, dict):
                        args = {}
                    await self.q.put(
                        LiveEvent(
                            "tool_call",
                            call_id=tc.get("id") or f"ds_{int(time.monotonic() * 1000)}",
                            name=fn.get("name", ""),
                            args=args,
                        )
                    )
                return

            await self.q.put(LiveEvent("turn_complete"))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self.q.put(LiveEvent("error", text=redact(f"{type(exc).__name__}: {exc}")[:200]))
            await self.q.put(LiveEvent("turn_complete"))

    def _user_message(self, text: str) -> dict[str, Any]:
        full_text = f"{self._latest_note}\n{text}".strip() if self._latest_note else text
        if self._latest_frame is not None:
            return {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": self._latest_frame.data_url()}},
                    {"type": "text", "text": full_text},
                ],
            }
        return {"role": "user", "content": full_text}

    def _build_messages(self) -> list[dict[str, Any]]:
        trimmed = _sanitize_tool_history(_trim_history(self._history, MAX_HISTORY_MESSAGES))
        trimmed = _strip_old_images(trimmed)
        return [{"role": "system", "content": self._system}] + trimmed

    async def _chat_completion(self) -> dict[str, Any]:
        headers = {
            "authorization": f"Bearer {self._key}",
            "content-type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._build_messages(),
            "temperature": 0.2,
            "max_tokens": 800,
        }
        if self._tools:
            payload["tools"] = self._tools
            payload["tool_choice"] = "auto"
        if self._send_thinking:
            payload["thinking"] = {"type": "disabled"}

        self._last_tx = time.monotonic()
        resp = await client(self.base_url).post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=payload,
            timeout=httpx.Timeout(45.0),
        )
        if resp.status_code == 400 and self._send_thinking and "thinking" in resp.text.lower():
            self._send_thinking = False
            payload.pop("thinking", None)
            resp = await client(self.base_url).post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=httpx.Timeout(45.0),
            )
        if resp.status_code >= 400:
            raise ProviderError(f"deepseek live HTTP {resp.status_code}: {_safe_error_text(resp.content, 200)}")
        return resp.json()

    async def _speak(self, text: str) -> None:
        """Stream 24 kHz 16-bit mono PCM speech from DeepSeek TTS into audio_out."""
        clean = text.strip()
        if not clean or self._closed:
            return
        headers = {
            "authorization": f"Bearer {self._key}",
            "content-type": "application/json",
        }
        payload = {
            "text": clean[:2000],
            "voice_id": self.voice_id,
            "format": "pcm",
            "filter_markdown": True,
        }
        try:
            carry = b""
            async with client(self.base_url).stream(
                "POST",
                f"{self.base_url}/tools/tts",
                headers=headers,
                json=payload,
                timeout=httpx.Timeout(30.0),
            ) as resp:
                if resp.status_code >= 400:
                    body = await resp.aread()
                    await self.q.put(
                        LiveEvent("error", text=f"deepseek tts HTTP {resp.status_code}: {_safe_error_text(body, 160)}")
                    )
                    return
                async for raw in resp.aiter_bytes(chunk_size=TTS_CHUNK_BYTES):
                    if self._closed:
                        return
                    if not raw:
                        continue
                    buf = carry + raw
                    even = len(buf) // 2 * 2
                    carry = buf[even:]
                    if even:
                        chunk = buf[:even]
                        dur = even / 2 / self.audio_rate
                        self._tts_until = max(self._tts_until, time.monotonic()) + dur
                        await self.q.put(LiveEvent("audio_out", audio=chunk))
            if self._tts_until > time.monotonic():
                self._tts_until = min(self._tts_until + 0.25, time.monotonic() + 12.0)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # TTS is best-effort: keep the Live session alive with text bubble fallback.
            await self.q.put(LiveEvent("error", text=redact(f"deepseek tts: {exc}")[:160]))

    async def events(self) -> AsyncIterator[LiveEvent]:
        while True:
            ev = await self.q.get()
            yield ev
            if ev.kind == "closed":
                return

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._tts_until = 0.0
        self._cancel_active_turn()
        if self._turn_task:
            await asyncio.gather(self._turn_task, return_exceptions=True)
        print(f"live: closed {self.name}", file=sys.stderr, flush=True)
        await self.q.put(LiveEvent("closed"))


def create(model: str, config, silence_ms: int = 500, **kw) -> DeepSeekLiveBackend:
    return DeepSeekLiveBackend(
        model or DEFAULT_MODEL,
        api_key=config.api_key("deepseek"),
        base_url=config.base_url("deepseek"),
        silence_ms=silence_ms,
        **kw,
    )
