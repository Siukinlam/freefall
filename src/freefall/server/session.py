"""One app, one task store and at most one acting turn at a time."""

import asyncio
import json
import math
import struct
import sys
import uuid
from contextlib import AsyncExitStack
from dataclasses import asdict
from io import BytesIO

from PIL import Image

from ..audio.stt import make_stt, resolve_stt
from ..brain import BrainConfig
from ..capture.ring import FrameRing
from ..clock import SessionClock
from ..config import split_spec
from ..decide import Question, get_decider
from ..providers import get_provider
from ..redact import redact
from ..tasks import TaskStore
from ..elements import ElementStore
from ..types import Frame
from .dispatch import DryRunOnly, SessionBrain, WireGate, WireSink, scripted

HEADER = struct.Struct(">BdI")
MODES = {"dry-run", "background", "drive"}


class Session:
    def __init__(self, cfg, ws=None):
        self.ws = ws
        self.local = ws is None
        self.cfg = cfg
        self.id = "s_" + uuid.uuid4().hex
        self.clock = SessionClock()
        self.ring = FrameRing(cfg.ring_size)
        self.tasks = TaskStore()
        self.mode = "dry-run"
        self.modes = {"dry-run"}
        self.consent = False
        self.serial = 0
        self.pending = {}
        self.audio = bytearray()
        self.job = None
        self.current = None
        self.stopping = False
        self.stopped = set()
        self.state = {}
        self.held = set()
        self.status = "Listening"
        self.fresh_after = None
        self.capture = None
        self.transcription = None
        self.display = 0
        self.live = None
        # Set from session.create when the client limits itself to one app
        # (frames masked and cropped to its windows). The pointer lane needs
        # it: it must never see the whole display.
        self.target_app = None
        self.last_error = None
        self.capabilities = set()
        self.acted = []  # (t, verb, line) for every acknowledged mutating command
        self.media_seq = 0
        self.frame_guard = None  # optional per-frame privacy check (privacy.FrameGuard)
        self.ax_windows = []  # target window rects from the last ax.result, frame px
        self.ax_frame = None  # [w, h] of the frame those rects belong to
        self.elements = ElementStore()  # accessibility element tables (ax.elements)
        self.guard_refresh = None
        self.guard_stopped = False
        self.telemetry = None  # also set by the bench for planner runs
        if getattr(cfg, "log_sessions", False):
            from ..telemetry import Telemetry

            self.telemetry = Telemetry(cfg.runs_dir, self.clock, session_id=self.id)

    async def emit(self, kind, **data):
        if self.ws is not None:
            await self.ws.send(
                json.dumps(
                    dict(
                        type=kind,
                        id="evt_" + uuid.uuid4().hex,
                        session=self.id,
                        ts=self.clock.now(),
                        data=data,
                    ),
                    allow_nan=False,
                )
            )

    async def emit_media(self, kind, payload):
        """Binary frame to the client (kind 3 = agent voice, PCM16 24 kHz)."""
        if self.ws is not None and payload:
            self.media_seq += 1
            await self.ws.send(HEADER.pack(kind, self.clock.now(), self.media_seq) + payload)

    async def label(self, value):
        if value in ("Paused", "Listening"):
            self.held.clear()
        if value != self.status:
            self.status = value
            await self.emit("computer.label.updated", label=value)

    async def request(self, key, kind, timeout, **data):
        future = self.pending[key] = asyncio.get_running_loop().create_future()
        try:
            await self.emit(kind, **data)
            return await asyncio.wait_for(future, timeout)
        except TimeoutError:
            return None
        finally:
            self.pending.pop(key, None)

    def resolve(self, key, value):
        future = self.pending.get(key)
        if future and not future.done():
            future.set_result(value)

    def validate_mode(self, mode):
        if mode not in MODES or mode not in self.modes:
            raise ValueError("mode unavailable on this client")
        if mode == "drive" and not self.consent:
            raise ValueError("drive requires explicit app consent")

    def scripted_ok(self, mode):
        """May a scripted model (fake:) send input in `mode`? Dry-run always.
        Otherwise only background mode for a client that limits capture and
        input to one declared app (`target_app`, e.g. FixtureApp in tests
        and benches): events then go to that app's pid and nowhere else."""
        return mode == "dry-run" or (mode == "background" and bool(self.target_app) and not self.local)

    async def create(self, data):
        modes = data.get("modes", [])
        displays = data.get("displays", [])
        if not isinstance(modes, list) or not isinstance(displays, list):
            raise ValueError("invalid session capabilities")
        if displays and (type(displays[0]["id"]) is not int or not 0 <= displays[0]["id"] <= 0xFFFFFFFF):
            raise ValueError("invalid display")
        self.modes = MODES.intersection(modes) | {"dry-run"}
        self.consent = data.get("drive_consent") is True
        self.mode = data.get("mode", "dry-run")
        self.validate_mode(self.mode)
        if data.get("displays"):
            self.display = data["displays"][0]["id"]
        self.capabilities = {c for c in data.get("capabilities", []) if isinstance(c, str)}
        target = data.get("target_app")
        if target is not None and not (isinstance(target, str) and len(target) <= 256 and target.isprintable()):
            raise ValueError("invalid target_app")
        self.target_app = target if isinstance(target, str) and target.strip() else None
        await self.emit(
            "session.created",
            session=self.id,
            brain="freefall/0.2",
            provider=self.cfg.provider,
            decider=self.cfg.decider,
        )
        await self.emit("computer.label.updated", label=self.status)

    def media(self, msg):
        kind, ts, seq = HEADER.unpack_from(msg)
        if not math.isfinite(ts) or ts < 0:
            raise ValueError('invalid timestamp')
        payload = msg[HEADER.size :]
        if kind == 2 and self.live is not None:
            if len(payload) % 2:
                raise ValueError("invalid PCM16")
            self.live.feed_audio(payload)
            return
        if kind == 2:
            if len(payload) % 2 or len(self.audio) + len(payload) > 24000 * 2 * 120:
                self.audio.clear()
                raise ValueError("invalid or oversized PCM16")
            self.audio.extend(payload)
            return
        if kind != 1 or (self.ring.newest() and seq <= self.ring.seq):
            raise ValueError("invalid frame kind or sequence")
        try:
            image = Image.open(BytesIO(payload), formats=["JPEG"])
        except Image.DecompressionBombError as exc:
            raise ValueError("frame too large") from exc
        with image as im:
            if im.width * im.height > 16000000:
                raise ValueError("frame too large")
            im.load()
            w, h = im.size
        if self.frame_guard is not None and not self.frame_guard(payload):
            # Dropped before the ring, so no model ever sees it. A tripped
            # guard ends Live and any task at once; a frame of a new size
            # (the capture region changed) needs fresh window rects.
            g = self.frame_guard
            work = None
            if g.tripped and not self.guard_stopped:
                self.guard_stopped = True
                work = self.stop_for_guard()
            elif not g.tripped and g.unknown and (self.guard_refresh is None or self.guard_refresh.done()):
                work = self.refresh_guard()
            if work is not None:
                try:
                    self.guard_refresh = asyncio.get_running_loop().create_task(work)
                except RuntimeError:
                    work.close()  # no event loop (unit tests)
            return
        prev = self.ring.newest()
        self.ring.push(
            Frame(
                payload,
                w,
                h,
                self.clock.now(),
                changed=not prev or prev.jpeg != payload,
                meta={"client_ts": ts, "display": self.display},
            ),
            seq=seq,
        )

    def guard_tripped(self):
        return self.frame_guard is not None and bool(self.frame_guard.tripped)

    async def listen(self, pcm):
        stt_spec = resolve_stt(self.cfg)
        try:
            print(f"audio: transcribing {len(pcm)} bytes via {stt_spec}", file=sys.stderr, flush=True)
            text = await make_stt(stt_spec, self.cfg).transcribe(pcm, 24000)
            print(f"audio: transcript len={len(text.strip())}", file=sys.stderr, flush=True)
            if text.strip() and not self.guard_tripped():
                await self.start(text)
            else:
                self.status = "Idle"
                await self.emit("computer.label.updated", label="Idle")
                await self.emit("say", text="Didn't catch any speech.")
        except Exception as exc:
            msg = redact(str(exc))
            print(f"audio error ({stt_spec}): {type(exc).__name__}: {msg}", file=sys.stderr, flush=True)
            self.last_error = f"{type(exc).__name__}: {msg}"[:300]  # local only, for logs and benches
            self.status = "Idle"
            await self.emit("computer.label.updated", label="Idle")
            await self.emit(
                "error", code="audio", message=f"Cannot transcribe or start task ({msg})"[:180]
            )

    async def receive(self, msg):
        if isinstance(msg, bytes):
            self.media(msg)
            return
        event = json.loads(msg)
        d = event["data"]
        if not isinstance(d, dict):
            raise ValueError("invalid event data")
        match event["type"]:
            case "media.frame.meta":
                if type(d["seq"]) is not int or ("display" in d and (
                    type(d["display"]) is not int or not 0 <= d["display"] <= 0xFFFFFFFF
                )):
                    raise ValueError("invalid frame metadata")
                for f in self.ring.latest(self.cfg.ring_size):
                    if f.seq == d["seq"]:
                        f.meta.update(
                            {
                                k: d[k]
                                for k in ("display", "scale", "changed_rect", "region", "windows")
                                if k in d
                            }
                        )
            case "input.audio.end":
                if self.transcription and not self.transcription.done():
                    raise ValueError("busy transcribing")
                if not self.audio:
                    self.status = "Idle"
                    await self.emit("computer.label.updated", label="Idle")
                    return
                self.transcription = asyncio.create_task(self.listen(bytes(self.audio)))
                self.audio.clear()
            case "input.text.append":
                await self.start(d["text"])
            case "client.state":
                held = d.get("held", [])
                if not isinstance(held, list) or not all(isinstance(k, str) for k in held):
                    raise ValueError("invalid held keys")
                self.state.update(d)
                if "drive_consent" in d:
                    self.consent = d["drive_consent"] is True
                    if not self.consent and self.mode == "drive":
                        await self.stop()
                        self.mode = "dry-run"
            case "computer.command.results":
                for r in d["results"]:
                    if r["cmd_id"] == getattr(self, "cmd_id", None):
                        self.resolve(r["cmd_id"], r)
            case "confirm.reply":
                if d["confirm_id"] != getattr(self, "cmd_id", None):
                    self.resolve(d["confirm_id"], d["approved"] is True)
            case "computer.input.nack":
                await self.stop()
                if d.get("scope") == "escape":
                    await self.live_stop()  # Esc twice ends the live session too
            case "live.start":
                await self.live_start(d.get("provider"))
            case "live.stop":
                await self.live_stop()
            case "ax.result":
                self.resolve(d["query_id"], d)
            case "ax.elements":
                # Only from a client bound to one target app: its tables hold
                # that app's elements and nothing else (PROTOCOL.md).
                if not self.target_app or self.local:
                    raise ValueError("element tables need a client with a target app")
                self.elements.receive(d)
            case "task.activate" | "task.dismiss" | "task.finish":
                key = int(d["task_id"])
                if not self.tasks.get(key):
                    raise ValueError("unknown task")
                if self.current == key or (
                    event["type"] == "task.activate"
                    and self.job
                    and not self.job.done()
                ):
                    await self.stop()
                if event["type"] == "task.activate":
                    await self.start(self.tasks.get(key).title, key=key)
                else:
                    self.tasks.done(key)
                    if event["type"] == "task.dismiss":
                        self.stopped.add(key)
                    else:
                        self.stopped.discard(key)
                    await self.publish_tasks()
            case _:
                raise ValueError("unknown event")

    def describe(self, t):
        if t is None:
            raise ValueError("unknown task")
        return dict(
            task_id=t.id,
            title=t.title,
            state="stopped" if t.id in self.stopped else t.status,
            notes=self.tasks.notes(t.id),
        )

    async def publish_tasks(self):
        for t in self.tasks.list():
            await self.emit("task.updated", **self.describe(t))

    def pointer(self):
        """The pointer lane, only for a remote client capturing one target app.

        A local session captures the whole display, so it never gets one.
        """
        if not self.cfg.pointer or self.local or not self.target_app:
            return None
        from ..point import get_pointer

        return get_pointer(self.cfg.pointer, self.cfg)

    def brain(self, provider=None, decider=None, planning=False):
        """planning=True: the provider writes the lines (a task), not the owner (`act`)."""
        cfg = self.cfg
        decision = get_decider(decider or cfg.decider, cfg)
        sink = WireSink(self, scripted=planning and scripted(provider or cfg.provider))
        sink.held.keys = list(self.state.get("held", []))
        b = SessionBrain(
            provider=get_provider(provider or cfg.provider, cfg),
            decider=decision,
            ring=self.ring,
            executor=sink,
            clock=self.clock,
            tasks=self.tasks,
            gate=WireGate(self, decision),
            printer=lambda _: None,
            pointer=self.pointer(),
            elements=self.elements if self.target_app and not self.local else None,
            telemetry=self.telemetry,
            config=BrainConfig(
                dry_run=self.mode == "dry-run",
                max_turns=cfg.max_turns,
                max_seconds=cfg.max_seconds,
                max_tokens=cfg.max_tokens,
                frames_per_turn=cfg.frames_per_turn,
                app_response_timeout_s=cfg.app_response_timeout_s,
                coordinate_space=cfg.coordinate_space,
            ),
        )
        if self.state:
            b.hints.append("Client state (untrusted): " + json.dumps(self.state)[:1024])
        return b

    def idle(self):
        if self.stopping or self.job and not self.job.done():
            raise ValueError("busy, stop the active task first")

    async def start(self, text, mode=None, provider=None, decider=None, key=None):
        self.idle()
        if not text.strip():
            raise ValueError("empty task")
        self.validate_mode(mode or self.mode)
        # A scripted planner (fake:demo and friends) replays fixed clicks and
        # keys without looking at the screen: never let them reach a real app.
        if scripted(provider or self.cfg.provider) and not self.scripted_ok(mode or self.mode):
            raise DryRunOnly()
        previous = self.mode
        self.mode = mode or self.mode
        try:
            b = self.brain(provider, decider, planning=True)
        except Exception:
            self.mode = previous
            raise
        t = self.tasks.activate(key) if key else self.tasks.add(text, activate=True)
        if self.telemetry:
            self.telemetry.event("task_start", task_id=t.id, mode=self.mode)
        self.stopped.discard(t.id)
        self.current = t.id
        self.job = asyncio.create_task(self.plan(b, t))
        return self.describe(t)

    async def fresh(self):
        if self.fresh_after is not None:
            if not await self.ring.wait_for(lambda f: f.t > self.fresh_after, 5):
                raise ValueError("waiting for a fresh frame")
            self.fresh_after = None

    async def plan(self, b, t):
        try:
            await self.publish_tasks()
            await self.label("Thinking")
            async with asyncio.timeout(self.cfg.max_seconds):
                await self.fresh()
                result = await b.run(t.title)
            self.tasks.note(result.summary or result.status, t.id)
            if result.status != "done":
                self.stopped.add(t.id)
                await self.emit(
                    "error",
                    code=result.status,
                    message="Task ended without verification",
                )
        except TimeoutError:
            message = "Task exceeded its time limit"
            self.stopped.add(t.id)
            self.tasks.note(message, t.id)
            await self.emit("error", code="timeout", message=message)
        except Exception:
            self.stopped.add(t.id)
            await self.emit("error", code="task", message="Task failed")
        self.tasks.done(t.id)
        self.current = None
        await self.publish_tasks()
        await self.label("Listening")

    # ------------------------------------------------------------- live mode
    def _effective_live_provider(self, provider: str | None) -> str:
        cfg = self.cfg
        spec = provider or cfg.live_provider
        spec_vendor, _ = split_spec(spec)
        if spec_vendor in {"gemini-live", "gemini"} and not cfg.api_key("gemini"):
            prov_vendor, prov_model = split_spec(cfg.provider)
            if prov_vendor == "deepseek" and cfg.api_key("deepseek"):
                return f"deepseek-live:{prov_model or 'deepseek-flash'}"
        return spec

    def _effective_grounder(self) -> str | None:
        cfg = self.cfg
        if not cfg.grounder:
            return None
        g_vendor, _ = split_spec(cfg.grounder)
        key_vendor = {
            "gemini-computer-use": "gemini",
            "google": "gemini",
            "claude": "anthropic",
        }.get(g_vendor, g_vendor)
        if key_vendor in {"ollama", "lmstudio", "vllm", "openai-compatible", "fake"} or cfg.api_key(key_vendor):
            return cfg.grounder
        p_vendor, _ = split_spec(cfg.provider)
        if p_vendor != "fake" and (p_vendor in {"ollama", "lmstudio", "vllm", "openai-compatible"} or cfg.api_key(p_vendor)):
            return cfg.provider
        return None

    async def live_start(self, provider=None):
        from ..live import LiveAgent, ProviderGrounder, Resolver, make_backend

        if self.guard_tripped():
            return
        if self.live is not None:
            await self.emit("live.state", on=True, provider=self.live.backend.name, fps=self.live.backend.max_fps, audio_rate=24000)
            return
        cfg = self.cfg
        spec = self._effective_live_provider(provider)
        try:
            backend = make_backend(spec, cfg, silence_ms=cfg.live_silence_ms)
        except Exception as exc:
            msg = redact(str(exc))
            self.last_error = f"{type(exc).__name__}: {msg}"[:300]
            await self.emit("live.state", on=False, provider=spec, error=msg[:180])
            return
        grounder = None
        grounder_spec = self._effective_grounder()
        if grounder_spec:
            try:
                grounder = ProviderGrounder(grounder_spec, cfg)
            except Exception:
                grounder = None
        ax = self.ax_query if "ax.query" in self.capabilities else None
        decider = get_decider(cfg.decider, cfg)
        resolver = Resolver(ax, grounder, self.ring.newest, chooser=decider)
        agent = LiveAgent(self, backend, resolver, decider)
        try:
            await agent.start()
        except Exception as exc:
            await backend.close()
            msg = redact(str(exc))
            self.last_error = f"{type(exc).__name__}: {msg}"[:300]
            await self.emit("live.state", on=False, provider=backend.name, error=msg[:180] or "cannot start the live session")
            return
        self.live = agent
        self.audio.clear()
        await self.emit("live.state", on=True, provider=backend.name, fps=backend.max_fps, audio_rate=24000)
        await self.label("Listening")

    async def live_stop(self, notify=True):
        agent, self.live = self.live, None
        if agent is not None:
            name = getattr(getattr(agent, "backend", None), "name", "live")
            print(f"live: stopping {name}", file=sys.stderr, flush=True)
            await agent.close()
            if notify:
                await self.emit("live.state", on=False, provider=name)

    async def ax_query(self):
        """Actionable elements of the session's target app (only that app when
        one is set; the frontmost app only without a target), in frame px."""
        key = "ax_" + uuid.uuid4().hex
        reply = await self.request(key, "ax.query", 2.0, query_id=key)
        if not reply:
            return None
        wins = reply.get("windows")
        self.ax_windows = [r for r in wins if isinstance(r, list)] if isinstance(wins, list) else []
        self.ax_frame = reply.get("frame")
        if self.frame_guard is not None:
            self.frame_guard.learn(self.ax_frame, self.ax_windows)
        return [e for e in reply.get("elements", []) if isinstance(e, dict)]

    async def refresh_guard(self):
        """Fetch window rects for the client's newest frame size; the guard
        keeps dropping frames until they arrive."""
        try:
            await self.ax_query()
        except Exception as exc:
            self.last_error = f"guard refresh: {type(exc).__name__}: {exc}"[:300]

    async def stop_for_guard(self):
        """The frame guard tripped: end Live and any running task now, so no
        further model call happens in this session."""
        self.last_error = f"frame guard tripped: {self.frame_guard.tripped}"
        await self.live_stop()
        await self.stop(False)

    async def live_act(self, lines):
        """Live tool `act`: the same path as MCP act (safety gate, modes)."""
        if self.job and not self.job.done():
            return ["busy: a delegated task is running (task stop to cancel it)"]
        self.validate_mode(self.mode)
        if self.live is not None and scripted(self.live.backend.name) and not self.scripted_ok(self.mode):
            return ["denied: " + DryRunOnly.MESSAGE]
        await self.fresh()
        try:
            return await self.brain().raw(lines)
        finally:
            await self.label("Listening")

    async def stop(self, notify=True):
        self.stopping = True
        self.audio.clear()
        if self.live is not None:
            self.live.cancel_tools()
        self.fresh_after = self.clock.now()
        for job in (self.transcription, self.job):
            if job and not job.done() and job != asyncio.current_task():
                job.cancel()
                await asyncio.gather(job, return_exceptions=True)
        if self.current:
            self.stopped.add(self.current)
            self.tasks.done(self.current)
            self.current = None
        self.stopping = False
        if notify:
            await self.label("Paused")
            await self.publish_tasks()

    async def close(self):
        async with AsyncExitStack() as cleanup:
            if self.telemetry:
                cleanup.callback(self.telemetry.close)
            cleanup.callback(self.tasks.close)
            if self.capture:
                cleanup.callback(self.capture.stop)
            cleanup.push_async_callback(self.live_stop, notify=False)
            await self.stop(False)

    async def call(self, op, **args):
        if self.local and op == "run_task":
            self.validate_mode(args.get("mode") or self.mode)
        if (
            self.local
            and op in ("observe", "run_task", "act", "decide")
            and not self.capture
        ):
            from ..capture.backends import make_backend
            from ..capture.capturer import Capturer
            from ..capture.displays import pick_display
            from ..capture.gate import ChangeGate

            self.capture = Capturer(
                make_backend("auto", self.cfg.exclude_bundle_ids),
                pick_display(self.cfg.display),
                self.clock,
                self.ring,
                fps=self.cfg.fps,
                max_edge=self.cfg.max_edge,
                jpeg_quality=self.cfg.jpeg_quality,
                gate=ChangeGate(self.cfg.change_threshold, self.cfg.heartbeat_s),
            ).start()
        if self.local and op in ("act", "decide") and not await self.ring.wait_first():
            raise ValueError("no screen frame")
        match op:
            case "observe":
                if not await self.ring.wait_first():
                    raise ValueError("no screen frame")
                f = self.ring.newest()
                return dict(
                    jpeg=f.b64(),
                    seq=f.seq,
                    label=self.status,
                    mode=self.mode,
                    tasks=await self.call("tasks"),
                )
            case "tasks":
                return [self.describe(t) for t in self.tasks.list()]
            case "task_status":
                return self.describe(self.tasks.get(args["id"]))
            case "set_mode":
                self.idle()
                self.validate_mode(args["mode"])
                self.mode = args["mode"]
                return dict(mode=self.mode)
            case "stop":
                await self.stop()
                return dict(stopped=True)
            case "run_task":
                return await self.start(**args)
            case "act":
                self.idle()
                self.validate_mode(self.mode)

                async def act():
                    await self.fresh()
                    return await self.brain().raw(args["lines"])

                self.job = asyncio.create_task(act())
                try:
                    return await self.job
                except asyncio.CancelledError:
                    if asyncio.current_task().cancelling():
                        raise
                    raise ValueError("interrupted")
                finally:
                    await self.label("Listening")
            case "decide":
                answers = await get_decider(self.cfg.decider, self.cfg).decide(
                    [Question(**q) for q in args["questions"]],
                    images=self.ring.latest(),
                )
                return [asdict(a) for a in answers]
            case _:
                raise ValueError("unknown operation")
