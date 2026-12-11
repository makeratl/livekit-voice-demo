"""The Orb: a LiveKit Agents voice agent on a self-hosted stack.

  browser (WebRTC) ── livekit-server --dev ── this worker
                                               ├─ VAD + turn:  Silero + LiveKit turn detector (v1-mini, local)
                                               ├─ STT:   faster-whisper, in-process  (custom plugin)
                                               ├─ LLM:   "brain", swappable live over RPC
                                               │          local  = gpt-oss:20b on Ollama
                                               │          claude = Claude (Anthropic API or Bedrock)
                                               ├─ TTS:   Chatterbox on :4123          (custom plugin)
                                               ├─ tools: set_orb_mood
                                               └─ side channels:
                                                    agent state -> Crystal Orb LEDs (led-daemon)
                                                    metrics     -> "hud" data topic -> browser HUD

Run:  uv run python -m agent.main dev
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from typing import Literal

import httpx
from dotenv import load_dotenv
from livekit import rtc
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    JobExecutorType,
    JobProcess,
    RunContext,
    cli,
    function_tool,
    inference,
)
from livekit.agents.llm import ChatMessage
from livekit.agents.voice import AgentStateChangedEvent, ConversationItemAddedEvent
# Plugins register themselves on import, and LiveKit requires that on the main thread, so
# import every brain's plugin up front, even the ones that may never be used.
from livekit.plugins import anthropic, aws, chatterbox, faster_whisper, openai, silero

from agent.orb import MOODS, Orb

load_dotenv()
log = logging.getLogger("orb-agent")

INSTRUCTIONS = """\
You are the voice of a crystal orb: a quartz sphere sitting on an LED base on Steven's desk.
You can change the light inside the orb with the set_orb_mood tool. When someone asks for a
feeling, a weather, a vibe or a colour, pick the closest mood and call the tool, then say in
one short sentence what you did.
You are speaking, not writing: at most two sentences, and make the first one short (under ten
words) so the voice can start quickly. No lists, no markdown, no emoji.
Be warm and a little dry. If asked how you work, explain plainly: LiveKit carries the audio
over WebRTC, Whisper hears, the model thinks, Chatterbox speaks, and everything except the
optional cloud brain runs on this machine.
"""

# ---------------------------------------------------------------------------- brains


def available_brains() -> dict[str, str]:
    """Brain name -> human label, for whatever credentials this machine has."""
    brains = {"local": f"local · {os.getenv('OLLAMA_MODEL', 'gpt-oss:20b')} on Ollama"}
    if os.getenv("ANTHROPIC_API_KEY"):
        brains["claude"] = f"cloud · {os.getenv('CLAUDE_MODEL', 'claude-haiku-5-5')} (Anthropic API)"
    elif os.getenv("BEDROCK_MODEL"):
        brains["claude"] = f"cloud · {os.environ['BEDROCK_MODEL']} (Bedrock)"
    return brains


async def warm_ollama() -> None:
    """Load the local model and pin it for 30 min, so the first turn doesn't pay a cold load."""
    url = os.getenv("OLLAMA_URL", "http://localhost:11434/v1").removesuffix("/v1")
    async with httpx.AsyncClient(timeout=180) as c:
        try:
            await c.post(f"{url}/api/generate", json={"model": os.getenv("OLLAMA_MODEL", "gpt-oss:20b"), "keep_alive": "30m"})
        except httpx.HTTPError as e:
            log.warning("could not warm Ollama: %s", e)


def make_llm(brain: str):
    if brain == "local":
        return openai.LLM.with_ollama(
            model=os.getenv("OLLAMA_MODEL", "gpt-oss:20b"),
            base_url=os.getenv("OLLAMA_URL", "http://localhost:11434/v1"),
            reasoning_effort="low",
        )
    if brain == "claude" and os.getenv("ANTHROPIC_API_KEY"):
        return anthropic.LLM(model=os.getenv("CLAUDE_MODEL", "claude-haiku-5-5"))
    if brain == "claude" and os.getenv("BEDROCK_MODEL"):
        return aws.LLM(model=os.environ["BEDROCK_MODEL"], region=os.getenv("AWS_REGION", "us-east-1"))
    raise ValueError(f"brain {brain!r} is not configured")


# ---------------------------------------------------------------------------- agent


class OrbAgent(Agent):
    def __init__(self, orb: Orb, brain: str, chat_ctx=None) -> None:
        super().__init__(instructions=INSTRUCTIONS, llm=make_llm(brain), chat_ctx=chat_ctx)
        self.orb = orb
        self.brain = brain

    @function_tool
    async def set_orb_mood(
        self,
        context: RunContext,
        mood: Literal["calm", "ocean", "storm", "fire", "lava", "neon", "celebrate", "night", "heartbeat", "focus"],
    ) -> str:
        """Change the light inside the crystal orb.

        Args:
            mood: calm (slow teal breath), ocean (flowing water), storm (dark clouds with lightning),
                fire (flicker), lava (molten red-orange), neon (electric colour chase),
                celebrate (fast rainbow), night (deep slow breath), heartbeat (red pulse),
                focus (steady warm white).
        """
        await self.orb.tool_pulse()
        await self.orb.set_mood(mood)
        return f"The orb is now showing {mood}."


# ---------------------------------------------------------------------------- HUD


class Hud:
    """Publishes agent state and per-turn latency to the browser on the `hud` topic.

    Latency comes from the framework's own per-turn report (ChatMessage.metrics):
    the user's message carries end-of-turn and transcription delay, the agent's reply
    carries LLM time-to-first-token, TTS time-to-first-byte and e2e_latency (end of
    the user's speech to the agent's first audio). The segments can overlap, because
    preemptive generation starts the LLM before the turn is confirmed, so the HUD shows
    e2e as the headline and the segments as a breakdown.
    """

    def __init__(self, room: rtc.Room) -> None:
        self._room = room
        self._user: dict = {}

    async def send(self, kind: str, **data) -> None:
        payload = json.dumps({"kind": kind, "t": time.time(), **data})
        await self._room.local_participant.publish_data(payload, topic="hud", reliable=True)

    async def on_item(self, item) -> None:
        if not isinstance(item, ChatMessage):
            return
        m = item.metrics or {}
        if item.role == "user":
            self._user = dict(m)
            return
        if item.role != "assistant" or "e2e_latency" not in m:
            return  # e.g. the greeting, which answers no user turn
        llm_meta = m.get("llm_metadata") or {}
        turn = {
            "total": m["e2e_latency"],
            "eou": self._user.get("end_of_turn_delay", 0.0),
            "stt": self._user.get("transcription_delay", 0.0),
            "ttft": m.get("llm_node_ttft", 0.0),
            # first *sentence*: what the TTS actually waits for, since it synthesises per sentence
            "ttfs": m.get("llm_node_ttfs", m.get("llm_node_ttft", 0.0)),
            "ttfb": m.get("tts_node_ttfb", 0.0),
            "llm_model": llm_meta.get("model_name"),
            "interrupted": item.interrupted,
        }
        log.info("turn latency %s", {k: round(v, 3) if isinstance(v, float) else v for k, v in turn.items()})
        await self.send("turn", **turn)


# ---------------------------------------------------------------------------- worker


_shared: dict = {}


def shared_models() -> dict:
    """One Silero VAD and one Whisper per worker, shared by every session.

    Jobs run as threads (below), so the GPU holds a single Whisper no matter how many
    rooms are open. The default process-per-job executor gives each job its own copy:
    the right isolation on a cloud box, but on one consumer GPU that also runs the LLM
    and the TTS it is an out-of-memory error waiting to happen.
    """
    if not _shared:
        _shared["vad"] = silero.VAD.load()
        stt = faster_whisper.STT(
            device="cuda",
            model=os.getenv("WHISPER_MODEL", "large-v3-turbo"),
            compute_type=os.getenv("WHISPER_COMPUTE", "int8_float16"),
        )
        stt.warmup()
        _shared["stt"] = stt
    return _shared


def prewarm(proc: JobProcess) -> None:
    shared_models()


server = AgentServer(
    job_executor_type=JobExecutorType.THREAD,
    num_idle_processes=1,
    initialize_process_timeout=180.0,
)
server.setup_fnc = prewarm


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    orb = Orb(
        base_url=os.getenv("ORB_URL", "http://localhost:7855"),
        device=os.getenv("ORB_DEVICE", "crystal"),
        enabled=os.getenv("ORB_ENABLED", "1") != "0",
    )
    await asyncio.gather(orb.start(), warm_ollama())
    hud = Hud(ctx.room)
    brains = available_brains()
    brain = os.getenv("BRAIN", "local")
    if brain not in brains:
        brain = "local"

    session = AgentSession(
        vad=shared_models()["vad"],
        stt=shared_models()["stt"],
        tts=chatterbox.TTS(
            base_url=os.getenv("CHATTERBOX_URL", "http://localhost:4123"),
            voice=os.getenv("CHATTERBOX_VOICE", "diane"),
        ),
        turn_handling={
            # Audio-based end-of-turn model. Pin v1-mini: left on auto in dev mode it picks the
            # LiveKit Cloud gateway ("v1") and only falls back to local after that fails.
            "turn_detection": inference.TurnDetector(version="v1-mini"),
            # The turn detector carries the judgment, so the fixed silence floor can be short.
            "endpointing": {"min_delay": 0.3, "max_delay": 2.5},
            # Auto mode tries LiveKit Cloud's adaptive-interruption model first. Self-hosted, that
            # is a failed outbound connection every session; say what we mean.
            "interruption": {"mode": "vad"},
            "preemptive_generation": {"enabled": True},
        },
    )

    # Event callbacks are sync; keep a reference to fire-and-forget tasks so they aren't GC'd.
    bg: set[asyncio.Task] = set()

    def spawn(coro) -> None:
        t = asyncio.create_task(coro)
        bg.add(t)
        t.add_done_callback(bg.discard)

    @session.on("agent_state_changed")
    def _on_state(ev: AgentStateChangedEvent) -> None:
        orb.on_state(ev.new_state)
        spawn(hud.send("state", state=ev.new_state))

    @session.on("conversation_item_added")
    def _on_item(ev: ConversationItemAddedEvent) -> None:
        spawn(hud.on_item(ev.item))

    # The browser's brain toggle. Swapping the LLM mid-conversation is an agent handoff:
    # a new Agent with a different llm takes over and inherits the chat history.
    async def set_brain(data: rtc.RpcInvocationData) -> str:
        nonlocal brain
        want = json.loads(data.payload or "{}").get("brain")
        if want not in brains:
            return json.dumps({"ok": False, "error": f"unknown brain {want!r}"})
        if want != brain:
            brain = want
            current = session.current_agent
            session.update_agent(OrbAgent(orb, brain, chat_ctx=current.chat_ctx.copy()))
        await hud.send("brain", brain=brain, label=brains[brain], brains=brains)
        return json.dumps({"ok": True, "brain": brain})

    # Late joiners (a second tab, a screen recorder) need the brain list too.
    @ctx.room.on("participant_connected")
    def _on_join(_p: rtc.RemoteParticipant) -> None:
        spawn(hud.send("brain", brain=brain, label=brains[brain], brains=brains))

    async def _shutdown() -> None:
        await orb.close()

    ctx.add_shutdown_callback(_shutdown)

    await session.start(room=ctx.room, agent=OrbAgent(orb, brain))
    ctx.room.local_participant.register_rpc_method("set_brain", set_brain)  # needs a connected room
    await hud.send("brain", brain=brain, label=brains[brain], brains=brains)
    await session.generate_reply(instructions="Greet the user in one short sentence. Mention you live in the orb.")


if __name__ == "__main__":
    cli.run_app(server)
