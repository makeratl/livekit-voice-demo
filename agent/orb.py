"""The Crystal Orb as an output device for agent state.

The Orb is a quartz sphere on an Arduino LED base. Its `led-daemon` owns the
serial/MQTT link and takes raw pattern commands over HTTP (`POST /command`).
This bridge maps AgentSession state to light:

    listening -> the current mood (default: slow teal breath)
    thinking  -> CRYSTAL (shifting hues inside the quartz)
    speaking  -> fast warm breath
    tool call -> one violet pulse, then whatever the tool set

Commands go through a latest-wins queue: if the agent flips states faster than
the daemon answers, stale states are dropped instead of replayed late.
"""

from __future__ import annotations

import asyncio
import logging

import httpx

log = logging.getLogger("orb")

# Moods the LLM may choose, as led-daemon pattern commands (see arduino-led-mcp shared.ts).
MOODS: dict[str, str] = {
    "calm": "BREATH #2a7a9c 2600",
    "ocean": "WATER 1400",
    "storm": "STORM 1500",
    "fire": "FIRE 60",
    "lava": "LAVA 80",
    "neon": "NEON 100",
    "celebrate": "RAINBOW 12",
    "night": "BREATH #0d1b2a 6000",
    "heartbeat": "HEARTBEAT #e01030 1000",
    "focus": "SOLID #f5e6c8",
}

THINKING = "CRYSTAL"
SPEAKING = "BREATH #ffc56b 650"
TOOL_PULSE = "NOTIFY #7a4cff 1"
IDLE = "BREATH #2a7a9c 2600"


class Orb:
    def __init__(self, base_url: str = "http://localhost:7855", device: str = "crystal", enabled: bool = True):
        self._url = base_url.rstrip("/")
        self._device = device
        self.enabled = enabled
        self.mood = "calm"
        self._client = httpx.AsyncClient(timeout=2.0)
        self._pending: str | None = None
        self._wake = asyncio.Event()
        self._task: asyncio.Task | None = None

    async def start(self) -> None:
        if not self.enabled:
            return
        try:
            r = await self._client.get(f"{self._url}/health")
            ok = r.json().get("connected")
            log.info("orb daemon %s (device %s connected=%s)", self._url, self._device, ok)
        except httpx.HTTPError as e:
            log.warning("orb daemon unreachable at %s (%s); running without the Orb", self._url, e)
            self.enabled = False
            return
        self._task = asyncio.create_task(self._pump(), name="orb-pump")

    # --- state hooks -----------------------------------------------------------
    def on_state(self, state: str) -> None:
        if state == "thinking":
            self._queue(THINKING)
        elif state == "speaking":
            self._queue(SPEAKING)
        elif state in ("listening", "idle"):
            self._queue(MOODS[self.mood])

    async def tool_pulse(self) -> None:
        await self._send(TOOL_PULSE)

    async def set_mood(self, mood: str) -> None:
        self.mood = mood
        await self._send(MOODS[mood])

    async def close(self) -> None:
        if self._task:
            self._task.cancel()
        if self.enabled:
            await self._send(IDLE)
        await self._client.aclose()

    # --- plumbing --------------------------------------------------------------
    def _queue(self, cmd: str) -> None:
        if not self.enabled:
            return
        self._pending = cmd
        self._wake.set()

    async def _pump(self) -> None:
        last = None
        while True:
            await self._wake.wait()
            self._wake.clear()
            cmd, self._pending = self._pending, None
            if cmd and cmd != last:
                await self._send(cmd)
                last = cmd

    async def _send(self, cmd: str) -> None:
        if not self.enabled:
            return
        try:
            await self._client.post(f"{self._url}/command", json={"cmd": cmd, "device": self._device})
        except httpx.HTTPError as e:
            log.warning("orb command %r failed: %s", cmd, e)
