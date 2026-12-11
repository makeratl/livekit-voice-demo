"""Headless end-to-end test: a fake caller joins a fresh room over WebRTC, speaks
scripted lines (synthesised by Chatterbox in a different voice), and prints what
comes back: transcripts, agent states, and the HUD's per-turn latency.

    uv run python scripts/sim_caller.py
    uv run python scripts/sim_caller.py --brain claude "Make it feel like a thunderstorm."

Exits non-zero if any turn gets no reply.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import secrets
import struct
import sys
import time

import httpx
import numpy as np
from dotenv import load_dotenv
from livekit import api, rtc

load_dotenv()
RATE = 48000
FRAME = RATE // 100  # 10 ms

DEFAULT_LINES = [
    "Hi. What are you, exactly?",
    "Make it feel like a thunderstorm in here.",
    "Okay, now something calm for the evening.",
]


async def synth(text: str, voice: str) -> np.ndarray:
    async with httpx.AsyncClient(timeout=60) as c:
        r = await c.post("http://localhost:4123/v1/audio/speech", json={"input": text, "voice": voice})
        r.raise_for_status()
    raw = r.content
    i = raw.find(b"data")
    sr = struct.unpack("<I", raw[24:28])[0]
    pcm = np.frombuffer(raw[i + 8 :], dtype=np.int16)
    # resample to 48 kHz (linear is fine for a test signal)
    x = np.linspace(0, len(pcm) - 1, int(len(pcm) * RATE / sr))
    return np.interp(x, np.arange(len(pcm)), pcm).astype(np.int16)


async def play(src: rtc.AudioSource, pcm: np.ndarray | None, seconds: float = 0) -> None:
    if pcm is None:
        pcm = np.zeros(int(RATE * seconds), dtype=np.int16)
    for off in range(0, len(pcm), FRAME):
        chunk = pcm[off : off + FRAME]
        if len(chunk) < FRAME:
            chunk = np.pad(chunk, (0, FRAME - len(chunk)))
        await src.capture_frame(rtc.AudioFrame(chunk.tobytes(), RATE, 1, FRAME))


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("lines", nargs="*", default=DEFAULT_LINES)
    ap.add_argument("--voice", default="sam")
    ap.add_argument("--brain", default=None)
    ap.add_argument("--room", default=None, help="join this room (open http://localhost:8787/?room=NAME to watch)")
    ap.add_argument("--wait", type=float, default=0, help="seconds to wait after the greeting, e.g. for a watcher to join")
    args = ap.parse_args()

    clips = [await synth(t, args.voice) for t in args.lines]

    room_name = args.room or f"sim-{secrets.token_hex(3)}"
    token = (
        api.AccessToken(os.environ["LIVEKIT_API_KEY"], os.environ["LIVEKIT_API_SECRET"])
        .with_identity("sim-caller")
        .with_grants(api.VideoGrants(room_join=True, room=room_name))
        .to_jwt()
    )
    room = rtc.Room()
    t0 = time.perf_counter()
    turns: list[dict] = []
    agent_lines: list[str] = []
    state = {"v": "?"}
    replied = asyncio.Event()

    def stamp() -> str:
        return f"{time.perf_counter() - t0:6.2f}s"

    @room.on("data_received")
    def _data(pkt: rtc.DataPacket) -> None:
        if pkt.topic != "hud":
            return
        m = json.loads(pkt.data)
        if m["kind"] == "state":
            state["v"] = m["state"]
            print(f"{stamp()}  [state] {m['state']}")
        elif m["kind"] == "turn":
            turns.append(m)
            print(
                f"{stamp()}  [turn ] total {m['total'] * 1000:.0f} ms = eou {m['eou'] * 1000:.0f}"
                f" + llm-sentence {m['ttfs'] * 1000:.0f} (token {m['ttft'] * 1000:.0f}) + ttfb {m['ttfb'] * 1000:.0f}  ({m.get('llm_model')})"
            )
        elif m["kind"] == "brain":
            print(f"{stamp()}  [brain] {m['label']}")

    async def on_tx(reader: rtc.TextStreamReader, identity: str) -> None:
        text = await reader.read_all()
        who = "you" if identity == "sim-caller" else "orb"
        print(f"{stamp()}  [{who:5}] {text}")
        if who == "orb" and text.strip():
            agent_lines.append(text)
            replied.set()

    room.register_text_stream_handler("lk.transcription", lambda r, i: asyncio.create_task(on_tx(r, i)))

    await room.connect(os.environ["LIVEKIT_URL"], token)
    src = rtc.AudioSource(RATE, 1)
    track = rtc.LocalAudioTrack.create_audio_track("mic", src)
    await room.local_participant.publish_track(track, rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE))
    print(f"{stamp()}  joined {room_name}")

    # wait for the greeting to finish
    try:
        await asyncio.wait_for(replied.wait(), 60)
    except asyncio.TimeoutError:
        print("no greeting from agent", file=sys.stderr)
        return 1
    while state["v"] != "listening":
        await play(src, None, 0.2)
    if args.wait:
        print(f"{stamp()}  waiting {args.wait:.0f}s (open http://localhost:8787/?room={room_name})")
        await play(src, None, args.wait)

    if args.brain:
        agent_id = next(p.identity for p in room.remote_participants.values() if p.kind == rtc.ParticipantKind.PARTICIPANT_KIND_AGENT)
        print(await room.local_participant.perform_rpc(destination_identity=agent_id, method="set_brain", payload=json.dumps({"brain": args.brain})))

    failed = 0
    for text, clip in zip(args.lines, clips):
        replied.clear()
        await play(src, None, 0.5)
        print(f"{stamp()}  >> speaking: {text}")
        await play(src, clip)
        # keep sending silence (like a real mic) until the agent has answered and gone back to listening
        deadline = time.perf_counter() + 45
        while time.perf_counter() < deadline and not (replied.is_set() and state["v"] == "listening"):
            await play(src, None, 0.2)
        if not replied.is_set():
            print(f"!! no reply to: {text}")
            failed += 1

    await room.disconnect()
    if turns:
        tot = sorted(t["total"] for t in turns)
        print(f"\n{len(turns)} turns, voice-to-voice p50 {tot[len(tot) // 2] * 1000:.0f} ms, max {tot[-1] * 1000:.0f} ms")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
