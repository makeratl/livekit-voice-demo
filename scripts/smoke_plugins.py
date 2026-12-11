"""Loopback smoke test: Chatterbox TTS plugin -> audio frames -> Whisper STT plugin."""
import asyncio, sys, time
sys.path.insert(0, ".")
from livekit.agents import APIConnectOptions
from livekit.plugins import chatterbox, faster_whisper

TEXT = "The crystal orb is listening. Tell me what kind of weather you want."

async def main():
    tts = chatterbox.TTS(voice=sys.argv[1] if len(sys.argv) > 1 else "diane")
    t0 = time.perf_counter(); first = None; frames = []
    async for ev in tts.synthesize(TEXT):
        if first is None: first = time.perf_counter() - t0
        frames.append(ev.frame)
    total = time.perf_counter() - t0
    dur = sum(f.samples_per_channel for f in frames) / frames[0].sample_rate
    print(f"TTS: first audio {first*1000:.0f} ms, total {total*1000:.0f} ms, {dur:.2f}s of audio @ {frames[0].sample_rate} Hz")
    stt = faster_whisper.STT(device="cuda"); stt.warmup()
    t0 = time.perf_counter()
    ev = await stt._recognize_impl(frames, conn_options=APIConnectOptions())
    print(f"STT: {(time.perf_counter()-t0)*1000:.0f} ms -> {ev.alternatives[0].text!r}")
    await tts.aclose()

asyncio.run(main())
