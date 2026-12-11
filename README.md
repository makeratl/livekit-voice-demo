# The Orb: a LiveKit Agents voice agent on a self-hosted stack

A voice agent that lives in a physical object. You talk to it in the browser over WebRTC.
It answers in a cloned voice, and its state (listening, thinking, speaking, calling a tool)
drives the LEDs of the Crystal Orb, a quartz sphere on an Arduino LED base. Ask it for a
thunderstorm and the sphere fills with lightning.

Everything runs on one machine with one RTX 5090. There is no LiveKit Cloud account and no
cloud inference. A Claude "brain" is an optional toggle, switched live in the middle of a
conversation.

**What this is:** an exploration of LiveKit's voice-agent stack, not a product. I built it to
learn LiveKit Agents from the inside: write real plugins against its interfaces, run the
whole pipeline self-hosted, and measure where the latency actually goes. It works end to end
and is tested, but it isn't actively maintained. The two plugins it needed are published on
their own: [livekit-plugins-chatterbox](https://github.com/makeratl/livekit-plugins-chatterbox)
and [livekit-plugins-faster-whisper](https://github.com/makeratl/livekit-plugins-faster-whisper).

```
 browser ──WebRTC──▶ livekit-server --dev (Docker, :7880) ◀──▶ agent worker (Python, livekit-agents 1.9.2)
  │  mic in, agent audio out                                    ├─ VAD          Silero
  │  transcript   (lk.transcription text streams)               ├─ turn         LiveKit EnglishModel turn detector
  │  latency HUD  ("hud" data topic)                            ├─ STT          faster-whisper large-v3-turbo, in-process   ← custom plugin
  │  brain toggle (RPC "set_brain")                             ├─ LLM          gpt-oss:20b on Ollama (OpenAI-compatible)
  │                                                             │               or Claude (Anthropic API / Bedrock), swapped by agent handoff
  │                                                             ├─ TTS          Chatterbox on :4123, streaming PCM           ← custom plugin
  │                                                             ├─ tool         set_orb_mood(mood)
  │                                                             └─ agent state ─HTTP─▶ led-daemon :7855 ─MQTT/serial─▶ Crystal Orb
```

## What it demonstrates

| Area | Where it lives in the code |
|---|---|
| Building on LiveKit Agents | `AgentServer` / `AgentSession` / `Agent`, `@function_tool`, turn detection, preemptive generation, agent handoff (`session.update_agent`) used to swap the LLM mid-call |
| WebRTC end to end | Browser client on `livekit-client`, a self-hosted SFU, and a headless Python participant (`scripts/sim_caller.py`) that drives scripted calls for tests |
| Plugin internals | Two custom plugins, published as standalone packages: [`livekit-plugins-chatterbox`](https://github.com/makeratl/livekit-plugins-chatterbox) (a `ChunkedStream` that parses a streamed WAV header and pushes raw PCM to the `AudioEmitter`) and [`livekit-plugins-faster-whisper`](https://github.com/makeratl/livekit-plugins-faster-whisper) (batch `_recognize_impl`, wrapped by the framework's VAD `StreamAdapter`) |
| Self-hosting / data residency | On the local brain, nothing leaves the box. That was verified in the worker log: two framework defaults that reach for LiveKit Cloud are pinned off (see below) |
| Measuring it | A per-turn HUD fed by the framework's own `ChatMessage.metrics`: end-of-turn delay, LLM time to first *sentence*, TTS first audio, and e2e |
| Debugging real systems | See "Things that broke" below. Each one is a customer ticket waiting to happen |

## Measured latency

Measured on an RTX 5090 shared with other models, using the local brain and `sim_caller.py`
(Chatterbox-voiced test utterances):

| | local brain (gpt-oss:20b) | cloud brain (claude-haiku-5-5) |
|---|---|---|
| End of turn (VAD silence + turn detector + Whisper) | ~650 ms | ~650 ms |
| LLM to first sentence | ~370–700 ms (first token ~255–450) | ~780–1,600 ms (first token ~0.6–1.4 s) |
| TTS to first audio (Chatterbox, 50-char word chunks) | ~620–1,100 ms | ~600–940 ms |
| **Voice-to-voice e2e, p50** | **~2.6 s** | **~3.1 s** (range 2.2–4.2 s, n=8) |

Switching to Claude costs about half a second, and all of it shows up in the LLM bar. In exchange
you get noticeably better replies: Claude follows the short-first-sentence instruction and has
better comic timing. The trade-off is visible in the HUD, which is the point.

Where the rest goes, and what to do next:
- **Tool turns pay for two LLM round trips** (decide on the tool, run it, then speak), which costs about 0.7 s.
  Next step: speak a canned confirmation from inside the tool with `session.say()` and skip the second call.
- **Chatterbox has a floor of about 600 ms**, because it generates each chunk whole. A TTS that streams
  token by token (ElevenLabs Flash, Cartesia, or a streaming local model) is a one-line swap, and the
  HUD shows the difference.
- End of turn could be pushed lower with `min_delay`, but it already sits at 0.3 s. The turn detector is
  what protects users from being cut off.

## Run it

You need Docker, `uv`, Node 22+, an NVIDIA GPU, and these local services: Ollama, Chatterbox, and
(optionally) the Orb's `led-daemon`.

```bash
# 1. LiveKit server (dev mode: key "devkey", secret "secret"; no account)
docker run -d --name livekit-dev --network host livekit/livekit-server:latest --dev --bind 127.0.0.1

# 2. Chatterbox TTS on :4123 (from ~/AppWork/mcps/chatterbox/docker)
docker compose -f docker-compose.blackwell.yml up -d --no-build chatterbox-tts

# 3. Python deps + model files (turn detector)
uv sync
uv run python -m agent.main download-files

# 4. Agent worker
cp .env.example .env
uv run python -m agent.main dev     # 1.9 marks this deprecated in favour of `lk agent dev`; it still works

# 5. Web client
(cd web && npm install && npm run build)
uv run python serve.py           # http://localhost:8787
```

Open http://localhost:8787 and click **Talk to the Orb**.

Hands-free test (it also shows the HUD to a watcher):

```bash
uv run python scripts/sim_caller.py                       # scripted 3-turn call, prints latency
uv run python scripts/sim_caller.py --room demo --wait 15 # then open http://localhost:8787/?room=demo
uv run python scripts/smoke_plugins.py                    # TTS → STT loopback, no LiveKit involved
```

### Configuration (`.env`)

| Var | Default | |
|---|---|---|
| `BRAIN` | `local` | Starting brain. `claude` appears in the toggle when one of the next two is set |
| `ANTHROPIC_API_KEY` / `CLAUDE_MODEL` | – / `claude-haiku-5-5` | Claude through the Anthropic API |
| `BEDROCK_MODEL` (+ `AWS_PROFILE`, `AWS_REGION`) | – | Claude through Bedrock (an inference-profile ID) |
| `OLLAMA_MODEL` | `gpt-oss:20b` | Local brain. qwen3:14b measured ~1.9 s to first token, against ~80 ms for gpt-oss |
| `CHATTERBOX_VOICE` | `diane` | Any voice in the Chatterbox library (reference audio must be over 5 s) |
| `WHISPER_MODEL` / `WHISPER_COMPUTE` | `large-v3-turbo` / `int8_float16` | |
| `ORB_ENABLED` / `ORB_URL` / `ORB_DEVICE` | `1` / `:7855` / `crystal` | Set `ORB_ENABLED=0` to run without the hardware |

### Swapping in ElevenLabs (same repo, for a different audience)

```python
from livekit.plugins import elevenlabs    # uv add "livekit-agents[elevenlabs]"
tts=elevenlabs.TTS(voice_id="...", model="eleven_flash_v2_5")   # needs ELEVEN_API_KEY
```

The HUD then shows the TTS segment shrinking, with nothing else changed.

## Production notes

- **Credentials:** locally, the cloud brain reads `ANTHROPIC_API_KEY` from `.env` (gitignored,
  with a project-scoped Console key and a spend limit). A deployed worker on AWS, GCP or Azure
  should use Anthropic's **identity federation** instead: the cloud provider issues short-lived
  tokens, and no static key ever sits on the box.
- **Isolation:** thread-per-job is right for one GPU in a demo. A multi-tenant deployment
  goes back to process-per-job, with the STT on a shared inference service rather than in-process.
- **Cloud defaults:** see below. Pin the turn detector version and the interruption mode
  explicitly in any deployment with data-residency requirements.

## Layout

```
agent/main.py                  worker: session, brains, tool, HUD, RPC, Orb wiring
agent/orb.py                   agent state → LED patterns (latest-wins queue)
serve.py                       token endpoint + static host
web/                           Vite + livekit-client: orb, HUD, transcript, brain toggle
scripts/sim_caller.py          headless WebRTC caller for e2e tests
scripts/smoke_plugins.py       plugin loopback test
```

## Things that broke, and what they taught

- **Chatterbox's stream is one WAV header followed by raw PCM.** Handing it to the emitter as
  `audio/wav` relies on a decoder tolerating an unbounded WAV. The plugin parses the header itself
  and emits `audio/pcm` with the real sample rate, carrying odd bytes across HTTP chunks.
- **The server's default voice sample was under 5 seconds.** Chatterbox rejected it *after* sending
  `200 OK`, so the client saw a truncated chunked response, not an error. The fix is a library voice.
  The lesson: streaming endpoints report failures as broken streams.
- **faster-whisper couldn't find `libcublas.so.12`.** The plugin now preloads cuBLAS/cuDNN from the
  NVIDIA pip wheels, so no system CUDA or `LD_LIBRARY_PATH` is needed.
- **CUDA ran out of memory with two rooms.** The default executor runs one process per job, and each
  job loaded its own Whisper. On one shared GPU, jobs run as threads and share one model.
- **`metrics_collected` is deprecated in 1.9.** Per-turn latency moved to `ChatMessage.metrics`, and
  `e2e_latency` is now measured by the framework. The HUD uses that, and shows LLM time to first
  *sentence* rather than first token, because the TTS adapter waits for a whole sentence. That gap
  was the "missing" 400 ms in the first breakdown.
- **Two 1.9 defaults phone home on a self-hosted stack.** `inference.TurnDetector()` (which
  replaces the deprecated turn-detector plugin) picks the Cloud gateway model in dev mode and only
  falls back to the local `v1-mini` model after that fails. Adaptive interruption auto-mode also
  tries `agent-gateway.livekit.cloud` every session before falling back to VAD. Both work
  regardless, which is exactly why nobody notices. They are pinned to `version="v1-mini"` and
  `interruption={"mode": "vad"}`, and the worker log now shows zero cloud connection attempts.
  A customer with a data-residency requirement would want to hear about this before their
  security review finds it.
- **LiveKit plugins must register on the main thread.** The Claude brain first failed on a
  mid-call swap: `make_llm` imported `livekit.plugins.anthropic` lazily, inside a job thread,
  and the plugin registry refused. All brain plugins are now imported at module level.
- **Ollama unloads idle models.** The first greeting took 18 s. The session now warms the model
  and pins it with `keep_alive`.

## License

Apache 2.0. See [LICENSE](LICENSE).
