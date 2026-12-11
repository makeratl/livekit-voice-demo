import {
  Room,
  RoomEvent,
  Track,
  type RemoteParticipant,
  type RemoteTrack,
  type TextStreamReader,
} from 'livekit-client';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const orbEl = $('orb');
const stateEl = $('state');
const goBtn = $<HTMLButtonElement>('go');
const transcriptEl = $('transcript');
const brainWrap = $('brain');
const brainSeg = $('brainSeg');

let room: Room | null = null;
let agent: RemoteParticipant | null = null;
const turns: number[] = [];

const STATE_LABEL: Record<string, string> = {
  initializing: 'waking up',
  idle: 'idle',
  listening: 'listening',
  thinking: 'thinking',
  speaking: 'speaking',
};

function setState(s: string) {
  orbEl.dataset.state = s;
  stateEl.textContent = STATE_LABEL[s] ?? s;
}

// ------------------------------------------------------------------ transcript
const lines = new Map<string, HTMLElement>();

function upsertLine(id: string, who: 'you' | 'agent', text: string) {
  let el = lines.get(id);
  if (!el) {
    el = document.createElement('p');
    el.className = `line ${who}`;
    transcriptEl.append(el);
    lines.set(id, el);
  }
  el.textContent = text;
  transcriptEl.scrollTop = transcriptEl.scrollHeight;
}

async function onTranscription(reader: TextStreamReader, from: { identity: string }) {
  const who = room?.remoteParticipants.get(from.identity)?.isAgent ? 'agent' : 'you';
  const id = reader.info.attributes?.['lk.segment_id'] ?? reader.info.id;
  let text = '';
  for await (const chunk of reader) {
    text += chunk;
    upsertLine(id, who, text);
  }
}

// ------------------------------------------------------------------ HUD
const ms = (s: number) => Math.round(s * 1000);

function onTurn(t: { total: number; eou: number; ttft: number; ttfs: number; ttfb: number; llm_model?: string }) {
  $('total').textContent = String(ms(t.total));
  $('eou').textContent = `${ms(t.eou)} ms`;
  $('ttft').textContent = `${ms(t.ttfs)} ms`;
  $('ttft').title = `first token ${ms(t.ttft)} ms`;
  $('ttfb').textContent = `${ms(t.ttfb)} ms`;
  const [a, b, c] = Array.from($('stack').children) as HTMLElement[];
  // Segments can overlap (preemptive generation), so scale to whichever is larger.
  const scale = Math.max(t.total, t.eou + t.ttfs + t.ttfb, 1.5);
  a.style.setProperty('--w', String(t.eou / scale));
  b.style.setProperty('--w', String(t.ttfs / scale));
  c.style.setProperty('--w', String(t.ttfb / scale));
  if (t.llm_model) $('model').textContent = t.llm_model;

  turns.push(t.total);
  const spark = $('spark');
  spark.replaceChildren(
    ...turns.slice(-24).map((v) => {
      const d = document.createElement('i');
      d.style.setProperty('--h', String(Math.min(v / 2.5, 1)));
      d.title = `${ms(v)} ms`;
      return d;
    }),
  );
}

function onBrain(b: { brain: string; brains: Record<string, string> }) {
  brainWrap.hidden = false;
  brainSeg.replaceChildren(
    ...Object.entries(b.brains).map(([key, label]) => {
      const btn = document.createElement('button');
      btn.textContent = key;
      btn.title = label;
      btn.className = key === b.brain ? 'on' : '';
      btn.onclick = () => setBrain(key);
      return btn;
    }),
  );
  $('model').textContent = b.brains[b.brain];
}

async function setBrain(brain: string) {
  if (!room || !agent) return;
  await room.localParticipant.performRpc({
    destinationIdentity: agent.identity,
    method: 'set_brain',
    payload: JSON.stringify({ brain }),
  });
}

// ------------------------------------------------------------------ connect
async function connect() {
  goBtn.disabled = true;
  setState('initializing');
  const roomParam = new URLSearchParams(location.search).get('room');
  const { url, token } = await (await fetch(`/api/token${roomParam ? `?room=${encodeURIComponent(roomParam)}` : ''}`)).json();

  room = new Room({ adaptiveStream: true, dynacast: true });
  room.registerTextStreamHandler('lk.transcription', onTranscription);

  room
    .on(RoomEvent.ParticipantConnected, (p) => {
      if (p.isAgent) agent = p;
    })
    .on(RoomEvent.TrackSubscribed, (track: RemoteTrack) => {
      if (track.kind === Track.Kind.Audio) document.body.append(track.attach());
    })
    .on(RoomEvent.ParticipantAttributesChanged, (_changed, p) => {
      // The agent mirrors its state into the standard `lk.agent.state` attribute too.
      const s = p.attributes['lk.agent.state'];
      if (p !== room?.localParticipant && s) setState(s);
    })
    .on(RoomEvent.DataReceived, (payload, _p, _kind, topic) => {
      if (topic !== 'hud') return;
      const msg = JSON.parse(new TextDecoder().decode(payload));
      if (msg.kind === 'state') setState(msg.state);
      else if (msg.kind === 'turn') onTurn(msg);
      else if (msg.kind === 'brain') onBrain(msg);
    })
    .on(RoomEvent.Disconnected, () => {
      setState('off');
      stateEl.textContent = 'disconnected';
      goBtn.disabled = false;
      goBtn.textContent = 'Talk to the Orb';
      goBtn.onclick = connect;
    });

  await room.connect(url, token);
  for (const p of room.remoteParticipants.values()) if (p.isAgent) agent = p;
  try {
    await room.localParticipant.setMicrophoneEnabled(true);
  } catch (e) {
    stateEl.textContent = 'microphone blocked: allow it and reconnect';
    console.error(e);
  }

  goBtn.disabled = false;
  goBtn.textContent = 'Hang up';
  goBtn.onclick = () => room?.disconnect();
}

goBtn.onclick = connect;
