// The waveform with its cut points. Click a piece to hear it.
//
// Gradio runs this once, with `element` (this part of the page), `props`
// (whose `value` is the JSON text of session.piece_view), `watch` and
// `trigger`. Python is told about excluded pieces by a "select" event with
// the complete list, so that quick clicks cannot undo each other.
const find = (name) => element.querySelector('[data-part="' + name + '"]');
let data = null, buffer = null, context = null, playing = null;
let chosen = 0, excluded = new Set(), from = 0, zoom = 1, shownFile = "";

const span = () => data.seconds / zoom;
const live = (i) => data.pieces[i];

function stop() {
  if (playing) { try { playing.stop(); } catch (e) { /* already stopped */ } }
  playing = null;
}
// Other players on the page stop the piece, and the piece stops them.
document.addEventListener("play", stop, true);
// So does a piece of another recording on the same page.
document.addEventListener("piece-play", (event) => { if (event.detail !== element) stop(); });

async function play(start, end, fade) {
  if (!buffer) return;
  document.querySelectorAll("audio").forEach((other) => other.pause());
  document.dispatchEvent(new CustomEvent("piece-play", { detail: element }));
  stop();
  await context.resume();
  const node = context.createBufferSource(), volume = context.createGain();
  node.buffer = buffer;
  node.connect(volume).connect(context.destination);
  const now = context.currentTime + 0.01, length = end - start;
  const ramp = Math.min(fade, length / 2);
  volume.gain.setValueAtTime(0, now);
  volume.gain.linearRampToValueAtTime(1, now + ramp);
  volume.gain.setValueAtTime(1, now + length - ramp);
  volume.gain.linearRampToValueAtTime(0, now + length);
  node.start(now, start, length);
  playing = node;
}

function draw() {
  const canvas = find("canvas");
  if (!data || !canvas) return;
  const ratio = window.devicePixelRatio || 1;
  const width = canvas.clientWidth, height = canvas.clientHeight;
  if (!width) return;
  canvas.width = width * ratio; canvas.height = height * ratio;
  const g = canvas.getContext("2d");
  g.scale(ratio, ratio);
  const style = getComputedStyle(element);
  const ink = style.color, x = (t) => (t - from) / span() * width;
  g.clearRect(0, 0, width, height);
  g.font = "11px system-ui, sans-serif";
  const top = 18, middle = top + (height - top) / 2, half = (height - top) / 2 - 2;

  data.pieces.forEach((p, i) => {
    if (p.whole || p.end < from || p.start > from + span()) return;
    const a = x(p.start), w = Math.max(1, x(p.end) - a);
    if (i === chosen) { g.fillStyle = "rgba(37,125,224,.28)"; g.fillRect(a, top, w, height - top); }
    if (excluded.has(i)) { g.fillStyle = "rgba(214,60,50,.30)"; g.fillRect(a, top, w, height - top); }
  });
  g.strokeStyle = ink; g.globalAlpha = .25; g.setLineDash([2, 3]);
  if (data.beats.length / zoom <= 100) for (const t of data.beats) {
    if (t < from || t > from + span()) continue;
    g.beginPath(); g.moveTo(x(t), top); g.lineTo(x(t), height); g.stroke();
  }
  g.setLineDash([]); g.globalAlpha = .75; g.fillStyle = ink;
  if (buffer) {
    const channels = [...Array(buffer.numberOfChannels).keys()].map((c) => buffer.getChannelData(c));
    const per = span() * buffer.sampleRate / width, first = from * buffer.sampleRate;
    for (let column = 0; column < width; column++) {
      const a = Math.floor(first + column * per), b = Math.min(buffer.length, Math.ceil(a + per));
      // At most 200 samples are read for each column, so that drawing is quick.
      const jump = Math.max(1, Math.floor((b - a) / 200));
      let low = 0, high = 0;
      for (const samples of channels) for (let k = a; k < b; k += jump) {
        if (samples[k] < low) low = samples[k];
        if (samples[k] > high) high = samples[k];
      }
      g.fillRect(column, middle - high * half, 1, Math.max(1, (high - low) * half));
    }
  }
  g.globalAlpha = 1;
  let labelled = -99;
  data.pieces.forEach((p, i) => {
    if (p.whole || p.start < from || p.start > from + span()) return;
    const a = x(p.start);
    g.fillStyle = excluded.has(i) ? "#d63c32" : "#f47230";
    g.fillRect(a, top - 4, 1.5, height - top + 4);
    if (a - labelled > 26) { g.fillStyle = ink; g.fillText(i + 1, a + 2, 11); labelled = a; }
  });
}

function describe() {
  if (!data) return;
  const p = live(chosen);
  let text = "Piece " + (chosen + 1) + " of " + data.pieces.length
    + (p.whole ? " (the whole sound)" : "") + ": from " + p.start.toFixed(3) + " to "
    + p.end.toFixed(3) + " seconds, level " + p.level.toFixed(1) + " dB";
  if (p.measured) text += p.pitch ? ", pitch " + p.pitch : ", no clear pitch";
  if (p.silent) text += ", silent";
  if (excluded.has(chosen)) text += ", excluded";
  find("text").textContent = text + ".";
  find("toggle").textContent = excluded.has(chosen) ? "Use this piece again" : "Exclude this piece";
  find("count").textContent = excluded.size ? excluded.size + " excluded." : "";
  find("scroll").value = zoom > 1 ? from / (data.seconds - span()) * 1000 : 0;
  find("scroll").disabled = zoom <= 1;
}

function refresh() { draw(); describe(); }

function pick(i, sound) {
  chosen = Math.max(0, Math.min(data.pieces.length - 1, i));
  const p = live(chosen);
  if (!p.whole && (p.start < from || p.start > from + span())) {
    from = Math.max(0, Math.min(data.seconds - span(), p.start - span() / 4));
  }
  // The fade in lies before the piece, so that its attack stays whole.
  if (sound) play(Math.max(0, p.start - 0.002), p.end, data.fade);
  refresh();
}

function exclude(list) {
  excluded = new Set(list);
  trigger("select", { index: data.id, value: [...excluded].sort((a, b) => a - b), selected: true });
  refresh();
}

function toggle() {
  const next = new Set(excluded);
  if (!next.delete(chosen)) next.add(chosen);
  exclude(next);
}

function zoomTo(value) {
  const centre = from + span() / 2;
  zoom = Math.max(1, Math.min(value, Math.max(1, data.seconds / 0.2)));
  from = Math.max(0, Math.min(data.seconds - span(), centre - span() / 2));
  refresh();
}

const actions = {
  play: () => pick(chosen, true),
  previous: () => pick(chosen - 1, true),
  next: () => pick(chosen + 1, true),
  toggle,
  reset: () => exclude([]),
  all: () => play(0, data.seconds, 0.002),
  stop,
  closer: () => zoomTo(zoom * 2),
  wider: () => zoomTo(zoom / 2),
};

element.addEventListener("click", (event) => {
  if (!data) return;
  const button = event.target.closest("button[data-part]");
  if (button) { actions[button.dataset.part](); return; }
  const canvas = event.target.closest("canvas");
  if (!canvas) return;
  const box = canvas.getBoundingClientRect();
  const t = from + (event.clientX - box.left) / box.width * span();
  let best = 0;
  data.pieces.forEach((p, i) => { if (!p.whole && p.start <= t) best = i; });
  pick(best, true);
});
element.addEventListener("input", (event) => {
  if (!data || event.target.dataset.part !== "scroll") return;
  from = event.target.value / 1000 * (data.seconds - span());
  draw();
});
element.addEventListener("keydown", (event) => {
  if (!data || event.target.dataset.part !== "canvas") return;
  const keys = { ArrowLeft: "previous", ArrowRight: "next", " ": "play", Enter: "play", x: "toggle", X: "toggle" };
  if (!keys[event.key]) return;
  event.preventDefault();
  actions[keys[event.key]]();
});

async function load() {
  stop();
  const text = props.value;
  find("all-parts").hidden = !text;
  if (!text) { data = null; shownFile = ""; return; }
  const next = JSON.parse(text);
  if (data && next.id === data.id) return;
  data = next; chosen = 0; excluded = new Set();
  if (data.file !== shownFile) {
    shownFile = data.file; buffer = null; from = 0; zoom = 1;
    refresh();
    const address = "/gradio_api/file=" + encodeURI(data.file);
    if (context) context.close();
    context = new AudioContext({ sampleRate: data.rate });
    const bytes = await (await fetch(address)).arrayBuffer();
    const decoded = await context.decodeAudioData(bytes);
    if (data && data.file === shownFile && next.file === shownFile) buffer = decoded;
  }
  refresh();
}
watch("value", load);
new ResizeObserver(draw).observe(element);
load();
