// Plays the sounds of a kit together, and asks Python for changed ones.
//
// All times are counted in samples from one start. Every sound starts at a bar line of this
// clock and lasts a whole number of bars, so loops of different lengths can never drift apart.

const part = (name) => element.querySelector(`[data-part="${name}"]`);
const LEVEL = 0.3; // the one level of all sounds
const FADE = 0.005; // seconds in which a sound starts, stops or goes over into its other version

let kit = null;
let sounds = new Map();
let selected = null;
let context = null, master = null, zero = 0;
let busy = false, waiting = null;

const text = (tag, content, name) => {
  const node = document.createElement(tag);
  node.textContent = content;
  if (name) node.className = name;
  return node;
};
const say = (message) => { part("status").textContent = message; };

async function ask(what, values = {}) {
  const found = await server.answer({ what, ...values });
  if (found.error) throw new Error(found.error);
  return found;
}

// ── Playing ──────────────────────────────────────────────────

function startAudio() {
  if (context && context.sampleRate === kit.rate) return context.resume();
  if (context) context.close();
  // At the rate of the kit, the browser plays the samples of the files as they are.
  context = new AudioContext({ sampleRate: kit.rate });
  master = context.createGain();
  master.gain.value = LEVEL;
  const limiter = context.createDynamicsCompressor();
  limiter.threshold.value = -6;
  limiter.knee.value = 0;
  limiter.ratio.value = 20;
  limiter.attack.value = 0.001;
  limiter.release.value = 0.1;
  // The limiter needs a moment to react. This curve rounds what passes it, and never reaches 1.
  const rounded = context.createWaveShaper();
  const SIZE = 8193;
  rounded.curve = Float32Array.from({ length: SIZE }, (_, i) => {
    const x = 2 * i / (SIZE - 1) - 1, size = Math.abs(x);
    return Math.sign(x) * (size < 0.7 ? size : 0.7 + 0.28 * Math.tanh((size - 0.7) / 0.28));
  });
  master.connect(limiter).connect(rounded).connect(context.destination);
  zero = 0;
  return context.resume();
}

const playingAny = () => [...sounds.values()].some((s) => s.voice);

// The next bar line, in samples. If nothing plays, the clock starts anew at once.
function nextBar() {
  const now = Math.ceil((context.currentTime + 0.06) * kit.rate);
  if (!playingAny()) { zero = now; return now; }
  return zero + Math.ceil((now - zero) / kit.bar) * kit.bar;
}

async function load(sound, version) {
  if (sound.buffers[version]) return sound.buffers[version];
  const files = sound.files[version] ?? (sound.files[version] = (await ask("sound", { kit: kit.kit, number: sound.number, version })).files);
  const buffers = await Promise.all(files.map(async (file) => {
    const answer = await fetch(file);
    if (!answer.ok) throw new Error("A sound could not be loaded.");
    return context.decodeAudioData(await answer.arrayBuffer());
  }));
  if (sound.files[version] === files) sound.buffers[version] = buffers;
  return buffers;
}

function begin(sound, buffers, at, first) {
  const gain = context.createGain(), time = at / kit.rate;
  gain.connect(master);
  gain.gain.setValueAtTime(first ? 1 : 0, time);
  if (!first) gain.gain.linearRampToValueAtTime(1, time + FADE);
  const length = buffers[0].length;
  const start = first ? at : sound.voice.start; // the other version goes on at the same place
  const sources = buffers.map((buffer) => {
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.loop = true;
    source.connect(gain);
    source.start(time, (((at - start) % length + length) % length) / kit.rate);
    return source;
  });
  return { gain, sources, start, at, length };
}

function end(voice, time) {
  voice.gain.gain.cancelScheduledValues(time);
  voice.gain.gain.setValueAtTime(1, time);
  voice.gain.gain.linearRampToValueAtTime(0, time + FADE);
  voice.sources.forEach((source) => source.stop(time + 2 * FADE));
}

async function toggle(sound) {
  if (sound.wanted) return stop(sound);
  sound.wanted = true;
  draw(sound);
  try {
    await startAudio();
    const buffers = await load(sound, sound.version);
    if (!sound.wanted || sound.voice) return;
    sound.voice = begin(sound, buffers, nextBar(), true);
  } catch (err) {
    sound.wanted = false;
    say(err.message);
  }
  draw(sound);
}

function stop(sound) {
  sound.wanted = false;
  if (sound.voice) {
    if (sound.voice.at / kit.rate > context.currentTime) sound.voice.sources.forEach((s) => s.stop());
    else end(sound.voice, context.currentTime);
  }
  sound.voice = null;
  draw(sound);
}

// Let a playing sound go over into its chosen version at the next bar line.
async function switchVersion(sound, version) {
  sound.version = version;
  draw(sound);
  if (sound === selected) detail();
  if (!sound.wanted) return;
  const buffers = await load(sound, version);
  if (!sound.voice || sound.version !== version) return;
  const old = sound.voice, at = nextBar();
  if (old.at >= at) { // it has not started yet
    old.sources.forEach((s) => s.stop());
    sound.voice = begin(sound, buffers, old.at, true);
    return;
  }
  sound.voice = begin(sound, buffers, at, false);
  end(old, at / kit.rate);
}

// ── Changing ─────────────────────────────────────────────────

// Only one change is made at a time. Of those asked for meanwhile, the last one counts.
async function change(sound, wish) {
  if (busy) {
    if (waiting && waiting.sound === sound) wish = { ...wish, new: wish.new || waiting.wish.new };
    waiting = { sound, wish };
    return;
  }
  busy = true;
  sound.note = wish.new ? "Making another one …" : "Making the changed version …";
  draw(sound);
  if (sound === selected) detail();
  try {
    const found = await ask("change", { kit: kit.kit, number: sound.number, values: { ...sound.values }, ...wish });
    sound.files.changed = found.files;
    sound.buffers.changed = null;
    sound.controls = found.controls;
    for (const [name, [low, high]] of Object.entries(found.controls)) {
      sound.values[name] = Math.min(high, Math.max(low, sound.values[name] ?? 0));
    }
    sound.note = `Ready after ${found.seconds.toFixed(1)} seconds.`;
    await switchVersion(sound, "changed");
  } catch (err) {
    sound.note = err.message;
  }
  busy = false;
  draw(sound);
  if (sound === selected) detail();
  if (waiting) {
    const next = waiting;
    waiting = null;
    change(next.sound, next.wish);
  }
}

// ── Drawing ──────────────────────────────────────────────────

const LABELS = {
  density: ["Density", "fewer hits", "more hits", 0.25],
  harshness: ["Harshness", "softer", "harsher", 0.1],
  pitch: ["Pitch (semitones, 12 are an octave)", "lower", "higher", 1],
};

function draw(sound) {
  const { cell } = sound, running = !!sound.voice;
  cell.classList.toggle("selected", sound === selected);
  cell.classList.toggle("playing", running);
  cell.classList.toggle("waiting", sound.wanted && !running);
  const play = cell.querySelector(".play"), mark = cell.querySelector(".mark");
  play.textContent = sound.wanted ? "■" : "▶";
  play.setAttribute("aria-label", `${sound.wanted ? "Stop" : "Play"} ${sound.names[0]}`);
  mark.textContent = sound.marks[sound.version] ? "★" : "☆";
  mark.setAttribute("aria-label", `Mark ${sound.names[0]}`);
  mark.setAttribute("aria-pressed", String(!!sound.marks[sound.version]));
  cell.querySelector("small").textContent =
    `${sound.version === "original" ? "" : `${sound.version} · `}${sound.bars} ${sound.bars === 1 ? "bar" : "bars"} · ${sound.from}`;
}

function mark(sound, version) {
  sound.marks[version] = !sound.marks[version];
  draw(sound);
  if (sound === selected) detail();
  const count = chosen().length;
  part("count").textContent = count ? `${count} ${count === 1 ? "sound is" : "sounds are"} marked.` : "No sound is marked.";
}

const chosen = () => [...sounds.values()].flatMap((s) =>
  Object.keys(s.marks).filter((version) => s.marks[version]).map((version) => [s.number, version]));

function detail() {
  const sound = selected, box = part("detail");
  const before = box.contains(document.activeElement) ? document.activeElement.dataset.key : null;
  box.replaceChildren(text("strong", sound.names.join(" and ")));
  const versions = text("div", "", "versions");
  for (const version of ["original", "changed"]) {
    const use = text("button", version === "original" ? "Original" : "Changed");
    use.disabled = version === "changed" && !sound.files.changed;
    use.dataset.key = version;
    use.setAttribute("aria-pressed", String(sound.version === version));
    use.onclick = () => switchVersion(sound, version).catch((err) => say(err.message));
    const star = text("button", sound.marks[version] ? "★ Marked" : "☆ Mark");
    star.disabled = use.disabled;
    star.dataset.key = `mark-${version}`;
    star.onclick = () => mark(sound, version);
    versions.append(use, star);
  }
  const another = text("button", "Another one like this");
  another.dataset.key = "another";
  another.onclick = () => change(sound, { new: true });
  box.append(versions, another);
  for (const [name, [low, high]] of Object.entries(sound.controls)) {
    const [title, left, right, step] = LABELS[name];
    const label = text("label", title), slider = document.createElement("input"), ends = text("div", "", "ends");
    Object.assign(slider, { type: "range", min: low, max: high, step, value: sound.values[name] ?? 0 });
    slider.dataset.key = name;
    const value = text("span", slider.value);
    slider.oninput = () => { value.textContent = slider.value; };
    slider.onchange = () => { sound.values[name] = Number(slider.value); change(sound, {}); };
    ends.append(text("span", left), value, text("span", right));
    label.append(slider, ends);
    box.append(label);
  }
  if (sound.files.changed) {
    const fresh = text("button", "Start again from the original");
    fresh.dataset.key = "fresh";
    fresh.onclick = () => { sound.values = {}; change(sound, { fresh: true }); };
    box.append(fresh);
  }
  const note = text("p", sound.note);
  note.setAttribute("role", "status");
  box.append(note);
  if (before) box.querySelector(`[data-key="${before}"]`)?.focus();
}

function show(found) {
  sounds.forEach((sound) => sound.wanted && stop(sound));
  kit = found;
  sounds = new Map();
  selected = null;
  waiting = null;
  const groups = new Map();
  part("grid").replaceChildren();
  part("detail").replaceChildren(text("p", "Select a sound to change it."));
  part("written").textContent = "";
  part("count").textContent = "No sound is marked.";
  for (const entry of kit.sounds) {
    if (!groups.has(entry.group)) {
      const cells = text("div", "", "cells");
      part("grid").append(text("h4", entry.group), cells);
      groups.set(entry.group, cells);
    }
    const cell = text("div", "", "cell");
    const sound = { ...entry, cell, files: {}, buffers: {}, marks: {}, values: {}, note: "", voice: null, wanted: false };
    const play = text("button", "▶", "play"), name = text("button", "", "name"), star = text("button", "☆", "mark");
    name.append(text("span", entry.names.join(" and ")), text("small", ""));
    name.title = `${entry.names.join(" and ")}, made from ${entry.from}`;
    play.onclick = () => toggle(sound);
    star.onclick = () => mark(sound, sound.version);
    name.onclick = () => {
      // A calm or intense version is made from the normal sound, which is the one that can be changed.
      const normal = sounds.get(`${sound.number} original`), old = selected;
      if (!normal) return say("The normal version of this sound is not in this project, so it can only be played and written.");
      selected = normal;
      if (old) draw(old);
      draw(normal);
      detail();
      part("detail").scrollIntoView({ block: "nearest", behavior: "smooth" }); // in a narrow window it is below the list
      ask("warm", { kit: kit.kit, number: normal.number }).catch(() => {}); // a real change reports what is wrong
    };
    cell.append(play, name, star);
    groups.get(entry.group).append(cell);
    sounds.set(`${entry.number} ${entry.version}`, sound);
    draw(sound);
  }
  part("main").hidden = false;
  say(`${kit.name}: ${new Set(kit.sounds.map((s) => s.number)).size} sounds at ${Math.round(kit.tempo * 10) / 10} BPM. Press ▶ to play a sound, and its name to change it.` +
    (kit.missing.length ? ` These recordings are no longer where they were, so sounds made from them can be played but not changed: ${kit.missing.join(", ")}.` : ""));
}

part("open").onclick = async () => {
  const path = part("path").value || part("recent").value;
  if (!path) return say("Choose a kit, or type the path of a list.");
  part("open").disabled = true;
  say("Opening …");
  try { show(await ask("open", { path })); } catch (err) { say(err.message); }
  part("open").disabled = false;
};
part("stop").onclick = () => sounds.forEach((sound) => sound.wanted && stop(sound));
part("write").onclick = async () => {
  const button = part("write");
  button.disabled = true;
  part("written").textContent = "Writing …";
  try {
    const found = await ask("write", { kit: kit.kit, chosen: chosen(), stems: part("stems").checked });
    part("written").textContent = `Finished. Open this project in Audacity: ${found.project} (${found.tracks} ` +
      `${found.tracks === 1 ? "track" : "tracks, all"} muted).${found.stems ? ` WAV files: ${found.stems}` : ""}`;
  } catch (err) { part("written").textContent = err.message; }
  button.disabled = false;
};

async function list() {
  try {
    const { kits } = await ask("recent"), before = part("recent").value;
    part("recent").replaceChildren(...kits.map(([path, name]) => Object.assign(text("option", name), { value: path })));
    if (!kits.length) part("recent").append(Object.assign(text("option", "No kit has been made yet"), { value: "" }));
    if (kits.some(([path]) => path === before)) part("recent").value = before;
  } catch (err) { say(err.message); }
}
list();
part("recent").onfocus = list; // a kit may have been made in the meantime

setInterval(() => {
  const at = context && playingAny() ? context.currentTime * kit.rate - zero : -1;
  part("clock").textContent = at < 0 ? "" : `Bar ${Math.floor(at / kit.bar) % 8 + 1} of 8, beat ${Math.floor(at / kit.bar * 4) % 4 + 1}`;
}, 60);
