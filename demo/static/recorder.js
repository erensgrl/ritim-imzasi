// Shared keystroke recorder + keyboard visual (used by collector and demo).
// Plain JavaScript, no framework, no CDN.
"use strict";

const PASSWORD_KEYS = [".", "t", "i", "e", "5", "R", "o", "a", "n", "l", "Enter"];

// Same mapping as src/data/events.py: CapsLock + i on a Turkish keyboard gives "İ",
// whose toLowerCase() is two characters.
function keyId(key) {
  if (key === "Enter") return "Enter";
  if (key === "İ") return "i";
  return key.toLowerCase();
}

// Text of an attempt, rebuilt from its keydown events (modifier keys left out).
function typedText(events) {
  const skip = ["Shift", "CapsLock", "Enter"];
  return events
    .filter((e) => e.type === "down" && !skip.includes(e.key))
    .map((e) => (e.key === "Backspace" ? "⌫" : e.key))
    .join("");
}

// Draws the password keys into `container` and returns helpers to light them.
function createKeyboard(container) {
  container.innerHTML = "";
  const boxes = {};
  for (const k of PASSWORD_KEYS) {
    const el = document.createElement("div");
    el.className = "key" + (k === "Enter" ? " key-wide" : "");
    el.textContent = k;
    container.appendChild(el);
    boxes[keyId(k)] = el;
  }
  return {
    press(key) { const b = boxes[keyId(key)]; if (b) b.classList.add("on"); },
    release(key) { const b = boxes[keyId(key)]; if (b) b.classList.remove("on"); },
    clear() { Object.values(boxes).forEach((b) => b.classList.remove("on")); },
  };
}

let audioCtx = null;
function beep() {
  try {
    audioCtx = audioCtx || new (window.AudioContext || window.webkitAudioContext)();
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    osc.frequency.value = 660;
    gain.gain.value = 0.08;
    osc.connect(gain).connect(audioCtx.destination);
    osc.start();
    osc.stop(audioCtx.currentTime + 0.05);
  } catch (e) { /* sound is optional */ }
}

// Plays a rhythm {H: [11], DD: [11]} (seconds) on the keyboard. Returns total ms.
function playRhythm(keyboard, rhythm, withSound) {
  keyboard.clear();
  let tMs = 0;
  PASSWORD_KEYS.forEach((k, i) => {
    if (i > 0) tMs += rhythm.DD[i] * 1000;
    const start = tMs;
    setTimeout(() => { keyboard.press(k); if (withSound) beep(); }, start);
    setTimeout(() => keyboard.release(k), start + rhythm.H[i] * 1000);
  });
  return tMs + rhythm.H[PASSWORD_KEYS.length - 1] * 1000;
}

// Records keydown/keyup on `input` until Enter is released, then calls onDone(events).
function createRecorder(input, keyboard, onDone) {
  let events = [];
  let t0 = null;
  let enabled = true;

  function push(e, type) {
    if (!enabled || e.repeat) return;           // drop auto-repeat events
    const now = performance.now();
    if (t0 === null) t0 = now;
    events.push({ key: e.key, code: e.code, type: type, t_ms: +(now - t0).toFixed(3) });
  }

  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter") e.preventDefault();
    push(e, "down");
    if (!e.repeat && keyboard) keyboard.press(e.key);
  });
  input.addEventListener("keyup", (e) => {
    push(e, "up");
    if (keyboard) keyboard.release(e.key);
    if (enabled && e.key === "Enter" && events.length > 0) {
      const done = events;
      reset();
      onDone(done);
    }
  });

  function reset() {
    events = [];
    t0 = null;
    input.value = "";
    if (keyboard) keyboard.clear();
  }

  return {
    reset,
    setEnabled(v) { enabled = v; input.disabled = !v; if (v) input.focus(); },
  };
}

async function postJSON(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({}));
  return { ok: res.ok, data };
}
