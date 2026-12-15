// Collector page logic.
"use strict";

const $ = (id) => document.getElementById(id);
const keyboard = createKeyboard($("keyboard"));
let config = null;       // from /api/config
let practiceLeft = 0;    // unrecorded mimic warm-up attempts
let rhythm = null;

function setStatus(text, kind) {
  $("status").textContent = text;
  $("status").className = "status " + (kind || "");
}

function currentSelection() {
  const mode = $("mode").value;
  const uid = $("uid").value;
  return { uid, mode, target: mode === "genuine" ? uid : $("target").value };
}

async function refreshCounter() {
  const s = currentSelection();
  const q = new URLSearchParams(s).toString();
  const res = await fetch("/api/progress?" + q);
  const data = await res.json();
  const warm = practiceLeft > 0 ? `  (kayıtsız deneme: ${practiceLeft} kaldı)` : "";
  $("counter").textContent = `Kaydedilen: ${data.saved}/${data.limit}${warm}`;
  return data;
}

const recorder = createRecorder($("typing"), keyboard, async (events) => {
  const s = currentSelection();
  const practice = s.mode === "mimic" && practiceLeft > 0;
  recorder.setEnabled(false);
  const { ok, data } = await postJSON("/api/attempt", { ...s, events, practice });
  if (!ok) {
    setStatus("Deneme geçersiz: " + (data.error || "bilinmeyen hata") + ". Lütfen tekrar yazın.", "err");
  } else if (practice) {
    practiceLeft -= 1;
    setStatus("Isınma denemesi geçerli (kaydedilmedi).", "ok");
  } else {
    setStatus("Deneme kaydedildi.", "ok");
  }
  const progress = await refreshCounter();
  if (progress.saved >= progress.limit) {
    setStatus("Bu oturum tamamlandı. Teşekkürler!", "ok");
    return;
  }
  recorder.setEnabled(true);
});

async function loadConfig() {
  config = await (await fetch("/api/config")).json();
  const uid = $("uid");
  for (let i = 1; i <= config.max_participants; i++) {
    const id = "u" + String(i).padStart(2, "0");
    uid.add(new Option(id, id));
  }
  for (const t of config.targets) $("target").add(new Option(t, t));
}

$("mode").addEventListener("change", () => {
  const mimic = $("mode").value === "mimic";
  $("target-wrap").classList.toggle("hidden", !mimic);
  $("mimic-panel").classList.toggle("hidden", !mimic);
});

$("start").addEventListener("click", async () => {
  const s = currentSelection();
  rhythm = null;
  practiceLeft = 0;
  if (s.mode === "mimic") {
    if (s.uid === s.target) { setStatus("Kişi kendini taklit edemez.", "err"); return; }
    const res = await fetch("/api/rhythm?target=" + encodeURIComponent(s.target));
    if (!res.ok) { setStatus("Hedefin gerçek örnekleri henüz yok.", "err"); return; }
    rhythm = await res.json();
    practiceLeft = config.mimic_practice;
  }
  const progress = await refreshCounter();
  if (progress.saved >= progress.limit) { setStatus("Bu oturum zaten tamamlanmış.", "ok"); return; }
  setStatus("Parolayı yazın ve Enter'a basın.", "");
  recorder.reset();
  recorder.setEnabled(true);
});

$("play").addEventListener("click", () => {
  if (!rhythm) { setStatus("Önce Başla'ya basın.", "err"); return; }
  recorder.setEnabled(false);
  const ms = playRhythm(keyboard, rhythm, $("sound").checked);
  setTimeout(() => recorder.setEnabled(true), ms + 300);
});

loadConfig();
