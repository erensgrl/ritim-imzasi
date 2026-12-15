// Demo page logic: enroll / login / mimic.
"use strict";

const $ = (id) => document.getElementById(id);
const keyboard = createKeyboard($("keyboard"));
const ENROLL_N = 10;
let action = null;          // "enroll" | "login" | "mimic"
let enrollAttempts = [];

function setStatus(text, kind) {
  $("status").textContent = text;
  $("status").className = "status " + (kind || "");
}

function showTab(name) {
  document.querySelectorAll(".tabs button").forEach((b) =>
    b.classList.toggle("active", b.dataset.tab === name));
  ["enroll", "login", "mimic"].forEach((t) =>
    $("tab-" + t).classList.toggle("hidden", t !== name));
  $("result").classList.add("hidden");
  recorder.setEnabled(false);
  setStatus("", "");
  refreshUsers();
}

async function refreshUsers() {
  const { users } = await (await fetch("/api/users")).json();
  for (const id of ["login-user", "mimic-user"]) {
    const sel = $(id);
    const keep = sel.value;
    sel.innerHTML = "";
    users.forEach((u) => sel.add(new Option(u, u)));
    if (users.includes(keep)) sel.value = keep;
  }
}

// Score bar: cosine similarity range [-1, 1] mapped to 0-100 %.
function toPct(v) { return Math.max(0, Math.min(100, (v + 1) * 50)); }

function showResult(r) {
  $("result").classList.remove("hidden");
  $("bar-fill").style.width = toPct(r.score) + "%";
  $("bar-fill").style.background = r.accept ? "#1e8449" : "#c0392b";
  $("bar-threshold").style.left = toPct(r.threshold) + "%";
  $("score-text").textContent = `Skor: ${r.score.toFixed(3)}   Eşik: ${r.threshold.toFixed(3)}`;
  $("verdict").textContent = r.accept ? "KABUL" : "RED";
  $("verdict").className = "verdict " + (r.accept ? "accept" : "reject");
}

// "Show password": plain-text input and the last attempt's text, for the audience.
function showLastTyped(events) {
  const box = $("last-typed");
  box.textContent = "Son yazılan: " + typedText(events);
  box.classList.toggle("hidden", !$("show-password").checked);
}

$("show-password").addEventListener("change", () => {
  const show = $("show-password").checked;
  $("typing").type = show ? "text" : "password";
  $("last-typed").classList.toggle("hidden", !show || !$("last-typed").textContent);
  if (!$("typing").disabled) $("typing").focus();
});

const recorder = createRecorder($("typing"), keyboard, async (events) => {
  recorder.setEnabled(false);
  showLastTyped(events);
  if (action === "enroll") {
    const { ok, data } = await postJSON("/api/check", { events });
    if (!ok) {
      setStatus("Deneme geçersiz: " + data.error + ". Tekrar yazın.", "err");
    } else {
      enrollAttempts.push(events);
      $("enroll-counter").textContent = `Deneme: ${enrollAttempts.length}/${ENROLL_N}`;
      setStatus("Deneme alındı.", "ok");
    }
    if (enrollAttempts.length >= ENROLL_N) {
      const res = await postJSON("/api/enroll", { name: $("name").value, attempts: enrollAttempts });
      if (res.ok) { setStatus("Kayıt tamamlandı. Şimdi Giriş sekmesine geçin.", "ok"); }
      else { setStatus("Kayıt başarısız: " + res.data.error, "err"); }
      refreshUsers();
      return;
    }
    recorder.setEnabled(true);
    return;
  }
  const name = action === "login" ? $("login-user").value : $("mimic-user").value;
  const { ok, data } = await postJSON("/api/verify", { name, events });
  if (!ok) {
    setStatus("Deneme geçersiz: " + data.error + ". Tekrar yazın.", "err");
    recorder.setEnabled(true);
    return;
  }
  setStatus("", "");
  showResult(data);
});

document.querySelectorAll(".tabs button").forEach((b) =>
  b.addEventListener("click", () => showTab(b.dataset.tab)));

$("enroll-start").addEventListener("click", () => {
  if (!$("name").value.trim()) { setStatus("Önce adınızı girin.", "err"); return; }
  action = "enroll";
  enrollAttempts = [];
  $("enroll-counter").textContent = `Deneme: 0/${ENROLL_N}`;
  setStatus("Parolayı 10 kez yazın, her seferinde Enter'a basın.", "");
  recorder.reset();
  recorder.setEnabled(true);
});

$("login-start").addEventListener("click", () => {
  if (!$("login-user").value) { setStatus("Önce kayıt olun.", "err"); return; }
  action = "login";
  $("result").classList.add("hidden");
  setStatus("Parolayı bir kez yazın ve Enter'a basın.", "");
  recorder.reset();
  recorder.setEnabled(true);
});

$("mimic-play").addEventListener("click", async () => {
  const name = $("mimic-user").value;
  if (!name) { setStatus("Önce kayıt olun.", "err"); return; }
  const res = await fetch("/api/rhythm?name=" + encodeURIComponent(name));
  if (!res.ok) { setStatus("Ritim bulunamadı.", "err"); return; }
  recorder.setEnabled(false);
  playRhythm(keyboard, await res.json(), $("sound").checked);
});

$("mimic-start").addEventListener("click", () => {
  if (!$("mimic-user").value) { setStatus("Önce kayıt olun.", "err"); return; }
  action = "mimic";
  $("result").classList.add("hidden");
  setStatus("Hedefin ritmini taklit ederek yazın ve Enter'a basın.", "");
  recorder.reset();
  recorder.setEnabled(true);
});

// Where the threshold comes from (contract 9.17): shown under the result for the Q&A.
async function showThresholdNote() {
  const res = await fetch("/api/info");
  if (!res.ok) return;
  const info = await res.json();
  const source = info.source === "cmu_val" ? "CMU doğrulama kullanıcılarının EER eşiği"
    : info.source === "collected" ? "toplanan verinin EER eşiği" : info.source;
  $("threshold-note").textContent = `Eşik ${info.threshold.toFixed(3)}: ${source}.`;
}

refreshUsers();
showThresholdNote();