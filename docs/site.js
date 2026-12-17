"use strict";

const $ = (selector) => document.querySelector(selector);
const { plots, examples } = window.DREAM_DATA;
const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");
const icon = (name) => '<svg aria-hidden="true"><use href="#' + name + '"/></svg>';
const pct = (i) => i * 10 + "%";
const signed = (v) =>
  (v < 0 ? "−" : v > 0 ? "+" : "") +
  Math.abs(v).toFixed(Math.abs(v) >= 0.005 || v === 0 ? 2 : Math.abs(v) < 0.001 ? 4 : 3);

function choose(id, onSelect) {
  const buttons = [...$(id).querySelectorAll("button")];
  buttons.forEach((button, i) => {
    button.onclick = () => {
      buttons.forEach((other, j) => other.setAttribute("aria-pressed", i === j));
      onSelect(i);
    };
    button.onkeydown = (event) => {
      if (event.key !== "ArrowRight" && event.key !== "ArrowLeft") return;
      event.preventDefault();
      const next = (i + (event.key === "ArrowRight" ? 1 : -1) + buttons.length) % buttons.length;
      buttons[next].focus();
      buttons[next].click();
    };
  });
}

// Keep the current chapter visible in the navigation, including short last sections.
const links = [...document.querySelectorAll("nav a")];
function indicateChapter() {
  const threshold = Math.min(innerHeight * 0.36, 285);
  const atEnd = innerHeight + scrollY >= document.documentElement.scrollHeight - 4;
  // On a tall tablet the two last anchors can share the same scroll position.
  const target = links.find((a) => a.hash === location.hash);
  const inView = target && $(target.hash).getBoundingClientRect().top >= $("header").offsetHeight - 5;
  const active = atEnd
    ? inView
      ? target
      : links.at(-1)
    : links.filter((a) => $(a.hash).getBoundingClientRect().top <= threshold).at(-1) || links[0];
  for (const link of links) {
    if (link === active) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
  }
}
addEventListener("scroll", indicateChapter, { passive: true });
addEventListener("resize", indicateChapter);
addEventListener("load", indicateChapter);
addEventListener("hashchange", indicateChapter);

function openDialog(id) {
  stopSweep();
  $(id).showModal();
}
for (const d of document.querySelectorAll("dialog")) {
  d.querySelector(".dismiss").onclick = () => d.close();
  d.addEventListener("click", (event) => {
    const box = d.getBoundingClientRect();
    if (
      event.target === d &&
      (event.clientX < box.left ||
        event.clientX > box.right ||
        event.clientY < box.top ||
        event.clientY > box.bottom)
    )
      d.close();
  });
}
$("#cite").onclick = () => {
  $("#copy-bib span").textContent = "Copy BibTeX";
  openDialog("#bib-dialog");
};
$("#copy-bib").onclick = async () => {
  try {
    await navigator.clipboard.writeText($("#bib").textContent.trim());
    $("#copy-bib span").textContent = "Copied";
  } catch {
    const range = document.createRange();
    range.selectNodeContents($("#bib"));
    const selection = getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    $("#copy-bib span").textContent = "Selected — copy manually";
  }
};
$("#show-diagram").onclick = () => openDialog("#diagram-dialog");

for (const [i, key] of ["mosi", "mosei", "ch_sims"].entries()) {
  const label = plots.main[i][0];
  const model = window.DREAM_MODELS[key];
  const a = document.createElement("a");
  a.className = "model";
  a.href = model.url;
  a.setAttribute("aria-label", "Download the DREAM " + label + " checkpoint from Google Drive");
  a.innerHTML =
    "<strong>" +
    label +
    "</strong><span>" +
    (model.bytes / 1e6).toFixed(1) +
    " MB</span>" +
    icon("download");
  $("#downloads").append(a);
}

// Keep the printed values in the SVG so all results are visible without hovering.
const blue = "#103af0",
  muted = "#64728b",
  grid = "#dce2ed";
function label(x, y, value, anchor = "middle", color = "#303d53", bold = false) {
  return (
    '<text x="' +
    x +
    '" y="' +
    y +
    '" text-anchor="' +
    anchor +
    '" fill="' +
    color +
    '" font-weight="' +
    (bold ? 660 : 480) +
    '">' +
    value +
    "</text>"
  );
}
function line(x1, y1, x2, y2, color = grid, width = 1) {
  return (
    '<line x1="' +
    x1 +
    '" y1="' +
    y1 +
    '" x2="' +
    x2 +
    '" y2="' +
    y2 +
    '" stroke="' +
    color +
    '" stroke-width="' +
    width +
    '"/>'
  );
}
function dot(x, y, color) {
  return '<circle cx="' + x + '" cy="' + y + '" r="5" fill="' + color + '"/>';
}
function chart(id, title, description, rows, body) {
  const svg = $(id);
  svg.setAttribute("viewBox", "0 0 360 208");
  svg.setAttribute(
    "aria-label",
    description + " " + rows.map((r) => r[0] + ", " + r[1] + " versus " + r[2]).join(". "),
  );
  svg.innerHTML = label(0, 15, title, "start", muted, true) + body;
}
function mainChart() {
  const x = (value) => 117 + (value - 70) * 22;
  const body = plots.main
    .map(([name, base, dream], i) => {
      const y = 52 + i * 60;
      return (
        label(0, y + 5, name, "start") +
        line(x(base), y, x(dream), y, "#a7bdfb", 3) +
        dot(x(base), y, muted) +
        dot(x(dream), y, blue) +
        label(x(base) - 10, y + 5, base.toFixed(2), "end", muted) +
        label(x(dream) + 10, y + 5, dream.toFixed(2), "start", blue, true)
      );
    })
    .join("");
  chart(
    "#main-plot",
    "Mean F1 (%) ↑",
    "Mean F1 across missing rates, MIDAS versus DREAM.",
    plots.main,
    body,
  );
}
function liteChart() {
  const height = (v) => v * 1.64;
  let body = line(0, 171, 360, 171);
  plots.lite.forEach(([name, base, lite], i) => {
    const x = 60 + i * 120;
    [base, lite].forEach((v, k) => {
      const top = 171 - height(v),
        center = x + (k ? 22 : -22);
      body +=
        '<rect x="' +
        (center - 18) +
        '" y="' +
        top +
        '" width="36" height="' +
        height(v) +
        '" fill="' +
        (k ? blue : "#abb8ce") +
        '"/>';
      body += label(center, top - 8, v.toFixed(1), "middle", k ? blue : muted, Boolean(k));
    });
    body += label(x, 198, name);
  });
  chart(
    "#lite-plot",
    "Latency (ms) ↓",
    "Milliseconds per batch, MIDAS versus DREAM-Lite.",
    plots.lite,
    body,
  );
}
function noiseChart() {
  const x = (i) => 32 + i * 148,
    y = (v) => 52 + (79 - v) * 8;
  let body = [52, 111.5, 171].map((v) => line(0, v, 360, v)).join("");
  for (const k of [1, 2]) {
    const color = k === 1 ? muted : blue;
    plots.noise.forEach((row, i) => {
      const top = y(row[k]);
      if (i) body += line(x(i - 1), y(plots.noise[i - 1][k]), x(i), top, color, k === 1 ? 2 : 3);
      body +=
        dot(x(i), top, color) +
        label(x(i), top + (k === 1 ? 23 : -12), row[k].toFixed(2), "middle", color, k === 2);
      if (k === 1) body += label(x(i), 198, row[0]);
    });
  }
  chart(
    "#raw-plot",
    "F1 (%) by corruption level",
    "CH-SIMS F1 with video blackout, audio noise and contiguous text deletion, MIDAS versus DREAM.",
    plots.noise,
    body,
  );
}
mainChart();
liteChart();
noiseChart();

// Every transcript edit indexes an actual MOSI forward pass. Changing the
// rate reloads the preset for all three streams, including the word mask.
let clip = examples[0],
  rate = 1,
  mask = clip.rates[rate].mask,
  timer = null;
const slider = $("#rate"),
  sweep = $("#sweep");
for (let i = 0; i < 10; i++) {
  const tick = document.createElement("span");
  tick.textContent = pct(i);
  tick.style.left = (i * 100) / 9 + "%";
  $("#ticks").append(tick);
}
for (let i = -3; i <= 3; i++) {
  const tick = document.createElement("span");
  tick.className = "axis-tick";
  tick.textContent = i < 0 ? "−" + Math.abs(i) : i > 0 ? "+" + i : "0";
  tick.style.left = ((i + 3) * 100) / 6 + "%";
  $(".axis").append(tick);
}
function pin(id, x) {
  $(id).style.left = ((x + 3) * 100) / 6 + "%";
}
function showPrediction() {
  const row = clip.rates[rate];
  const score = row.scores[mask];
  const edited = row.mask !== mask;
  $("#custom").hidden = !edited;
  $("#rate-label").textContent = edited ? "Audio + vision" : "Missing rate";
  slider.setAttribute(
    "aria-valuetext",
    pct(rate) + (edited ? " for audio and vision, text edited" : " preset"),
  );
  $("#transcript")
    .querySelectorAll("button")
    .forEach((button, i) => {
      const visible = Boolean(mask & (1 << i));
      button.setAttribute("aria-pressed", visible);
      button.title = (visible ? "Hide " : "Restore ") + clip.words[i];
    });
  const suggestion = [3, 4, 3][examples.indexOf(clip)];
  const action = mask & (1 << suggestion) ? "Hide" : "Restore";
  const hint = $("#hint");
  hint.textContent = action + " “" + clip.words[suggestion] + "”";
  hint.onclick = () => $("#transcript").children[suggestion].click();
  const value = $("#score");
  value.classList.toggle("compact", Math.abs(score) < 0.005);
  if (value.textContent !== signed(score) && !reduced.matches) {
    value.getAnimations().forEach((a) => a.cancel());
    value.animate(
      [
        { opacity: 0.56, transform: "translateY(4px)" },
        { opacity: 1, transform: "translateY(0)" },
      ],
      { duration: 210, easing: "ease-out" },
    );
  }
  value.textContent = signed(score);
  $("#polarity").textContent = score > 0 ? "Positive" : score < 0 ? "Negative" : "Neutral";
  pin("#pin", score);
}
function setRate(next) {
  rate = next;
  const row = clip.rates[rate];
  mask = row.mask;
  slider.value = rate;
  slider.style.setProperty("--fill", (rate * 100) / 9 + "%");
  [...$("#ticks").children].forEach((tick, i) => tick.classList.toggle("on", i === rate));
  for (const key of ["audio", "vision"]) {
    const frames = $("#" + key);
    const values = row[key];
    const count = values.filter((v) => v !== null).length;
    frames.setAttribute("aria-label", count + " of " + values.length + " frames present");
    const max = Math.max(...clip.rates.flatMap((r) => r[key]));
    values.forEach((v, i) => {
      const bar = frames.children[i];
      bar.style.height = v === null ? "19%" : 10 + (90 * v) / max + "%";
      bar.classList.toggle("missing", v === null);
    });
  }
  showPrediction();
}
function selectClip(index) {
  stopSweep();
  clip = examples[index];
  const text = $("#transcript");
  text.replaceChildren();
  clip.words.forEach((word, i) => {
    const button = document.createElement("button");
    button.textContent = word;
    button.onclick = () => {
      stopSweep();
      mask ^= 1 << i;
      showPrediction();
    };
    text.append(button);
  });
  for (const key of ["audio", "vision"]) {
    const frames = $("#" + key);
    frames.replaceChildren(...clip.rates[0][key].map(() => document.createElement("i")));
  }
  const all = clip.rates[0].scores.at(-1);
  $("#original").textContent = signed(all);
  $("#human").textContent = signed(clip.rating);
  pin("#human-pin", clip.rating);
  pin("#full-pin", all);
  setRate(rate);
}
function stopSweep() {
  if (timer === null) return;
  clearInterval(timer);
  timer = null;
  sweep.innerHTML = icon("play");
  sweep.setAttribute("aria-label", "Play missing rates");
}
sweep.onclick = () => {
  if (timer !== null) {
    stopSweep();
    return;
  }
  if (rate === 9 || clip.rates[rate].mask !== mask) setRate(0);
  sweep.innerHTML = icon("pause");
  sweep.setAttribute("aria-label", "Pause missing rates");
  timer = setInterval(() => {
    setRate(rate + 1);
    if (rate === 9) stopSweep();
  }, 1200);
};
slider.oninput = () => {
  stopSweep();
  setRate(Number(slider.value));
};
$("#reset").onclick = () => {
  stopSweep();
  setRate(0);
};
document.addEventListener("visibilitychange", () => {
  if (document.hidden) stopSweep();
});
new IntersectionObserver(([entry]) => {
  if (!entry.isIntersecting) stopSweep();
}).observe($("#examples"));
choose("#cases", selectClip);
selectClip(0);
