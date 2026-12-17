/* The site runs without a backend and works from a local checkout. */
"use strict";
const { datasets, extra, cases } = window.DREAM_DATA;
const $ = (selector) => document.querySelector(selector);
const github = "https://github.com/oosyh/DREAM";
const datasetKeys = ["ch_sims", "mosi", "mosei"];
const labels = datasetKeys.map((key) => datasets[key].label);
const regression = (metric) => ["MAE", "Corr"].includes(metric);
const digits = (metric) => (regression(metric) ? 3 : 2);
const fmt = (v, metric) => Number(v).toFixed(digits(metric));
const direction = (metric) => (metric === "MAE" ? " ↓" : " ↑");
const signed = (v) => (v > 0 ? "+" : "") + v.toFixed(2).replace("-", "−");
function choose(selector, options, active, onChange) {
  const holder = $(selector);
  holder.replaceChildren();
  options.forEach((name, index) => {
    const b = document.createElement("button");
    b.textContent = name;
    b.setAttribute("aria-pressed", String(index === active));
    b.addEventListener("click", () => {
      Array.from(holder.children).forEach((child, i) =>
        child.setAttribute("aria-pressed", String(i === index)),
      );
      onChange(index);
    });
    holder.append(b);
  });
}
const menu = $("#menu"),
  nav = $("#nav");
function menuState(open) {
  nav.classList.toggle("open", open);
  menu.setAttribute("aria-expanded", String(open));
  menu.textContent = open ? "Close" : "Menu";
}
menu.addEventListener("click", () => menuState(!nav.classList.contains("open")));
nav.addEventListener("click", () => menuState(false));
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") menuState(false);
});
document.addEventListener("click", (e) => {
  if (!e.target.closest("header")) menuState(false);
});

function renderTable(target, headers, rows, caption) {
  const title = (i) => headers[i + 1];
  const head = headers.map((key) => `<th scope="col">${key}</th>`).join("");
  const body = rows
    .map((row) => {
      if (typeof row === "string")
        return `<tr class="rowgroup"><th colspan="${headers.length}" scope="rowgroup">${row}</th></tr>`;
      const [name, ...nums] = row;
      const cells = nums
        .map((z, i) => {
          const metric = title(i).split(" ")[0];
          if (Array.isArray(z))
            return `<td>${fmt(z[0], metric)} <small>± ${fmt(z[1], metric)}</small></td>`;
          if (typeof z === "string") return `<td>${z}</td>`;
          return `<td>${["GFLOPs", "Latency"].includes(metric) ? z.toFixed(1) : fmt(z, metric)}</td>`;
        })
        .join("");
      return `<tr class="${name.startsWith("DREAM") ? "ours" : ""}"><th scope="row">${name}</th>${cells}</tr>`;
    })
    .join("");
  $(target).innerHTML =
    `<div class="scroll-table" tabindex="0" role="region" aria-label="${caption}"><table><caption class="sr-only">${caption}</caption><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
}

const chart = $("#chart"),
  chartSvg = $("#lines"),
  metricSelect = $("#metric"),
  pointer = $("#cursor"),
  tip = $("#tip");
let active = "ch_sims",
  column = 1,
  position = 5,
  plotting = null;
function changeData(i) {
  const previous = datasets[active].titles[column];
  active = datasetKeys[i];
  const d = datasets[active];
  let label = previous;
  if (i === 0) label = previous.replace(/[⁺⁻]/g, "");
  if (i !== 0 && ["F1", "Acc-2"].includes(previous)) label += "⁻";
  column = d.titles.indexOf(label);
  if (column < 0) column = i === 0 ? 1 : 2;
  metricSelect.replaceChildren();
  d.titles.forEach((key, j) =>
    metricSelect.add(new Option(key + (regression(key) ? "" : " (%)") + direction(key), String(j))),
  );
  metricSelect.value = String(column);
  draw();
}
function draw() {
  const d = datasets[active],
    metric = d.titles[column];
  const mean = d.rows.map((row) => row[column][0]),
    sd = d.rows.map((row) => row[column][1]),
    single = d.single.map((row) => row[column]);
  const high = mean.map((m, i) => m + sd[i]),
    low = mean.map((m, i) => m - sd[i]);
  const mn = Math.min(...low, ...single),
    mx = Math.max(...high, ...single);
  const small = chart.clientWidth < 550,
    W = chart.clientWidth,
    H = chart.clientHeight;
  if (W === 0 || H === 0) return;
  const L = small ? (regression(metric) ? 41 : 31) : 63,
    R = small ? 17 : 31,
    T = 17,
    B = H - 36;
  const step =
    [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10, 15, 20, 25, 50].find(
      (v) => v >= (mx - mn) / (small ? 4 : 5),
    ) || 50;
  const floor = Math.floor((mn - step * 0.17) / step) * step,
    ceil = Math.ceil((mx + step * 0.17) / step) * step;
  const x = (i) => L + ((W - L - R) * i) / 9,
    y = (v) => B - ((B - T) * (v - floor)) / (ceil - floor);
  plotting = { mean, sd, single, x, y, W, H, metric };
  let html = "";
  const stroke = (a, b, c, e, color, w = 1) =>
    `<line x1="${a}" y1="${b}" x2="${c}" y2="${e}" stroke="${color}" stroke-width="${w}"/>`;
  const label = (a, b, txt, align = "middle") =>
    `<text x="${a}" y="${b}" text-anchor="${align}" fill="#47546b" font-family="Inter, sans-serif" font-size="${small ? 11 : 14}">${txt}</text>`;
  for (let j = 0; j <= Math.round((ceil - floor) / step); j++) {
    let v = floor + j * step;
    html +=
      stroke(L, y(v), W - R, y(v), "#dbe1eb") +
      label(L - 9, y(v) + 4, Number(v.toFixed(3)).toString(), "end");
  }
  for (let i = 0; i < 10; i++) {
    html += stroke(x(i), T, x(i), B, "#e8edf3") + label(x(i), B + 23, i * 10 + (small ? "" : "%"));
  }
  const coords = (values) => values.map((z, i) => x(i) + "," + y(z));
  html += stroke(L, T, L, B, "#8491a8") + stroke(L, B, W - R, B, "#8491a8");
  html += `<polygon points="${coords(high).concat(coords(low).reverse()).join(" ")}" fill="#205ceb" fill-opacity=".105"/>`;
  for (let [arr, color] of [
    [single, "#535f74"],
    [mean, "#113cf5"],
  ]) {
    html += `<polyline fill="none" points="${coords(arr).join(" ")}" stroke="${color}" stroke-width="${small ? 1.75 : 2.25}" stroke-linejoin="round"/>`;
    arr.forEach(
      (z, i) =>
        (html += `<circle cx="${x(i)}" cy="${y(z)}" r="${small ? 3.3 : 5}" fill="white" stroke="${color}" stroke-width="${small ? 1.6 : 2.1}"/>`),
    );
  }
  html += `<g id="guide" visibility="hidden"><line x1="0" x2="0" y1="${T}" y2="${B}" stroke="#1c46d3" stroke-dasharray="4 4"/><circle r="5.4" fill="#143ef9" stroke="white" stroke-width="2"/></g>`;
  chartSvg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  chartSvg.innerHTML = html;
  tip.hidden = true;
  const avg = d.bench.at(-1)[column + 1],
    spread = d.sd[column];
  const metricNote =
    active !== "ch_sims" && /⁺|⁻/.test(metric)
      ? metric.endsWith("⁺")
        ? " Neutral targets are included."
        : " Neutral targets are excluded."
      : "";
  $("#plot-note").textContent =
    d.label + " · " + metric + ". " + (metric === "MAE" ? "Lower" : "Higher") + " is better." + metricNote;
  const readItem = (a, b, c) =>
    `<div><small>${a}</small><strong>${fmt(b, metric)} <span>± ${fmt(c, metric)}</span></strong></div>`;
  $("#readout").innerHTML =
    readItem("Complete input", mean[0], sd[0]) +
    readItem("Ten-rate mean", avg, spread) +
    readItem("90% missing", mean[9], sd[9]);
  renderTable(
    "#grid",
    ["Missing", metric + " mean", metric + " SD", metric + " seed 1111"],
    mean.map((m, i) => [i * 10 + "%", m, sd[i], single[i]]),
    d.label + " " + metric + " by missing rate",
  );
  pointer.setAttribute("aria-valuetext", pointLabel(position));
  if (document.activeElement === pointer) highlight(position);
}
function pointLabel(i) {
  const { metric, mean, sd, single } = plotting;
  return `${i * 10}% missing, ${metric} mean ${fmt(mean[i], metric)}, SD ${fmt(sd[i], metric)}, seed 1111 ${fmt(single[i], metric)}`;
}
function highlight(i) {
  if (!plotting) return;
  const { x, y, mean, sd, single, metric, W, H } = plotting;
  position = i;
  pointer.value = String(i);
  pointer.setAttribute("aria-valuetext", pointLabel(i));
  $("#guide").setAttribute("visibility", "visible");
  $("#guide").setAttribute("transform", `translate(${x(i)},0)`);
  $("#guide circle").setAttribute("cy", y(mean[i]));
  tip.innerHTML = `<b>${i * 10}% missing · ${metric}</b><br>Mean &nbsp; ${fmt(mean[i], metric)} ± ${fmt(sd[i], metric)}<br>Seed 1111 &nbsp; ${fmt(single[i], metric)}`;
  tip.hidden = false;
  let tx = i < 5 ? x(i) + 13 : x(i) - tip.offsetWidth - 13;
  tip.style.left = Math.max(0, Math.min(tx, W - tip.offsetWidth)) + "px";
  tip.style.top =
    Math.max(0, Math.min(y(mean[i]) - tip.offsetHeight / 2, H - tip.offsetHeight - 10)) + "px";
}
function hideTip() {
  tip.hidden = true;
  $("#guide")?.setAttribute("visibility", "hidden");
}
function readPointer(e) {
  const x = e.clientX - chart.getBoundingClientRect().left,
    left = plotting.x(0);
  highlight(Math.max(0, Math.min(9, Math.round((x - left) / (plotting.x(1) - left)))));
}
chart.addEventListener("pointermove", readPointer);
chart.addEventListener("pointerdown", readPointer);
// A tap can blur the keyboard control after pointerdown. Keep the tapped value visible.
chart.addEventListener("click", readPointer);
chart.addEventListener("pointerleave", (e) => {
  if (e.pointerType === "mouse") hideTip();
});
pointer.addEventListener("input", () => highlight(Number(pointer.value)));
pointer.addEventListener("focus", () => highlight(Number(pointer.value)));
pointer.addEventListener("blur", hideTip);
document.addEventListener("pointerdown", (e) => {
  if (!chart.contains(e.target)) hideTip();
});
metricSelect.addEventListener("change", () => {
  column = Number(metricSelect.value);
  draw();
});
$("#show-grid").addEventListener("click", (e) => {
  let g = $("#grid");
  g.hidden = !g.hidden;
  e.currentTarget.setAttribute("aria-expanded", String(!g.hidden));
  e.currentTarget.textContent = g.hidden ? "Show exact values" : "Hide exact values";
});
choose("#dataset", labels, 0, changeData);
changeData(0);
new ResizeObserver(draw).observe(chart);

const figure = $("#figure");
function zoom(on) {
  $(".figure-view").classList.toggle("large", on);
  $("#zoomButton").textContent = on ? "Fit diagram" : "Zoom in";
}
$("#enlarge").addEventListener("click", () => {
  figure.showModal();
  zoom(window.innerWidth < 740);
  $(".figure-view").scrollTo(0, 0);
});
$("#zoomButton").addEventListener("click", () => zoom(!$(".figure-view").classList.contains("large")));
$("#close").addEventListener("click", () => figure.close());
figure.addEventListener("click", (event) => {
  if (event.target === figure) figure.close();
});

let caseIndex = 0,
  condition = "masked";
function renderExample() {
  const item = cases[caseIndex],
    row = item[condition],
    masked = condition === "masked";
  const peak = Math.max(...row.score.filter((v, i) => row.tokens[i] !== "[UNK]"));
  $("#words").innerHTML = item.words
    .map((word, i) => {
      if (row.tokens[i] === "[UNK]")
        return `<span class="token erased" aria-label="Masked word" role="img" style="width:${Math.max(1, word.length * 0.48)}em"></span>`;
      return `<span class="token ${row.score[i] === peak ? "peak" : ""}" title="Finest-scale score ${row.score[i].toFixed(4)}">${word}</span>`;
    })
    .join(" ");
  $("#explainer").textContent = masked
    ? item.desc
    : "All three streams are observed. Switch to 50% missing to see which cues remain and how the prediction changes.";
  $("#traces").innerHTML = ["audio", "vision"]
    .map((key) => {
      const v = row[key],
        name = key === "audio" ? "Audio" : "Vision";
      const bars = v.bins
        .map(
          (val, i) =>
            `<i class="${val === v.peak ? "high" : ""}" title="Bin ${i + 1} · ${val === null ? "No observed frames" : val.toFixed(4)}" style="height:${val === null ? 0 : (100 * val) / v.peak}%"></i>`,
        )
        .join("");
      return `<div class="trace"><span>${name}</span><div class="strip" role="img" aria-label="${name} peaks at frame ${v.frame} of ${v.length}">${bars}</div><small>Peak ${v.frame} / ${v.length} frames</small></div>`;
    })
    .join("");
  const score = (name, v, cls = "") =>
    `<div class="score-row ${cls}"><div>${name}<small>${v < 0 ? "Negative" : "Positive"}</small></div><strong>${signed(v)}</strong></div>`;
  $("#predictions").innerHTML =
    `<h3>MOSI · ${masked ? "50% missing" : "Complete input"}</h3>` +
    score("Human rating", row.true) +
    (masked ? score("Summary only", item.baseline) : "") +
    score("DREAM", row.pred, "model-score");
}
choose(
  "#case-menu",
  cases.map((c) => c.title),
  0,
  (i) => {
    caseIndex = i;
    renderExample();
  },
);
choose("#missing", ["Complete", "50% missing"], 1, (i) => {
  condition = i ? "masked" : "complete";
  renderExample();
});
renderExample();

function bench(idx) {
  $("#bench-context").replaceChildren();
  let headers, rows, note;
  const titles = (key) => datasets[key].titles.map((m) => m + direction(m));
  const group = (arr, width, names) =>
    names.flatMap((name, i) => [name, ...arr.slice(i * width, (i + 1) * width)]);
  switch (idx) {
    case 0: {
      $("#bench-context").innerHTML =
        '<div class="line-label"><h3>Ten-rate averages</h3><div class="switch mini" id="table-dataset" role="group" aria-label="Benchmark dataset"></div></div>';
      const change = (i) => {
        const k = datasetKeys[i],
          d = datasets[k];
        const full = [
          "DREAM",
          ...d.bench
            .at(-1)
            .slice(1)
            .map((x, j) => [x, d.sd[j]]),
        ];
        renderTable(
          "#bench-table",
          ["Method", ...titles(k)],
          [...d.bench.slice(0, -1), full],
          d.label + " main results",
        );
        $("#bench-note").textContent =
          "Each DREAM seed averages the ten missing rates. We report the mean and sample SD of those three averages. Classification scores are percentages." +
          (i === 0 ? "" : " The ⁻ and ⁺ variants exclude and include neutral targets, respectively.") +
          (i === 2 ? " The validation-selected offset is +0.05." : "");
      };
      const i = datasetKeys.indexOf(active);
      choose("#table-dataset", labels, i, change);
      change(i);
      return;
    }
    case 1:
      headers = ["MOSI", ...titles("mosi")];
      rows = extra.ablation;
      note =
        "Table 4 reports these MOSI controls. The table above shows means across three seeds. Shuffling the damage targets keeps the erasures fixed and breaks the link between a region and its measured task cost.";
      break;
    case 2:
      headers = ["Method", "Acc-2⁻ ↑", "Acc-2⁺ ↑", "F1⁻ ↑", "F1⁺ ↑", "Acc-7 ↑", "MAE ↓", "Corr ↑"];
      rows = group(extra.asr, 4, ["SpeechBrain · 37.54% WER", "IBM · 29.70% WER", "iFlytek · 23.91% WER"]);
      note =
        "MOSI with real ASR transcripts from SWRM. Methods are retrained for each transcript source and tested without further erasures. WER is the word error rate. DREAM leads all seven metrics on SpeechBrain, the noisiest source.";
      break;
    case 3:
      headers = ["Method", ...titles("ch_sims")];
      rows = group(
        extra.raw,
        3,
        ["Contiguous", "Random"].flatMap((t) =>
          [30, 50, 70].map((x) => t + " text deletion · " + x + "% severity"),
        ),
      );
      note =
        "CH-SIMS with joint video blackouts, audio noise and text deletion before feature extraction. No retraining or extra feature masking. DREAM averages three seeds. RECAP and MIDAS use seed 1111.";
      break;
    case 4:
      headers = ["Method", "Acc-2 ↑", "F1 ↑", "MAE ↓", "GFLOPs ↓", "Latency (ms) ↓"];
      rows = group(extra.lite, 2, ["MOSI", "MOSEI", "CH-SIMS"]);
      note =
        "DREAM-Lite uses lightweight dilated depthwise convolutions for audio and vision aggregation. Inference uses a batch of 32 on an RTX 3090. English binary scores exclude neutral targets. Only the full DREAM checkpoints are released here.";
      break;
  }
  renderTable(
    "#bench-table",
    headers,
    rows,
    ["Main results", "MOSI ablations", "ASR corruption", "Raw-signal corruption", "DREAM-Lite efficiency"][
      idx
    ],
  );
  $("#bench-note").textContent = note;
}
choose("#bench-menu", ["Main results", "Ablations", "ASR noise", "Raw signals", "DREAM-Lite"], 0, bench);
bench(0);
const links = window.DREAM_MODELS || {};
$("#downloads").innerHTML = ["mosi", "mosei", "ch_sims"]
  .map((id) => {
    const info = links[id];
    if (!info) return "";
    const label = datasets[id].label;
    const url = info.url || github + "#checkpoints";
    return `<article class="model"><h3>${label}</h3><div class="model-text"><p>Epoch ${info.epoch} &nbsp;·&nbsp; ${(info.bytes / 1000000).toFixed(1)} MB &nbsp;·&nbsp; Safetensors</p><details><summary>SHA-256 and command</summary><code>${info.sha256}</code><code>python run.py --phase evaluate --config configs/${id}.json --checkpoint weights/${info.filename} --run-dir runs/${id}-1111</code></details></div><a href="${url}" class="btn" aria-label="${info.url ? "Download" : "View instructions for"} ${label}"><svg aria-hidden="true"><use href="#download"/></svg>${info.url ? "Download" : "Guide"}</a></article>`;
  })
  .join("");
$("#copy-bib").addEventListener("click", async () => {
  const button = $("#copy-bib span"),
    source = $("#bib");
  try {
    await navigator.clipboard.writeText(source.textContent);
    button.textContent = "Copied";
  } catch {
    const range = document.createRange();
    range.selectNodeContents(source);
    window.getSelection().removeAllRanges();
    window.getSelection().addRange(range);
    button.textContent = document.execCommand("copy") ? "Copied" : "Select and copy";
  }
  setTimeout(() => {
    button.textContent = "Copy BibTeX";
  }, 2500);
});
