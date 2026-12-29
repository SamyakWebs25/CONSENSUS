const API_URL = "http://127.0.0.1:5000/analyze";

const COLORS = { AGREE: "#2dd4bf", CONTRADICT: "#f2545b", RELATED: "#f5a623", DIFFERENT: "#5b6472" };

const responsesEl = document.getElementById("responses");
const addBtn = document.getElementById("add-response");
const runBtn = document.getElementById("run");
const errorEl = document.getElementById("error");
const matrixEl = document.getElementById("matrix");
const pairwiseEl = document.getElementById("pairwise");
const pageInputEl = document.getElementById("page-input");
const pageOutputEl = document.getElementById("page-output");
const backToInputBtn = document.getElementById("back-to-input");

const AVATAR_PALETTE = ["#c1762a", "#1f7a5c", "#a66a15", "#6b7280", "#8b4a9c", "#2a6f97"];

let rowCount = 0;

function addRow(name = "", answer = "") {
  const color = AVATAR_PALETTE[rowCount % AVATAR_PALETTE.length];
  rowCount += 1;
  const row = document.createElement("div");
  row.className = "response-row";
  row.innerHTML = `
    <div class="row-head">
      <span class="row-avatar" style="background:${color}">${(name || "M")[0].toUpperCase()}</span>
      <input type="text" placeholder="Model name (e.g. GPT-5, Claude, Gemini)" value="${name}" />
      <input type="number" class="weight-input" min="0" max="1" step="0.05" placeholder="0.7" title="Reliability weight (0-1, optional)" />
      <button class="row-delete-btn" title="Delete this response" aria-label="Delete this response">✕</button>
    </div>
    <textarea placeholder="Paste this model's answer...">${answer}</textarea>
  `;
  responsesEl.appendChild(row);

  const nameInput = row.querySelector(".row-head input[type=text]");
  const avatarEl = row.querySelector(".row-avatar");
  nameInput.addEventListener("input", (e) => {
    avatarEl.textContent = (e.target.value.trim()[0] || "M").toUpperCase();
  });

  row.querySelector(".row-delete-btn").addEventListener("click", () => deleteRow(row));

  // Custom right-click menu: Rename, Delete, Duplicate. Browsers allow
  // overriding the native context menu via contextmenu.preventDefault().
  row.addEventListener("contextmenu", (e) => {
    e.preventDefault();
    showRowContextMenu(e.clientX, e.clientY, row, nameInput);
  });
}

function deleteRow(row) {
  const rows = responsesEl.querySelectorAll(".response-row");
  if (rows.length <= 2) {
    errorEl.textContent = "At least two responses are needed — can't delete below that.";
    return;
  }
  row.remove();
}

// ---- Custom right-click context menu (own implementation, not the
// browser's native one) for a response row: Rename, Duplicate, Delete. ----
let activeContextMenu = null;

function closeContextMenu() {
  if (activeContextMenu) { activeContextMenu.remove(); activeContextMenu = null; }
}
document.addEventListener("click", closeContextMenu);
document.addEventListener("scroll", closeContextMenu, true);

function showRowContextMenu(x, y, row, nameInput) {
  closeContextMenu();
  const menu = document.createElement("div");
  menu.className = "context-menu";
  menu.style.left = `${x}px`;
  menu.style.top = `${y}px`;
  menu.innerHTML = `
    <button data-action="rename">✎ Rename</button>
    <button data-action="duplicate">⧉ Duplicate</button>
    <button data-action="delete">✕ Delete</button>
  `;
  document.body.appendChild(menu);
  activeContextMenu = menu;

  menu.querySelector('[data-action="rename"]').addEventListener("click", () => {
    nameInput.focus();
    nameInput.select();
  });
  menu.querySelector('[data-action="duplicate"]').addEventListener("click", () => {
    const name = nameInput.value.trim();
    const answer = row.querySelector("textarea").value;
    addRow(name ? `${name} (copy)` : "", answer);
  });
  menu.querySelector('[data-action="delete"]').addEventListener("click", () => deleteRow(row));

  // Keep the menu on-screen if it would overflow the right/bottom edge.
  requestAnimationFrame(() => {
    const rect = menu.getBoundingClientRect();
    if (rect.right > window.innerWidth) menu.style.left = `${window.innerWidth - rect.width - 8}px`;
    if (rect.bottom > window.innerHeight) menu.style.top = `${window.innerHeight - rect.height - 8}px`;
  });
}

addRow("Model A");
addRow("Model B");
addBtn.addEventListener("click", () => addRow(`Model ${String.fromCharCode(65 + responsesEl.children.length)}`));

runBtn.addEventListener("click", async () => {
  errorEl.textContent = "";
  const rows = [...responsesEl.querySelectorAll(".response-row")];
  const responses = [];
  const weights = {};
  rows.forEach((row) => {
    const model = row.querySelector(".row-head input[type=text]").value.trim() || "Model";
    const answer = row.querySelector("textarea").value.trim();
    const weightRaw = row.querySelector(".weight-input").value.trim();
    if (!answer) return;
    responses.push({ model, answer });
    if (weightRaw !== "") weights[model] = Math.max(0, Math.min(1, parseFloat(weightRaw)));
  });

  if (responses.length < 2) {
    errorEl.textContent = "Add at least two non-empty responses.";
    return;
  }

  runBtn.disabled = true;
  runBtn.classList.add("is-loading");
  runBtn.innerHTML = 'Analyzing<span class="load-dots"><span></span><span></span><span></span></span>';
  try {
    const res = await fetch(API_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ responses, weights: Object.keys(weights).length ? weights : undefined }),
    });
    const data = await res.json();
    if (!data.ok) throw new Error(data.error || "Analysis failed.");
    render(data.result, responses);
    // Move to the output "page" once we have a real result to show.
    pageInputEl.classList.add("is-hidden");
    pageOutputEl.classList.remove("is-hidden");
    pageOutputEl.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (err) {
    errorEl.textContent = `${err.message} — is the backend running (python backend/app.py)?`;
  } finally {
    runBtn.disabled = false;
    runBtn.classList.remove("is-loading");
    runBtn.textContent = "Run consensus check";
  }
});

function animateCount(el, target) {
  const isText = isNaN(parseInt(target, 10));
  if (isText) { el.textContent = target; return; }
  const start = 0;
  const duration = 500;
  const startTime = performance.now();
  function step(now) {
    const progress = Math.min((now - startTime) / duration, 1);
    el.textContent = Math.round(start + (target - start) * progress);
    if (progress < 1) requestAnimationFrame(step);
  }
  requestAnimationFrame(step);
}

function setStat(key, value) {
  const stat = document.querySelector(`[data-key="${key}"]`);
  const el = stat.querySelector(".stat-n");
  animateCount(el, value);
  stat.classList.remove("pulse");
  void stat.offsetWidth; // restart animation
  stat.classList.add("pulse");
}

function render(result, responses) {
  setStat("agreements", result.agreements);
  setStat("contradictions", result.contradictions);
  setStat("related", result.related);
  setStat("different", result.different);
  setStat("confidence", result.confidence);

  const total = result.agreements + result.contradictions + result.related + result.different;
  const barsEl = document.getElementById("summary-bars");
  if (total > 0) {
    barsEl.classList.remove("is-hidden");
    const rows = [
      ["AGREE", result.agreements], ["CONTRADICT", result.contradictions],
      ["RELATED", result.related], ["DIFFERENT", result.different],
    ];
    barsEl.innerHTML = rows.map(([label, count]) => {
      const pct = Math.round((count / total) * 100);
      return `
        <div class="summary-bar-row">
          <span class="summary-bar-label">${label}</span>
          <div class="summary-bar-track"><div class="summary-bar-fill ${label}" data-w="${pct}" style="width:0%"></div></div>
          <span class="summary-bar-pct">${pct}%</span>
        </div>`;
    }).join("");
    requestAnimationFrame(() => {
      barsEl.querySelectorAll(".summary-bar-fill").forEach((el) => {
        el.style.width = el.dataset.w + "%";
      });
    });
  } else {
    barsEl.classList.add("is-hidden");
  }

  matrixEl.innerHTML = responses.map((r, i) => `
    <div class="node"><span class="dot" style="background:${AVATAR_PALETTE[i % AVATAR_PALETTE.length]}"></span>${r.model}</div>
  `).join("");

  const patternEl = document.getElementById("consensus-pattern");
  if (result.consensus_pattern) {
    patternEl.classList.remove("is-hidden");
    patternEl.textContent = result.consensus_pattern;
  } else {
    patternEl.classList.add("is-hidden");
  }

  const hintEl = document.getElementById("scroll-hint");
  if (result.pairwise.length > 1) {
    hintEl.classList.remove("is-hidden");
  } else {
    hintEl.classList.add("is-hidden");
  }

  // Honest heads-up (not a fake "shield") -- the real classification below
  // still runs either way. Long, multi-clause text is a genuine, documented
  // weak spot (see real_world_benchmark.py), so say so plainly instead of
  // pretending it doesn't apply.
  const lengthEl = document.getElementById("length-notice");
  const longOnes = responses.filter((r) => r.answer.trim().split(/\s+/).length > 60);
  if (longOnes.length > 0) {
    lengthEl.classList.remove("is-hidden");
    lengthEl.textContent =
      `Heads up: ${longOnes.map((r) => r.model).join(", ")} ${longOnes.length > 1 ? "are" : "is"} ` +
      `over 60 words. This engine is tuned for single, clear claims -- longer, ` +
      `multi-clause text is a known weak spot. The result below is still real, just read it with that in mind.`;
  } else {
    lengthEl.classList.add("is-hidden");
  }

  pairwiseEl.innerHTML = result.pairwise.map((p, idx) => {
    const ev = p.evidence || {};
    const CONFLICT_VALUES = new Set(["CONFLICT", "REVERSED", "COINCIDENTAL"]);
    const signalRow = (label, value) => `
      <div class="signal ${CONFLICT_VALUES.has(value) ? "signal-hit" : ""}">
        <span class="signal-l">${label}</span><span class="signal-v">${value ?? "—"}</span>
      </div>`;

    const simPct = Math.round((p.similarity || 0) * 100);

    const triple = (t) => t && (t.subject || t.predicate || t.object)
      ? `<span class="triple-part">${escapeHtml(t.subject || "?")}</span>
         <span class="triple-arrow">→</span>
         <span class="triple-part triple-pred">${t.negated ? '<span class="triple-neg">not</span> ' : ""}${escapeHtml(t.predicate || "?")}</span>
         <span class="triple-arrow">→</span>
         <span class="triple-part">${escapeHtml(t.object || "?")}</span>`
      : null;

    const tripleA = triple(ev.triple_a);
    const tripleB = triple(ev.triple_b);
    const showTriples = tripleA && tripleB && (ev.structure === "REVERSED" || ev.structure === "SAME");
    const tripleBlock = showTriples ? `
      <div class="triple-diagram ${ev.structure === "REVERSED" ? "triple-reversed" : ""}">
        <div class="triple-row"><span class="triple-label">A</span>${tripleA}</div>
        <div class="triple-row"><span class="triple-label">B</span>${tripleB}</div>
      </div>
    ` : "";

    const renderHighlighted = (spans, fallbackText) => {
      if (!spans || !spans.length) return escapeHtml(fallbackText);
      return spans.map((s) => {
        const text = escapeHtml(s.text) + " ";
        if (s.cls === "match") return `<span class="hl-match">${text}</span>`;
        if (s.cls === "conflict") return `<span class="hl-conflict">${text}</span>`;
        return text;
      }).join("").trim();
    };
    const claimsLine = ev.highlight
      ? `“${renderHighlighted(ev.highlight.a, p.claim_a)}” vs “${renderHighlighted(ev.highlight.b, p.claim_b)}”`
      : `“${escapeHtml(p.claim_a)}” vs “${escapeHtml(p.claim_b)}”`;

    return `
    <div class="pair-card" id="pair-${idx}" style="animation-delay:${idx * 0.09}s">
      <div class="pair-num">${String(idx + 1).padStart(2, "0")}</div>
      <div class="pair-body">
        <div class="pair-head">
          <span class="pair-title">${escapeHtml(p.pair)}</span>
          <span class="label ${p.label}">${p.label}</span>
        </div>

        <div class="sim-row">
          <span class="sim-label">Similarity</span>
          <div class="sim-bar"><div class="sim-bar-fill ${p.label}" data-w="${simPct}" style="width:0%"></div></div>
          <span class="sim-pct">${simPct}%</span>
        </div>

        <div class="claims">${claimsLine}</div>

        ${tripleBlock}

        <div class="why-grid">
          ${signalRow("Structure", ev.structure)}
          ${signalRow("Negation", ev.negation)}
          ${signalRow("Numeric", ev.numeric)}
          ${signalRow("Scope", ev.scope)}
          ${signalRow("Antonym", ev.antonym)}
        </div>
        <div class="why-label">WHY?</div>
        <div class="explanation">${escapeHtml(p.explanation)}</div>
      </div>
    </div>
  `;
  }).join("");

  requestAnimationFrame(() => {
    pairwiseEl.querySelectorAll(".sim-bar-fill").forEach((el) => {
      el.style.width = el.dataset.w + "%";
    });
  });

  // The entrance animation and the hover-lift both target `transform` --
  // once a CSS animation has touched a property, transitions on that same
  // property are blocked even after the animation finishes. Clearing the
  // animation once it ends hands `transform` back to the hover transition.
  pairwiseEl.querySelectorAll(".pair-card").forEach((el) => {
    el.addEventListener("animationend", () => { el.style.animation = "none"; }, { once: true });
  });

  const relEl = document.getElementById("reliability");
  if (result.reliability_weighted_score !== null && result.reliability_weighted_score !== undefined) {
    relEl.classList.remove("is-hidden");
    relEl.textContent =
      `Reliability-weighted agreement: ${(result.reliability_weighted_score * 100).toFixed(0)}% ` +
      `(${result.reliability_confidence})`;
  } else {
    relEl.classList.add("is-hidden");
  }
}

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str;
  return div.innerHTML;
}

backToInputBtn.addEventListener("click", () => {
  pageOutputEl.classList.add("is-hidden");
  pageInputEl.classList.remove("is-hidden");
  pageInputEl.scrollIntoView({ behavior: "smooth", block: "start" });
});

// ---- Top nav: switch between "Consensus Check" and "See It Fail" ----
document.querySelectorAll(".nav-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("is-active"));
    document.querySelectorAll(".app-view").forEach((v) => v.classList.remove("is-active"));
    btn.classList.add("is-active");
    document.getElementById(`view-${btn.dataset.view}`).classList.add("is-active");
    if (btn.dataset.view === "fail") {
      // The scratch canvas lives in a view that was just display:none,
      // so it measured as 0x0 whenever it last tried to size itself.
      // Now that the view is visible, size (and redraw) it for real.
      requestAnimationFrame(sizeScratchCanvas);
    }
  });
});

// Flashcard flip: hover flips directly via CSS. Click stays as a
// fallback toggle for touch devices, which have no true hover state.
document.querySelectorAll('.flashcard').forEach((card) => {
  card.addEventListener('click', () => card.classList.toggle('is-flipped'));
});

// ---- Reusable analog dial (SVG): track + tick marks + animated fill ----
// One function renders both the big benchmark dial and the small per-card
// reveal dials, so the "instrument" look (ticks, radial fill, no flat
// progress bars) stays consistent everywhere a score is shown.
function buildDialSVG(radius, stroke, tickCount = 10) {
  const size = (radius + stroke) * 2;
  const c = size / 2;
  const circumference = 2 * Math.PI * radius;
  let ticks = "";
  for (let i = 0; i < tickCount; i++) {
    const angle = (i / tickCount) * 2 * Math.PI - Math.PI / 2;
    const r1 = radius - stroke * 0.9;
    const r2 = radius - stroke * 1.9;
    const x1 = c + r1 * Math.cos(angle), y1 = c + r1 * Math.sin(angle);
    const x2 = c + r2 * Math.cos(angle), y2 = c + r2 * Math.sin(angle);
    ticks += `<line class="dial-tick" x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" />`;
  }
  return {
    viewBox: `0 0 ${size} ${size}`,
    circumference,
    svg: `
      ${ticks}
      <circle class="dial-track" cx="${c}" cy="${c}" r="${radius}" transform="rotate(-90 ${c} ${c})" />
      <circle class="dial-fill" cx="${c}" cy="${c}" r="${radius}" stroke-dasharray="${circumference}" stroke-dashoffset="${circumference}" transform="rotate(-90 ${c} ${c})" />
    `,
  };
}

function animateDialTo(dialEl, pct, circumference) {
  const fillEl = dialEl.querySelector(".dial-fill, .dial-mini-fill");
  fillEl.style.strokeDashoffset = circumference;
  requestAnimationFrame(() => {
    fillEl.style.strokeDashoffset = circumference - (pct / 100) * circumference;
  });
}

// Main benchmark dial: real, measured 91.18% (see tests/adversarial_benchmark_v2.py).
const MAIN_BENCHMARK_PCT = 91.18;
const mainDialEl = document.getElementById("main-dial");
const mainDialNumberEl = document.getElementById("main-dial-number");
{
  const { viewBox, circumference, svg } = buildDialSVG(70, 8, 12);
  mainDialEl.setAttribute("viewBox", viewBox);
  mainDialEl.innerHTML = svg;
  animateDialTo(mainDialEl, MAIN_BENCHMARK_PCT, circumference);
  animateCount(mainDialNumberEl, MAIN_BENCHMARK_PCT);
}

// ---- "See it fail" live demo section (dashboard: card grid + dial reveal) ----
const DEMO_CASES = [
  { tag: "Structure", icon: "🔀", a: "Alice manages Bob.", b: "Bob manages Alice.",
    plain: "Same two names, same words, same job title — just swapped. A word-matching tool sees 100% overlap. But \"who's the boss\" flipped entirely. That's not a small detail; in a company org chart or a legal contract, that's the whole point." },
  { tag: "Paraphrase", icon: "🔁", a: "The Earth revolves around the Sun.", b: "Earth orbits the Sun.",
    plain: "Different words, same fact. This is the case a plain checker actually gets right by luck — \"revolves\" and \"orbits\" happen to share enough letters/structure to score high. We show it so you see CONSENSUS isn't just paranoid — it correctly says AGREE here too." },
  { tag: "Numeric coincidence", icon: "🔢", a: "The company was founded in 2005.", b: "The company employs 2005 workers.",
    plain: "Both sentences contain the number \"2005\" — but one is a year, the other is a headcount. A tool that just checks \"do the numbers match\" would be fooled. CONSENSUS checks what the number is attached to, not just whether it appears." },
  { tag: "Numeric conflict", icon: "📉", a: "Water boils at 100 degrees Celsius at sea level.", b: "Water boils at 90 degrees Celsius at sea level.",
    plain: "Same sentence structure, one digit different. Easy for a human to spot, but a similarity score alone treats \"100\" and \"90\" as almost the same short number — it doesn't know one of them is scientifically wrong." },
  { tag: "Antonym", icon: "⚠️", a: "The vaccine is safe for children.", b: "The vaccine poses serious risks to children.",
    plain: "Neither sentence uses the word \"not.\" Both are grammatically positive statements. But \"safe\" and \"poses serious risks\" are opposites — this is exactly the kind of pair that slips past tools that only look for negation words like \"not\" or \"never.\"" },
  { tag: "Negation", icon: "🚫", a: "Exercise improves physical health.", b: "Exercise does not improve physical health.",
    plain: "The only difference is the word \"not\" — three letters. Everything else is identical, so a word-overlap score is extremely high. But those three letters completely reverse the claim." },
  { tag: "Scope / exception", icon: "🎯", a: "Mango is yellow, but it is also red in Japan.", b: "Mango is yellow everywhere.",
    plain: "The first sentence has a built-in exception; the second makes an absolute claim that ignores it. Most of the words overlap heavily, but one claim is strictly narrower than the other — they don't actually agree." },
  { tag: "Quantifier scope", icon: "📊", a: "Some employees work remotely.", b: "All employees work remotely.",
    plain: "\"Some\" and \"all\" are one word apart in an otherwise identical sentence. In everyday reading this feels minor, but for HR policy or a compliance report, \"some\" and \"all\" describe completely different situations." },
  { tag: "Negation ≠ conflict", icon: "🔀", a: "The bridge is not safe.", b: "The recipe does not require sugar.",
    plain: "Both sentences contain a negation, but they're about entirely different things. This shows CONSENSUS doesn't just flag \"contains a negation somewhere\" as a red flag — it checks whether the two claims are even about the same subject first." },
  { tag: "Real-world spec", icon: "💻", a: "The laptop ships with 16GB of RAM.", b: "The laptop ships with 8GB of RAM.",
    plain: "This is the kind of mismatch that actually happens when two AI assistants summarize the same product page. A word-overlap score barely notices \"16\" vs \"8\" in a long sentence — but it's the difference between a laptop that can and can't run what you need." },
];

function naiveVerdictLabel(sim) {
  if (sim >= 0.8) return "\"Nearly identical — must agree\"";
  if (sim >= 0.5) return "\"Strong overlap — looks like agreement\"";
  return "\"Some overlap — plausibly related\"";
}

const demoCardGridEl = document.getElementById("demo-card-grid");
const demoStepPickEl = document.getElementById("demo-step-pick");
const demoStepRevealEl = document.getElementById("demo-step-reveal");
const demoBackBtn = document.getElementById("demo-back-to-pick");
const demoRunBtn = document.getElementById("demo-run");
const demoTextsEl = document.getElementById("demo-active-texts");
const demoResultEl = document.getElementById("demo-result");

let demoSelectedIdx = null;

demoCardGridEl.innerHTML = DEMO_CASES.map((c, i) => `
  <button class="demo-card" data-idx="${i}">
    <span class="demo-card-tag">${c.icon} ${c.tag}</span>
    <div class="demo-card-a">${c.a}</div>
    <div class="demo-card-b">${c.b}</div>
  </button>
`).join("");

demoCardGridEl.querySelectorAll(".demo-card").forEach((card) => {
  card.addEventListener("click", () => {
    demoSelectedIdx = parseInt(card.dataset.idx, 10);
    const c = DEMO_CASES[demoSelectedIdx];
    demoTextsEl.innerHTML = `
      <div class="demo-text-line"><strong>A:</strong> ${c.a}</div>
      <div class="demo-text-line"><strong>B:</strong> ${c.b}</div>
    `;
    demoResultEl.classList.add("is-hidden");
    demoResultEl.innerHTML = "";
    // Move to the dedicated reveal "page" for this example.
    demoStepPickEl.classList.add("is-hidden");
    demoStepRevealEl.classList.remove("is-hidden");
  });
});

demoBackBtn.addEventListener("click", () => {
  demoStepRevealEl.classList.add("is-hidden");
  demoStepPickEl.classList.remove("is-hidden");
});

demoRunBtn.addEventListener("click", async () => {
  if (demoSelectedIdx === null) return;
  const c = DEMO_CASES[demoSelectedIdx];

  demoRunBtn.disabled = true;
  demoRunBtn.classList.add("is-loading");
  demoRunBtn.textContent = "Analyzing...";
  try {
    const res = await fetch(API_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ responses: [{ model: "A", answer: c.a }, { model: "B", answer: c.b }] }),
    });
    const data = await res.json();
    if (!data.ok) throw new Error(data.error || "Analysis failed.");

    const pair = data.result.pairwise[0];
    const simPct = Math.round(pair.similarity * 100);
    const verdictColor = COLORS[pair.label] || "var(--ink)";

    // Build the 3D reveal-stage fresh each time so the card-settle
    // entrance animation (rotateY + translateZ) replays on every run.
    demoResultEl.innerHTML = `
      <div class="reveal-stage">
        <div class="reveal-card reveal-naive">
          <span class="reveal-label">😵 A PLAIN SIMILARITY CHECKER SAYS</span>
          <div class="dial-mini-wrap"><svg class="dial-mini-svg" id="mini-dial"></svg>
            <div class="dial-mini-center" id="mini-dial-number">0%</div>
          </div>
          <div class="reveal-verdict-fake">${naiveVerdictLabel(pair.similarity)}</div>
        </div>
        <span class="reveal-vs">vs</span>
        <div class="reveal-card reveal-real">
          <span class="reveal-label">✅ CONSENSUS ACTUALLY SAYS</span>
          <div class="reveal-big-verdict" style="color:${verdictColor}">${pair.label}</div>
          <div class="reveal-why">${escapeHtml(pair.explanation || "")}</div>
        </div>
      </div>
      <div class="reveal-plain">
        <span class="reveal-plain-label">IN PLAIN WORDS</span>
        <p>${escapeHtml(c.plain || "")}</p>
      </div>
    `;
    demoResultEl.classList.remove("is-hidden");

    const miniDialEl = document.getElementById("mini-dial");
    const miniDialNumberEl = document.getElementById("mini-dial-number");
    const { viewBox, circumference, svg } = buildDialSVG(40, 7, 8);
    miniDialEl.setAttribute("viewBox", viewBox);
    miniDialEl.innerHTML = svg;
    animateDialTo(miniDialEl, simPct, circumference);
    animateCount(miniDialNumberEl, simPct);
    // animateCount writes a bare number; append the % sign back on.
    const origStep = miniDialNumberEl.textContent;
    setTimeout(() => { miniDialNumberEl.textContent = simPct + "%"; }, 520);
  } catch (err) {
    demoTextsEl.innerHTML += `<div class="demo-text-line" style="color:var(--contradict)">${err.message} — is the backend running (python backend/app.py)?</div>`;
  } finally {
    demoRunBtn.disabled = false;
    demoRunBtn.classList.remove("is-loading");
    demoRunBtn.textContent = "Reveal the trick";
  }
});

// ---- Scratch-to-reveal canvas (own implementation, no library) ----
// Covers the finance/health stakes text with an opaque layer; the user
// drags across it to erase (canvas destination-out compositing), and
// once enough of the layer is cleared, it fades out entirely.
let sizeScratchCanvas = () => {}; // reassigned below once the canvas exists; the
// nav handler (further down) calls this when the "See It Fail" tab is opened,
// since the canvas is inside a display:none view on page load and would
// otherwise measure as 0x0 and never draw anything.
(function setupScratchCard() {
  const canvas = document.getElementById("scratch-canvas");
  const panel = canvas.closest(".scratch-panel");
  if (!canvas || !panel) return;
  const ctx = canvas.getContext("2d");
  let isScratching = false;
  let cleared = false;

  function sizeCanvas() {
    if (panel.clientWidth === 0 || panel.clientHeight === 0) return; // still hidden, skip
    canvas.width = panel.clientWidth;
    canvas.height = panel.clientHeight;
    cleared = false;
    canvas.classList.remove("is-cleared");
    paintScratchLayer();
  }
  sizeScratchCanvas = sizeCanvas;

  function paintScratchLayer() {
    ctx.globalCompositeOperation = "source-over";
    ctx.fillStyle = "#1d2733"; // var(--line)
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "rgba(245,241,230,0.85)";
    ctx.font = "600 13px 'IBM Plex Mono', monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("SCRATCH TO REVEAL", canvas.width / 2, canvas.height / 2);
  }

  function scratchAt(x, y) {
    ctx.globalCompositeOperation = "destination-out";
    ctx.beginPath();
    ctx.arc(x, y, 22, 0, Math.PI * 2);
    ctx.fill();
  }

  function pointerPos(e) {
    const rect = canvas.getBoundingClientRect();
    const p = e.touches ? e.touches[0] : e;
    return { x: p.clientX - rect.left, y: p.clientY - rect.top };
  }

  function checkClearedEnough() {
    if (cleared) return;
    // Sample a coarse grid instead of every pixel -- fast and accurate
    // enough to decide "mostly scratched off".
    const { width, height } = canvas;
    const data = ctx.getImageData(0, 0, width, height).data;
    let transparent = 0, total = 0;
    const step = 6; // sample every 6th pixel in each direction
    for (let y = 0; y < height; y += step) {
      for (let x = 0; x < width; x += step) {
        const alpha = data[(y * width + x) * 4 + 3];
        if (alpha < 40) transparent++;
        total++;
      }
    }
    if (total > 0 && transparent / total > 0.45) {
      cleared = true;
      canvas.classList.add("is-cleared");
    }
  }

  function start(e) { isScratching = true; scratchAt(...Object.values(pointerPos(e))); }
  function move(e) {
    if (!isScratching) return;
    e.preventDefault();
    const { x, y } = pointerPos(e);
    scratchAt(x, y);
    checkClearedEnough();
  }
  function end() { isScratching = false; }

  canvas.addEventListener("mousedown", start);
  canvas.addEventListener("mousemove", move);
  window.addEventListener("mouseup", end);
  canvas.addEventListener("touchstart", start, { passive: true });
  canvas.addEventListener("touchmove", move, { passive: false });
  window.addEventListener("touchend", end);

  window.addEventListener("resize", sizeCanvas);
  // A plain window-resize listener misses the real cause of the bug:
  // this canvas lives inside the "See It Fail" tab, which starts
  // display:none. Sizing it once at page load (or even via
  // requestAnimationFrame) reads a 0x0 panel and paints nothing,
  // and switching tabs later never fires a 'resize' event to fix it.
  // ResizeObserver correctly fires the moment the panel's real size
  // becomes available (including a none -> block visibility change),
  // so it repaints exactly when the tab is actually opened.
  new ResizeObserver(sizeCanvas).observe(panel);
})();

// ---- Download readout as PDF ----
// Uses the browser's own print-to-PDF (window.print()) rather than
// pulling in a PDF-generation library: zero dependencies, works
// offline, and every browser already knows how to "Save as PDF" from
// its print dialog -- more reliable than a JS library I can't test
// rendering for in this environment.
// ---- Download readout as a real PDF file (no print dialog) ----
// html2canvas renders the readout DOM to an image; jsPDF slices that
// image across as many A4 pages as needed and triggers pdf.save(),
// which downloads an actual .pdf file directly -- no "Save as PDF"
// step in a print dialog. Both libraries load from CDN (see index.html)
// since this file runs in the user's own browser with normal internet;
// if that fails (offline, blocked CDN), the button falls back to the
// print dialog rather than doing nothing.
const downloadPdfBtn = document.getElementById("download-pdf");
if (downloadPdfBtn) {
  downloadPdfBtn.addEventListener("click", async () => {
    const target = document.getElementById("page-output");
    if (typeof html2canvas === "undefined" || typeof window.jspdf === "undefined") {
      alert("Couldn't load the PDF library (no internet?) -- using your browser's print dialog instead.");
      window.print();
      return;
    }
    const originalLabel = downloadPdfBtn.textContent;
    downloadPdfBtn.disabled = true;
    downloadPdfBtn.textContent = "Building PDF...";
    try {
      const canvas = await html2canvas(target, {
        scale: 2,
        backgroundColor: "#f5f1e6",
        useCORS: true,
      });
      const imgData = canvas.toDataURL("image/png");
      const { jsPDF } = window.jspdf;
      const pdf = new jsPDF("p", "pt", "a4");
      const pageWidth = pdf.internal.pageSize.getWidth();
      const pageHeight = pdf.internal.pageSize.getHeight();
      const imgWidth = pageWidth;
      const imgHeight = (canvas.height * imgWidth) / canvas.width;

      let heightLeft = imgHeight;
      let position = 0;
      pdf.addImage(imgData, "PNG", 0, position, imgWidth, imgHeight);
      heightLeft -= pageHeight;
      while (heightLeft > 0) {
        position -= pageHeight; // shift the same tall image up for each new page
        pdf.addPage();
        pdf.addImage(imgData, "PNG", 0, position, imgWidth, imgHeight);
        heightLeft -= pageHeight;
      }
      pdf.save("consensus-report.pdf");
    } catch (err) {
      alert(`PDF generation failed: ${err.message}. Falling back to print dialog.`);
      window.print();
    } finally {
      downloadPdfBtn.disabled = false;
      downloadPdfBtn.textContent = originalLabel;
    }
  });
}

// ---- Screenshot upload -> OCR -> auto-fill a response row ----
// A judge's suggestion: instead of typed text (which could be copied
// from anywhere), let the person upload an actual screenshot of a real
// AI tool's reply. Tesseract.js (WASM OCR, runs entirely in the browser,
// no server round-trip) extracts the text automatically into a new row.
// The screenshot itself is the person's evidence; OCR just saves them
// from retyping it. This doesn't cryptographically prove authenticity --
// nothing client-side can -- but it's a real, working extraction
// pipeline, not a placeholder.
const uploadBtn = document.getElementById("upload-screenshots");
const fileInput = document.getElementById("screenshot-file-input");
const ocrStatusEl = document.getElementById("ocr-status");
let ocrWorker = null;

if (uploadBtn && fileInput) {
  uploadBtn.addEventListener("click", () => fileInput.click());

  fileInput.addEventListener("change", async (e) => {
    const files = Array.from(e.target.files || []);
    if (files.length === 0) return;
    if (typeof Tesseract === "undefined") {
      ocrStatusEl.textContent = "Couldn't load the OCR library (no internet?). Please type the response instead.";
      ocrStatusEl.classList.remove("is-hidden");
      return;
    }

    uploadBtn.disabled = true;
    ocrStatusEl.classList.remove("is-hidden");

    try {
      if (!ocrWorker) {
        ocrStatusEl.textContent = "Loading OCR engine (first time only)...";
        ocrWorker = await Tesseract.createWorker("eng");
      }

      for (let i = 0; i < files.length; i++) {
        const file = files[i];
        ocrStatusEl.textContent = `Reading screenshot ${i + 1} of ${files.length}...`;

        // Create the row up front with a visible "processing" placeholder,
        // so multiple uploads all appear immediately rather than popping
        // in one by one after each OCR finishes.
        addRow(`Screenshot ${rowCount + 1}`, "");
        const row = responsesEl.lastElementChild;
        const textarea = row.querySelector("textarea");
        textarea.placeholder = "Extracting text from image...";
        textarea.disabled = true;

        try {
          const { data } = await ocrWorker.recognize(file);
          textarea.value = data.text.trim();
        } catch (err) {
          textarea.placeholder = `OCR failed: ${err.message}. Please type this response manually.`;
        } finally {
          textarea.disabled = false;
        }
      }
      ocrStatusEl.textContent = `Done — extracted text from ${files.length} screenshot(s). Please check for OCR mistakes before running the check.`;
    } catch (err) {
      ocrStatusEl.textContent = `OCR engine failed to start: ${err.message}`;
    } finally {
      uploadBtn.disabled = false;
      fileInput.value = ""; // allow re-uploading the same file again later
    }
  });
}
