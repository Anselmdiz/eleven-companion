"use strict";
// Eleven Companion window: SSE events -> Assistant tab; Settings and Diagnostics talk to the local API.
(function () {
  const $ = (id) => document.getElementById(id);
  const STATE_LABELS = { IDLE: "Ready", LISTENING: "Listening", THINKING: "Thinking", SPEAKING: "Speaking" };
  let settings = {}, effective = {}, caps = {}, mapState = null, diagLines = [];
  const TOKEN = (document.querySelector('meta[name="jarvis-token"]') || {}).content || "";
  const safeUrl = (u) => (/^https?:\/\//i.test(String(u)) ? String(u) : "#");

  // ---------- helpers
  function esc(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }
  function inline(s, anchors) {
    let h = esc(s)
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/`([^`]+)`/g, "<code>$1</code>");
    if (anchors) h = h.replace(/\[([^\]]+)\]\((#help-[a-z0-9-]+)\)/g, '<a href="$2" data-anchor="1">$1</a>');  // help only
    return h
      .replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
  }
  // tiny, safe markdown: paragraphs, "- " lists, bold, code, http(s) links
  function markdown(md) {
    const out = []; let list = false;
    for (const raw of String(md || "").split("\n")) {
      const line = raw.trimEnd();
      const li = line.match(/^\s*[-*•]\s+(.*)$/);
      if (li) { if (!list) { out.push("<ul>"); list = true; } out.push("<li>" + inline(li[1]) + "</li>"); continue; }
      if (list) { out.push("</ul>"); list = false; }
      if (line.trim()) out.push("<p>" + inline(line) + "</p>");
    }
    if (list) out.push("</ul>");
    return out.join("");
  }
  // ---------- help (help.md): escape first, then transform. Own parser: headings, tables, code blocks.
  const fold = (s) => String(s).normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase();
  const slug = (s, n) => "help-" + (fold(s).replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "") || "s" + (n || 0));
  function helpBlocks(lines) {
    const out = []; let i = 0;
    const cells = (l) => l.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
    while (i < lines.length) {
      const line = lines[i].trimEnd();
      if (/^```/.test(line)) {
        const code = []; i++;
        while (i < lines.length && !/^```/.test(lines[i])) code.push(lines[i++]);
        i++; out.push("<pre><code>" + esc(code.join("\n")) + "</code></pre>"); continue;
      }
      const h = line.match(/^(#{1,4})\s+(.*)$/);
      if (h) { const n = h[1].length; out.push("<h" + n + ' id="' + slug(h[2]) + '">' + inline(h[2], true) + "</h" + n + ">"); i++; continue; }
      if (/^\s*\|/.test(line)) {
        const rows = [];
        while (i < lines.length && /^\s*\|/.test(lines[i])) rows.push(lines[i++]);
        const body = rows.filter((r) => !/^\s*\|[\s:|-]+\|?\s*$/.test(r));
        const head = cells(body.shift() || "");
        out.push("<table><thead><tr>" + head.map((c) => "<th>" + inline(c, true) + "</th>").join("") + "</tr></thead><tbody>" +
          body.map((r) => "<tr>" + cells(r).map((c) => "<td>" + inline(c, true) + "</td>").join("") + "</tr>").join("") + "</tbody></table>");
        continue;
      }
      const ul = line.match(/^\s*[-*•]\s+/), ol = line.match(/^\s*\d+[.)]\s+/);
      if (ul || ol) {
        const tag = ol ? "ol" : "ul", re = ol ? /^\s*\d+[.)]\s+(.*)$/ : /^\s*[-*•]\s+(.*)$/, items = [];
        while (i < lines.length && re.test(lines[i])) items.push(lines[i++].match(re)[1]);
        out.push("<" + tag + ">" + items.map((t) => "<li>" + inline(t, true) + "</li>").join("") + "</" + tag + ">"); continue;
      }
      if (!line.trim()) { i++; continue; }
      const para = [];
      while (i < lines.length && lines[i].trim() && !/^(```|#{1,4}\s|\s*\||\s*[-*•]\s|\s*\d+[.)]\s)/.test(lines[i])) para.push(lines[i++].trim());
      out.push("<p>" + inline(para.join(" "), true) + "</p>");
    }
    return out.join("");
  }
  // -> {intro: html, sections: [{id, title, html, text}]}; sections start at each "## "
  function renderHelp(md) {
    const lines = String(md || "").replace(/<!--[\s\S]*?-->/g, "").split("\n");
    const groups = [{ title: "", lines: [] }];
    for (const l of lines) {
      const h = l.match(/^##\s+(.*)$/);
      if (h) groups.push({ title: h[1].trim(), lines: [l] }); else groups[groups.length - 1].lines.push(l);
    }
    const intro = helpBlocks(groups[0].lines);
    const sections = groups.slice(1).map((g, n) => ({ id: slug(g.title, n), title: g.title, html: helpBlocks(g.lines),
      text: fold(g.title + " " + g.lines.join(" ")) }));
    return { intro, sections };
  }
  window.jarvisRenderHelp = renderHelp;
  // ---------- Recherche (cards: every value goes through esc(), links through extLink(): http(s) only)
  const KIND_LABELS = { item: "Item", zone: "Zone", monster: "Monster", quest: "Quest", other: "Page" };
  const attr = (s) => esc(s == null ? "" : s);
  // an http(s) link; anything else is shown as plain text, never as a link
  const extLink = (u, label) => (/^https?:\/\//i.test(String(u)) ? '<a href="' + attr(u) + '" target="_blank" rel="noopener">' + esc(label) + "</a>"
    : '<span class="plain">' + esc(label) + "</span>");
  const fmtGil = (n) => Number(n).toLocaleString("en-US") + " gil";
  function mapChip(zone, cells, note) {
    const cs = (cells || []).map(String);
    return '<span class="place"><button type="button" class="chip" data-map="' + attr(zone) + '" data-cells="' + attr(cs.join(",")) +
      '" title="Show on map">🗺 ' + esc(zone) + (cs.length ? " · " + esc(cs.join(", ")) : "") + "</button>" +
      (note ? ' <span class="muted small">' + esc(note) + "</span>" : "") + "</span>";
  }
  function cardLink(title, known) {
    return known === false ? '<span class="plain">' + esc(title) + "</span>"
      : '<button type="button" class="linkbtn" data-card="' + attr(title) + '">' + esc(title) + "</button>";
  }
  const sec = (title, inner) => '<section class="card-sec"><h3>' + esc(title) + "</h3>" + inner + "</section>";
  const ul = (items) => "<ul>" + items.map((x) => "<li>" + x + "</li>").join("") + "</ul>";
  function renderObtain(groups) {
    return groups.map((g) => {
      let h = '<div class="obtain"><div class="ob-head"><strong>' + esc(g.label) + "</strong>" + (g.detail ? ' <span class="muted small">' + esc(g.detail) + "</span>" : "") + "</div>";
      if (g.places) h += '<div class="places">' + g.places.map((p) => mapChip(p.zone, p.cells, p.note)).join("") + "</div>";
      if (g.recipes) h += ul(g.recipes.map((r) => esc(r.label) + (r.crystal ? " · " + esc(r.crystal) + " Crystal" : "") +
        (r.ingredients ? '<div class="muted small">' + esc(r.ingredients.join(", ")) + "</div>" : "")));
      return h + "</div>";
    }).join("");
  }
  function renderCard(c) {
    const out = [];
    const badge = c.rank === 2 ? '<span class="tag base">' + esc(c.badge || "BG-Wiki") + "</span>" : "";
    out.push('<header class="card-head">' + (c.item ? '<img id="card-icon" class="card-icon hidden" alt="" width="32" height="32">' : "") +
      '<h2 class="card-title">' + esc(c.quest?.name || c.title) + '</h2><span class="tag kind">' + esc(c.quest?.mission ? "Mission" : KIND_LABELS[c.kind] || "Page") + "</span>" + badge +
      '<span class="card-src">' + (c.sources || []).map((s) => extLink(s.url, s.label)).join(" · ") + "</span></header>");
    if (c.note) out.push('<div class="warn">' + esc(c.note) + "</div>");
    const it = c.item, z = c.zone, m = c.monster, q = c.quest;
    if (it) {
      out.push('<div id="card-flags" class="card-flags muted small"></div><div id="card-conflict"></div>');
      if (it.description) out.push('<p class="card-desc">' + esc(it.description) + "</p>");
      const lj = [];
      if (it.type) lj.push("Type " + esc(it.type) + (it.slot ? " · " + esc(it.slot) : ""));
      if (it.level != null) lj.push("Level " + esc(it.level));
      if (it.jobs) lj.push("Jobs " + esc(it.jobs.join(" / ")));
      if (it.stackable) lj.push("Stack size " + esc(it.stackable));
      if (lj.length) out.push('<p class="card-line">' + lj.join(" · ") + "</p>");
      if (it.stats) out.push(sec("Stats", ul(it.stats.map(esc))));
      if (it.obtain) out.push(sec("How to obtain", renderObtain(it.obtain)));
      out.push(sec("Price", '<div id="card-prices" class="muted">Loading prices…</div>'));
      out.push('<section class="card-sec hidden" id="card-used-sec"><h3>Used in</h3><div id="card-used"></div></section>');
    }
    if (z) {
      const lv = [];
      if (z.level_range) lv.push("Monster levels " + esc(z.level_range));
      if (z.nm_levels) lv.push("NM " + esc(z.nm_levels));
      if (z.region) lv.push("Region " + esc(z.region));
      if (lv.length) out.push('<p class="card-line">' + lv.join(" · ") + "</p>");
      if (z.map) out.push('<p><button type="button" class="btn" data-map="' + attr(z.map.zone) + '" data-cells="' + attr((z.map.cells || []).join(",")) + '">🗺 View map</button></p>');
      if (z.connections) out.push(sec("Connected zones", '<div class="places">' + z.connections.map((n) => cardLink(n.name, n.known) +
        (n.note ? ' <span class="muted small">(' + esc(n.note) + ")</span>" : "")).join(" · ") + "</div>"));
      if (z.monsters) out.push(sec("Notable monsters", ul(z.monsters.map((x) => cardLink(x.name, x.known) + (x.level ? ' <span class="muted small">level ' + esc(x.level) + "</span>" : "")))));
      if (z.lore) out.push(sec("Story", '<p class="lore">' + esc(z.lore.text) + "</p>" + extLink(z.lore.url, z.lore.title) + '<span class="tag base">Lore</span>'));
    }
    if (m) {
      if (m.family || m.job) out.push('<p class="card-line">' + [m.family ? "Family " + esc(m.family) : "", m.job ? "Job " + esc(m.job) : ""].filter(Boolean).join(" · ") + "</p>");
      if (m.zones) out.push(sec("Zones", m.zones.map((x) => '<div class="zrow">' + mapChip(x.zone, x.cells, x.level ? "level " + x.level : "") + "</div>").join("")));
      if (m.drops) out.push(sec("Drops", ul(m.drops.map((d) => cardLink(d.title, d.known) + (d.rate ? ' <span class="muted small">' + esc(d.rate) + "</span>" : "")))));
      const beh = [];
      if (m.aggro) beh.push("Aggressive");
      if (m.links) beh.push("Links");
      if (m.detection) beh.push("Detection " + esc(m.detection.join(", ")));
      if (beh.length) out.push(sec("Behavior", "<p>" + beh.join(" · ") + "</p>"));
    }
    if (q) {
      if (q.name && q.name !== c.title) out.push('<div class="guide-code">' + esc(c.title) + '</div>');
      if (q.description) out.push(sec("Objective", "<p>" + esc(q.description.replace(/^Mission Orders:\s*/i, "")) + "</p>"));
      const details = [];
      for (const [field, label] of [["level","Level"], ["repeatable","Repeatable"], ["fame","Fame"],
        ["title","Title earned"], ["haap","HAAP"], ["expansion","Campaign"]]) {
        if (!q[field]) continue;
        const value = q[field];
        details.push("<span>" + label + " · <b>" + esc(value) + "</b></span>");
      }
      if (details.length) out.push('<div class="guide-facts">' + details.join("") + "</div>");
      if (q.requirements) out.push(sec("Requirements", "<p>" + esc(q.requirements) + "</p>" + (q.verdict ? '<p class="verdict ' + (q.verdict.met ? "ok" : "ko") + '">' +
        "Your " + esc(q.verdict.job) + " is level " + esc(q.verdict.level) + ". " + (q.verdict.met ? "You meet the level " + esc(q.verdict.need) + " requirement."
          : "You need to reach level " + esc(q.verdict.need) + ".") + "</p>" : "")));
      if (q.start) out.push(sec("Starting point", "<p>" + esc(q.start.npc) + (q.start.zone ? " · " + mapChip(q.start.zone, q.start.cells) : "") + "</p>"));
      if (q.items_needed) out.push(sec("Required items", ul(q.items_needed.map((x) => cardLink(x.title, x.known)))));
      if (q.rewards) out.push(sec("Rewards", ul(q.rewards.map(esc))));
      if (q.zones?.length) out.push(sec("Zones in the Atlas", '<div class="row">' +
        q.zones.map(zone => mapChip(zone, [])).join("") + "</div>"));
      for (const group of q.guide || []) {
        const heading = group.heading || "Good to know";
        const steps = /^(walkthrough|steps)$/i.test(heading);
        const tag = steps ? "ol" : "ul";
        const body = group.lines.map(line => "<li>" + esc(line) + "</li>").join("");
        out.push(sec(steps ? "Walkthrough" : heading, "<" + tag + ' class="guide-lines">' + body + "</" + tag + ">"));
      }
      const links = [];
      for (const [key,label] of [["previous","Previous"], ["next","Next"]]) {
        const link = q[key];
        if (!link) continue;
        const text = esc(link.title) + (link.name ? " · " + esc(link.name) : "");
        links.push("<div><small>" + label + "</small>" + (link.known === false ? text :
          '<button class="linkbtn" type="button" data-guide="' + attr(link.title) + '">' + text + "</button>") + "</div>");
      }
      if (links.length) out.push('<nav class="guide-links">' + links.join("") + "</nav>");
    }
    if (c.other && c.other.text) out.push('<div class="card-text">' + c.other.text.split("\n").map((l) => "<p>" + esc(l) + "</p>").join("") + "</div>");
    if (c.pins) out.push(sec("Your pins", '<div class="places">' + c.pins.map((p) => mapChip(p.zone, p.cells, p.label)).join("") + "</div>"));
    out.push('<div class="card-acts"><button type="button" class="btn" data-ask="1">Ask Eleven Companion</button></div>');
    return '<article class="card">' + out.join("") + "</article>";
  }
  window.jarvisRenderCard = renderCard;
  function renderUsed(list) {  // "Used in": its own request, filled when it arrives
    return ul((list || []).map((u) => cardLink(u.title, u.known) + ' <span class="muted small">' +
      esc(u.kind === "recipe" ? "recette" : u.kind === "quest" ? "quest" : u.kind) + (u.detail ? " · " + esc(u.detail) : "") + "</span>"));
  }
  window.jarvisRenderUsed = renderUsed;
  function renderPrices(d) {
    const lines = [], ah = d.ah || {};
    if (ah.status === "ok") {
      const parts = [];
      if (ah.median != null) parts.push("median " + esc(fmtGil(ah.median)));
      if (ah.stack_median != null) parts.push("per stack " + esc(fmtGil(ah.stack_median)));
      if (ah.last_sale) parts.push("last sale " + esc(fmtDate(ah.last_sale)));
      lines.push("AH prices " + (parts.join(" · ") || "no recent sales") + (ah.url ? " " + extLink(ah.url, "PSXI") : ""));
    } else if (ah.status === "no_token") lines.push('Set up a PSXI token to see Auction House prices. <a href="#" data-goto="settings">Open Settings</a>');
    else if (ah.status === "none") lines.push("No PSXI data for this item.");
    else lines.push("Auction House prices are temporarily unavailable.");
    const bz = d.bazaar;
    if (bz && bz.online) lines.push("Lowest bazaar price " + esc(fmtGil(bz.price)) + " (" + esc(bz.quantity) + " for sale" + (bz.zone ? ", " + esc(bz.zone) : "") + ")");
    else if (bz) lines.push("No bazaar sellers online.");
    else lines.push("No bazaar offers found.");
    return lines.map((l) => "<div>" + l + "</div>").join("");
  }
  window.jarvisRenderPrices = renderPrices;
  function renderSuggest(list, active) {
    return list.map((s, i) => '<li role="option" class="sugg' + (i === active ? " active" : "") + '" data-i="' + i + '" aria-selected="' + (i === active) + '">' +
      '<span class="st">' + esc(s.name ? s.name + " · " + s.title : s.title) + '</span><span class="tag kind">' + esc(KIND_LABELS[s.kind] || "Page") + "</span>" +
      (s.rank === 2 ? '<span class="tag base">' + esc(s.badge || "BG-Wiki") + "</span>" : "") + "</li>").join("");
  }
  window.jarvisRenderSuggest = renderSuggest;

  // first launch: models, voices, wiki (every text through esc(), numbers coerced)
  const SETUP_LABELS = { model: "Model", voices: "Voice", wiki: "Wiki" };
  const setupState = {};
  function renderSetup(state) {
    return Object.keys(state).map((k) => {
      const ev = state[k] || {};
      const total = Number(ev.total) || 0, done = Math.min(Number(ev.completed) || 0, total);
      const pct = ev.status === "done" ? 100 : (total ? Math.round(100 * done / total) : null);
      const label = esc(SETUP_LABELS[ev.step] || ev.step || "") + (ev.name ? " " + esc(ev.name) : "");
      const st = ev.status === "error" ? "failed" + (ev.text ? " : " + esc(ev.text) : "")
        : ev.status === "done" ? "done" : (ev.text ? esc(ev.text) : "in progress…");
      const bar = '<progress max="100"' + (pct == null ? "" : ' value="' + pct + '"') + "></progress>";
      return '<div class="setup-row ' + (ev.status === "error" ? "err" : "") + '"><span class="setup-label">' + label +
        "</span> " + bar + ' <span class="muted small">' + (pct == null ? "" : pct + " % · ") + st + "</span></div>";
    }).join("");
  }
  window.jarvisRenderSetup = renderSetup;
  function stripSources(md) { return String(md || "").split(/\n\s*\*\*Sources\*\*/)[0]; }
  // "- [Title](url) (Horizon wiki, 2026-11)" -> {url: "Horizon wiki, 2026-11"}: the provenance
  // label at the end of a markdown source line, shown as text (textContent: escaped)
  function provenanceLabels(md) {
    const out = {}, parts = String(md || "").split(/\n\s*\*\*Sources\*\*/);
    if (parts.length < 2) return out;
    for (const line of parts.slice(1).join("\n").split("\n")) {
      const m = /^\s*[-*]\s*\[[^\]]*\]\((\S+?)\)\s*\((.+)\)\s*$/.exec(line);
      if (m) out[m[1]] = m[2];
    }
    return out;
  }
  window.jarvisProvenance = provenanceLabels;
  async function api(method, url, body) {
    const opt = { method, headers: { "X-Jarvis-Token": TOKEN } };
    if (body !== undefined) { opt.headers["Content-Type"] = "application/json"; opt.body = JSON.stringify(body); }
    const r = await fetch(url, opt);
    let data = null; try { data = await r.json(); } catch (e) { /* empty */ }
    if (!r.ok) throw new Error((data && data.detail) || ("HTTP " + r.status));
    return data;
  }
  let toastTimer = null;
  function toast(msg) {
    const t = $("toast"); t.textContent = msg; t.classList.remove("hidden");
    clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.add("hidden"), 2500);
  }
  function showError(msg) {
    const e = $("error"); e.textContent = msg; e.classList.remove("hidden");
    setTimeout(() => e.classList.add("hidden"), 8000);
  }
  function banner(msg) { const b = $("banner"); b.textContent = msg; b.classList.toggle("hidden", !msg); }
  function fmtDate(iso) {
    if (!iso) return "Never";
    const d = new Date(iso); return isNaN(d) ? iso : d.toLocaleString("en-US", { dateStyle: "medium", timeStyle: "short" });
  }

  // ---------- tabs
  function showTab(name, shortcut, destination) {
    if (!$("tab-" + name)) return;
    document.querySelectorAll(".tab").forEach((b) => {
      const active = b.dataset.tab === name;
      b.classList.toggle("active", active);
      if (active) b.setAttribute("aria-current", "page"); else b.removeAttribute("aria-current");
    });
    document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === "tab-" + name));
    document.querySelector("main").scrollTop = 0;
    if (name === "atlas") window.jarvisAtlas.open(false, destination);
    if (name === "assistant") {
      refreshProfile();
      fitAll(); if (wantBottom) revealLatest();
    }
    if (name === "settings") loadSettings();
    else { stopPreview(); cancelPadCapture(); }
    if (name === "character") {
      showSub("sheet");
      loadCharacter(false, shortcut);
    }
    if (name === "help") loadHelp();
    if (name === "achievements") achievements.open();
    if (name === "search") setTimeout(() => { const i = $("search-input"); i.focus(); i.select(); }, 30);
  }
  window.jarvisShowTab = showTab;
  document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () =>
    showTab(b.dataset.tab)));

  const jobs = { WAR:"Warrior", MNK:"Monk", WHM:"White Mage", BLM:"Black Mage", RDM:"Red Mage",
    THF:"Thief", PLD:"Paladin", DRK:"Dark Knight", BST:"Beastmaster", BRD:"Bard", RNG:"Ranger",
    SAM:"Samurai", NIN:"Ninja", DRG:"Dragoon", SMN:"Summoner", BLU:"Blue Mage", COR:"Corsair", PUP:"Puppetmaster" };
  function showPortrait(img, avatar) {
    const src = avatar ? "/portraits/" + encodeURIComponent(avatar) + ".png" : null;
    if (img.getAttribute("src") === src && img.naturalWidth) return;
    img.classList.add("hidden");
    img.onload = () => img.classList.remove("hidden");
    img.onerror = () => img.classList.add("hidden");
    if (src) img.src = src;
    else img.removeAttribute("src");
  }
  let craftRevision = 0;
  function profileCrafts(crafts) {
    const rows = [];
    for (const [name, level] of Object.entries(crafts || {})) {
      if (level == null) continue;
      const row = el("span", "profile-skill");
      const label = el("span", "value");
      label.append(el("span", "", name), el("b", "", level));
      const bar = el("progress");
      bar.max = 100;
      bar.value = level;
      bar.setAttribute("aria-label", name);
      row.append(label, bar);
      rows.push(row);
    }
    if (!rows.length) rows.push(el("span", "small", "Edit skill levels"));
    $("profile-crafts").replaceChildren(...rows);
  }
  function profileSheet(d, revision = craftRevision) {
    const c = d.character, name = c?.name || d.name;
    showPortrait($("profile-portrait"), c?.avatar);
    $("profile-open").dataset.target = name ? "character" : "settings";
    $("profile-name").textContent = name || "Adventurer";
    $("welcome-title").textContent = "Welcome back, " + (name || "adventurer") + ".";
    $("profile-nation").textContent = [c?.nation, c?.rank, d.offline && "Last known profile"].filter(Boolean).join(" · ") ||
      (name ? "Profile unavailable" : "Set up profile");
    showGil(d.gil);
    for (const key of ["main", "sub"]) {
      const job = c?.[key + "_job"];
      const known = typeof job === "string" && Object.hasOwn(jobs, job);
      $("profile-" + key + "-icon").setAttribute("href", "/static/jobs.svg#" + (known ? job : "unknown"));
      $("profile-" + key).replaceChildren(el("span", "", known ? jobs[job] : job || "—"),
        el("b", "", job ? String(c[key + "_level"] ?? "—") : ""));
    }
    if (revision === craftRevision) profileCrafts(d.crafts);
  }
  let loadingProfile = false;
  async function refreshProfile() {
    if (loadingProfile) return;
    loadingProfile = true;
    try {
      const revision = craftRevision;
      const d = await api("GET", "/companion");
      profileSheet(d, revision);
      const s = d.services || {};
      $("speech-note").textContent = s.speech_backend
        ? "Whisper " + s.speech_model + " · " + s.speech_backend.toUpperCase() +
          (s.sample_ms == null ? "" : " · " + s.sample_ms + " ms on a 2.1 s sample") : "";
      for (const key of ["model", "voice", "wiki"]) {
        const node = $("service-" + key);
        node.classList.toggle("online", !!s[key]);
        node.title = s[key] ? (key === "model" ? s.model : "Available") : "Unavailable or starting up";
      }
      $("service-model").textContent = s.model || "Local model";
      $("connection-text").textContent = s.demo ? "Local demo" : s.model ? "Local AI online" : "Connected";
    } catch (e) {
      $("connection-text").textContent = "Profile unavailable";
      document.querySelectorAll(".services span").forEach(n => n.classList.remove("online"));
    } finally { loadingProfile = false; }
  }
  $("profile-open").addEventListener("click", () => showTab($("profile-open").dataset.target || "character"));
  $("profile-crafts").addEventListener("click", () => showTab("character", "crafts"));
  document.querySelectorAll("[data-prompt]").forEach(b => b.addEventListener("click", () => {
    $("ask-input").value = b.dataset.prompt; $("ask-input").focus();
  }));
  {
    const input = $("zone-query"), list = $("zone-list");
    let timer;
    input.addEventListener("input", () => {
      clearTimeout(timer);
      list.replaceChildren();
      const q = input.value.trim();
      if (!q) return;
      timer = setTimeout(async () => {
        try {
          const results = await api("GET", "/search/suggest?kind=zone&q=" + encodeURIComponent(q));
          if (q !== input.value.trim()) return;
          for (const item of results) list.appendChild(new Option(item.title, item.title));
        } catch (e) { toast(e.message); }
      }, 160);
    });
  }
  $("atlas-form").addEventListener("submit", e => {
    e.preventDefault();
    const zone = $("zone-query").value.trim();
    if (zone) showMap({zone, cells: []});
  });

  const questInput = $("quest-query"), questList = $("quest-list"), questCard = $("quest-card");
  let questTimer, questSeq = 0, currentQuest = null;
  async function openQuest(title) {
    const seq = ++questSeq;
    currentQuest = null;
    questCard.textContent = "Loading…";
    for (const button of questList.children) {
      button.setAttribute("aria-current", String(button.dataset.title === title));
    }
    try {
      const card = await api("GET", "/card?title=" + encodeURIComponent(title));
      if (seq !== questSeq) return;
      if (!card.quest) { questCard.textContent = "Guide unavailable in the local wiki."; return; }
      currentQuest = card;
      questCard.innerHTML = renderCard(card);
      document.querySelector("main").scrollTop = 0;
      questList.querySelector('[aria-current="true"]')?.scrollIntoView({block: "nearest"});
    } catch (e) { if (seq === questSeq) questCard.textContent = e.message; }
  }
  function searchQuests(submit) {
    clearTimeout(questTimer);
    const seq = ++questSeq, q = questInput.value.trim();
    currentQuest = null;
    questCard.replaceChildren();
    questList.replaceChildren();
    if (!q) return;
    questTimer = setTimeout(async () => {
      try {
        const results = await api("GET", "/search/suggest?kind=quest&q=" + encodeURIComponent(q));
        if (seq !== questSeq) return;
        if (!results.length) { questList.textContent = "No quests or missions found."; return; }
        for (const item of results) {
          const b = el("button", "quest-result", item.name || item.title);
          b.dataset.title = item.title;
          if (item.name && item.title !== item.name) b.appendChild(el("small", "", item.title));
          b.addEventListener("click", () => openQuest(item.title));
          questList.appendChild(b);
        }
        questList.scrollTop = 0;
        if (submit || results.length === 1) openQuest(results[0].title);
      } catch (e) { if (seq === questSeq) questList.textContent = e.message; }
    }, submit ? 0 : 160);
  }
  questInput.addEventListener("input", () => searchQuests(false));
  $("quest-form").addEventListener("submit", e => { e.preventDefault(); searchQuests(true); });
  document.querySelectorAll("[data-nation]").forEach(b => b.addEventListener("click", () => {
    questInput.value = b.dataset.nation + " Mission";
    searchQuests(true);
  }));

  // ---------- assistant
  function setState(s) {
    if (s !== "IDLE") achievements.stop();
    $("voice-orb").dataset.state = s;
    const b = $("badge"); b.className = "badge state-" + s; b.textContent = STATE_LABELS[s] || s;
  }
  // ---------- chat thread
  // where an answer came from: [label, css class, tooltip]
  const ROUTE = {
    achievements: ["Achievements", "perso", "Synced RetroAchievements profile"],
    whm_guide: ["WHM guide", "wiki", "Classic equipment guide with Horizon checks"],
    gear: ["Gear", "perso", "Equipment on your character sheet"],
    directions: ["Route", "graph", "Verified zone exits"],
    locations: ["Map", "graph", "Wiki locations"],
    graph: ["Graph", "graph", "Connected facts from the local wiki"],
    wiki: ["Wiki", "wiki", "HorizonXI wiki pages"],
    web: ["Web", "web", "Forum search with your permission"],
    self: ["Profile", "perso", "Your character sheet"],
    gil: ["Profile", "perso", "Your saved gil balance"],
    craft: ["Crafts", "perso", "Your craft levels and wiki recipes"],
    price: ["AH price", "price", "Auction House prices (PSXI)"],
    map: ["Map", "graph", "Atlas maps"],
    missions: ["Missions", "perso", "Your missions and the wiki"],
    job_level: ["Profile", "perso", "Trained job and support levels"],
    nation_rank: ["Missions", "perso", "Your nation rank and the wiki"],
    job_unlock: ["Wiki", "wiki", "Job unlock quests"],
    era75: ["Level 75", "wiki", "Outside the level 75 era"],
    general: ["AI", "ia", "General model knowledge without a source"],
    clarify: ["Clarification", "ia", "Eleven Companion needs more information"],
    wiki_pending: ["Pending", "ia", "The wiki is still loading"],
    agent: ["AI + tools", "graph", "Profile, knowledge graph and wiki tools used by the local model"],
  };
  const BADGE = { horizon: ["Horizon", "horizon"], base: ["Base game", "base"], forum: ["Forum", "forum"], official: ["Official", "official"] };
  let live = null, replaying = false, oldestId = null, lastQuestion = "";
  const rendered = new Set();
  const chat = () => $("chat");
  let wantBottom = true;
  const chatVisible = () => chat().offsetParent !== null;
  function atBottom() {
    const c = chat();
    return c.scrollHeight - c.scrollTop - c.clientHeight < 32;
  }
  function revealLatest() {
    if (chatVisible()) chat().scrollTop = chat().scrollHeight;
  }
  function keepScroll(fn) {
    fn();
    // A new question or answer resumes following, even if it arrived on another tab.
    if (!replaying) wantBottom = true;
    if (wantBottom) revealLatest();
  }
  chat().addEventListener("scroll", () => { if (chatVisible()) wantBottom = atBottom(); });
  function fitAll() { document.querySelectorAll("#turns .turn").forEach((n) => n._fit && n._fit()); }
  function refitChat() {
    if (!chatVisible()) return;
    fitAll();
    if (wantBottom) revealLatest();
  }
  new ResizeObserver(refitChat).observe(chat());
  if (document.fonts) document.fonts.ready.then(refitChat);
  function badgeOf(s) { return s.badge || (s.rank === 1 ? "horizon" : "base"); }
  function hhmm(ts) {
    const d = ts ? new Date(ts) : new Date();
    return isNaN(d) ? "" : d.toLocaleTimeString("en-US", { hour: "2-digit", minute: "2-digit" });
  }
  function plainText(t) {
    const body = stripSources(t.detail_md || "").replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g, "$1 ($2)").replace(/\*\*|`/g, "");
    const src = (t.sources || []).map((s) => "- " + s.title + " : " + safeUrl(s.url));
    return [t.question, t.spoken, body.trim(), src.length ? "Sources\n" + src.join("\n") : ""].filter(Boolean).join("\n\n");
  }
  async function copyText(text, done) {
    try { await navigator.clipboard.writeText(text); }
    catch (e) {
      const ta = document.createElement("textarea"); ta.value = text; document.body.appendChild(ta);
      ta.select(); document.execCommand("copy"); ta.remove();
    }
    toast(done || "Reply copied");
  }
  function el(tag, cls, text) {
    const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e;
  }
  // t: {id?, ts?, lang, question, spoken, detail_md, sources, map, interrupted}; pending: still being answered
  function renderTurn(t, pending) {
    const root = el("article", "turn");
    if (t.id !== undefined) root.dataset.id = t.id;
    const q = el("div", "q");
    q.append(el("span", "lang", t.lang || ""), el("span", "time", hhmm(t.ts)), el("span", "qtext", t.question || ""));
    root.appendChild(q);
    const a = el("div", "a"); root.appendChild(a);
    const head = el("div", "a-head", "ELEVEN COMPANION");
    const route = ROUTE[t.route];
    if (route) { const tag = el("span", "route " + route[1], route[0]); tag.title = route[2]; head.appendChild(tag); }
    a.appendChild(head);
    const hasBody = !!(t.spoken || t.detail_md);
    if (pending && !hasBody) a.appendChild(el("div", "typing", "…"));
    if (t.spoken && t.spoken.trim() !== stripSources(t.detail_md).trim()) a.appendChild(el("p", "spoken", t.spoken));
    if (pending && hasBody && !t.detail_md) a.appendChild(el("div", "typing", "…"));
    if (t.detail_md) {
      const srcs = t.sources || [];
      const d = el("div", "detail collapsed");
      d.innerHTML = markdown(srcs.length ? stripSources(t.detail_md) : t.detail_md);
      if (t.places?.length) {
        const places = new Map(t.places.map(p => [p.zone, p]));
        d.querySelectorAll("li > strong:first-child").forEach(label => {
          const place = places.get(label.textContent);
          if (!place) return;
          const button = el("button", "linkbtn", place.zone);
          button.type = "button";
          button.title = "Open in Atlas";
          button.addEventListener("click", () => openDestination(place));
          label.replaceWith(button);
        });
      }
      const warns = [];  // ⚠ lines are never collapsed: pulled out and shown above
      d.querySelectorAll("p, li").forEach((n) => {
        if (!n.textContent.trim().startsWith("⚠")) return;
        warns.push(n.textContent.trim());
        const parent = n.parentNode; n.remove();
        if (parent && parent.tagName === "UL" && !parent.children.length) parent.remove();
      });
      for (const w of warns) a.appendChild(el("div", "warn", w));
      a.appendChild(d);
      const more = el("button", "linkbtn", "Show more");
      more.type = "button";
      more.addEventListener("click", () => {
        const c = d.classList.toggle("collapsed");
        d.style.maxHeight = c && d._max ? d._max + "px" : "";
        more.textContent = c ? "Show more" : "Show less";
      });
      a.appendChild(more);
      root._fit = () => {  // only measurable while visible; until then the button stays shown
        if (d.offsetParent === null) return;
        const wasCollapsed = d.classList.contains("collapsed");
        d.classList.remove("collapsed"); d.style.maxHeight = "";
        const top = d.getBoundingClientRect().top, full = d.scrollHeight;
        const lh = parseFloat(getComputedStyle(d).lineHeight) || 26;
        let lines = 0, max = full;
        for (const n of d.querySelectorAll("p, li, pre, table")) {  // measured: margins between blocks count
          if (n.querySelector("li")) continue;
          const r = n.getBoundingClientRect(), nl = Math.max(1, Math.round(r.height / lh));
          if (lines + nl >= 8) { max = Math.min(max, r.top - top + (8 - lines) * lh); lines = 8; break; }
          lines += nl;
        }
        const fits = full <= (lines < 8 ? 8 * lh + 2 : max) + 2;  // measured height vs clipped height
        d._max = fits ? 0 : Math.ceil(max);
        if (wasCollapsed) { d.classList.add("collapsed"); d.style.maxHeight = d._max ? d._max + "px" : ""; }
        more.classList.toggle("hidden", fits && wasCollapsed);
      };
      if (srcs.length) {
        const ul = el("ul", "sources"), prov = provenanceLabels(t.detail_md);
        for (const s of srcs) {
          const li = document.createElement("li"), link = document.createElement("a");
          link.href = safeUrl(s.url); link.target = "_blank"; link.rel = "noopener"; link.textContent = s.title || s.url;
          const [label, cls] = BADGE[badgeOf(s)] || BADGE.base;
          li.append(link, el("span", "tag " + cls, label));
          if (prov[s.url]) li.append(el("span", "prov muted small", " (" + prov[s.url] + ")"));
          ul.appendChild(li);
        }
        a.appendChild(ul);
      }
    }
    // nothing said (a new press cut it before the first sentence): never an empty bubble
    if (t.interrupted || (!pending && !t.error && !String(t.spoken || "").trim() && !String(t.detail_md || "").trim()))
      a.appendChild(el("span", "interrupted", "(interrupted)"));
    if (t.error) a.appendChild(el("span", "interrupted", "(error)"));
    const acts = el("div", "acts");
    if (t.map && t.map.zone) {
      const b = el("button", "linkbtn", "🗺 Show on map"); b.type = "button";
      b.addEventListener("click", () => openDestination(t.map)); acts.appendChild(b);
    }
    if (t.detail_md || t.spoken) {
      const b = el("button", "linkbtn", "Copy"); b.type = "button";
      b.addEventListener("click", () => copyText(plainText(t))); acts.appendChild(b);
    }
    if (acts.children.length) a.appendChild(acts);
    return root;
  }
  function fitTurn(node) { if (node._fit) node._fit(); }
  function updateEmpty() { $("chat-empty").classList.toggle("hidden", $("turns").children.length > 0); }
  function setLive(turn, pending) {
    keepScroll(() => {
      const node = renderTurn(turn, pending);
      if (live && live.node.parentNode) live.node.replaceWith(node); else $("turns").appendChild(node);
      live.node = node; fitTurn(node); updateEmpty();
    });
  }
  function startLive(ev) {
    live = { turn: { lang: ev.lang || "", question: ev.text || "", spoken: "", detail_md: "", sources: [], map: null, interrupted: false }, node: document.createElement("div") };
    lastQuestion = live.turn.question;
    setLive(live.turn, true);
  }
  function liveEvent(fn) {
    return (ev) => {
      if (replaying || !live) return;  // after a reconnect: wait for the "turn" event
      fn(ev, live.turn); setLive(live.turn, true);
    };
  }
  function finishLive(interrupted) {
    if (replaying || !live) return;
    if (interrupted) live.turn.interrupted = true;
    setLive(live.turn, false);
  }
  function onTurnSaved(ev) {  // the server stored the turn: swap the live card for the stored one
    if (!replaying) {
      const revision = ++craftRevision;
      api("GET", "/crafts").then(r => {
        if (revision === craftRevision) profileCrafts(r.crafts);
      }).catch(() => {});
    }
    const t = ev.turn; if (!t || rendered.has(t.id)) return;
    if (!replaying && (t.route === "gil" || /\b(?:gils?|guildes?)\b/i.test(t.question))) refreshProfile();
    rendered.add(t.id);
    keepScroll(() => {
      const node = renderTurn(t, false);
      if (live && live.node.parentNode) { live.node.replaceWith(node); live = null; } else $("turns").appendChild(node);
      fitTurn(node); updateEmpty();
    });
  }
  async function loadHistory(older) {
    let r;
    try { r = await api("GET", "/history?limit=50" + (older && oldestId ? "&before=" + oldestId : "")); }
    catch (e) { showError("Could not read history. " + e.message); return; }
    const list = $("turns"), nodes = [];
    for (const t of r.turns) { if (rendered.has(t.id)) continue; rendered.add(t.id); nodes.push(renderTurn(t, false)); }
    if (r.turns.length) oldestId = Math.min(oldestId || Infinity, r.turns[0].id);
    const c = chat(), before = c.scrollHeight - c.scrollTop;
    const liveNode = live && live.node.parentNode === list ? live.node : null;
    for (const n of nodes) {  // keep cards ordered by id, live (id-less) card last
      const id = +n.dataset.id;
      const next = [...list.children].find((c) => c.dataset.id && +c.dataset.id > id) || liveNode;
      list.insertBefore(n, next);
    }
    nodes.forEach(fitTurn);
    $("btn-more").classList.toggle("hidden", !r.more);
    updateEmpty();
    if (older) c.scrollTop = c.scrollHeight - before; else if (wantBottom) revealLatest();
    if (!older && !mapState && !localAnswer) {
      localAnswer = [...r.turns].reverse().find(t => t.map?.zone)?.map;
    }
  }
  $("btn-more").addEventListener("click", () => loadHistory(true));
  const chatHandlers = {
    question: (ev) => { hidePartial(); if (replaying || !String(ev.text || "").trim()) return; hideYesNo(); $("error").classList.add("hidden"); if (live) finishLive(true); startLive(ev); },
    say: liveEvent((ev, t) => { t.spoken = (t.spoken ? t.spoken + " " : "") + String(ev.text || ""); }),
    // a later Detail in the same turn (late conflict warning) REPLACES the earlier one
    detail: liveEvent((ev, t) => { t.detail_md = String(ev.markdown || ""); t.sources = ev.sources || []; t.places = ev.places || []; }),
    map: (ev) => {
      if (replaying) return;  // A reconnect must not interrupt navigation.
      const destination = {zone:ev.zone, cells:ev.cells || [], targets:ev.targets || []};
      if (live) { live.turn.map = destination; setLive(live.turn, true); }
      localAnswer = destination;
      window.jarvisAtlas.prepare(destination);
    },
    // live transcript while the key is held; the final question replaces it
    partial: (ev) => {
      if (replaying) return;
      const p = $("partial"); p.textContent = String(ev.text || ""); p.classList.remove("hidden");
      chat().scrollTop = chat().scrollHeight;
    },
    done: (ev) => {
      if (live && !replaying && ev.route) live.turn.route = ev.route;
      if (!replaying && ev.pending === "yes_no") showYesNo(); else hideYesNo();
      finishLive(false);
    },
    error: (ev) => { showError(ev.text || "Error"); if (live && !replaying) { live.turn.error = true; finishLive(false); } },
    interrupted: () => finishLive(true),
    turn: onTurnSaved,
  };
  // Eleven Companion asked a yes / no question (search the forums?): it waits 30 s, as the server does
  function hidePartial() { const p = $("partial"); p.classList.add("hidden"); p.textContent = ""; }
  let yesNoTimer = null;
  function hideYesNo() { $("yes-no").classList.add("hidden"); clearTimeout(yesNoTimer); }
  function showYesNo() {
    $("yes-no").classList.remove("hidden");
    clearTimeout(yesNoTimer); yesNoTimer = setTimeout(hideYesNo, 27000);  // hidden before the server's 30 s end
  }
  $("yes-no").querySelectorAll("button[data-answer]").forEach((b) => b.addEventListener("click", async () => {
    hideYesNo();
    try { await api("POST", "/ask", { text: b.dataset.answer, speak: true }); } catch (e) { showError(e.message); }
  }));
  $("ask-form").addEventListener("submit", async () => {
    const input = $("ask-input"), text = input.value.trim(); if (!text) return;
    chat().scrollTop = chat().scrollHeight;
    $("btn-ask").disabled = true;
    try { await api("POST", "/ask", { text, speak: $("ask-speak").checked }); input.value = ""; }
    catch (e) { showError(e.message); }
    $("btn-ask").disabled = !caps.ask_text && caps.ask_text !== undefined;
    input.focus();
  });
  function clearChat() {
    $("turns").innerHTML = ""; live = null; oldestId = null; rendered.clear();
    $("btn-more").classList.add("hidden"); updateEmpty();
  }

  // ---------- map (Leaflet CRS.Simple, pixel coordinates, y down -> lat = -y)
  let mapBounds = null, map = null, mapLayers = null, pinLayer = null, mapDims = null;
  let localAnswer = null;
  function openDestination(destination) {
    if (!destination?.zone) return;
    localAnswer = destination;
    showTab("atlas", null, destination);
  }
  $("atlas-local").addEventListener("click", () => {
    if (localAnswer) {
      const destination = localAnswer;
      localAnswer = null;
      showMap(destination);
    }
    if (map) { map.invalidateSize(); if (mapBounds) map.fitBounds(mapBounds); }
  });
  function ensureMap() {
    if (map) return map;
    map = L.map("map", { crs: L.CRS.Simple, minZoom: -3, maxZoom: 3, zoomSnap: 0.25, attributionControl: false });
    mapLayers = L.layerGroup().addTo(map);
    pinLayer = L.layerGroup().addTo(map);
    map.on("click", onMapClick);
    return map;
  }
  const P = (x, y) => L.latLng(-y, x);
  function colName(i) { return i < 26 ? String.fromCharCode(65 + i) : "A" + String.fromCharCode(65 + i - 26); }
  function parseCell(c) {
    const m = String(c).toUpperCase().match(/^([A-Z]{1,2})\s*-?\s*(\d{1,2})$/);
    if (!m) return null;
    const col = m[1].length === 1 ? m[1].charCodeAt(0) - 65 : 26 + m[1].charCodeAt(1) - 65;
    return { col, row: parseInt(m[2], 10) - 1 };
  }
  let mapRequest = 0;
  async function showMap(ev) {
    const request = ++mapRequest;
    closePinForm();
    setPinMode(false);
    mapState = mapDims = mapBounds = null;
    mapLayers?.clearLayers();
    pinLayer?.clearLayers();
    $("btn-pin").disabled = true;
    $("zone-query").value = ev.zone;
    $("map-title").textContent = ev.zone + (ev.cells && ev.cells.length ? " : " + ev.cells.join(", ") : "");
    $("map-title").classList.remove("muted");
    let info;
    try { info = await api("GET", "/map/" + encodeURIComponent(ev.zone)); }
    catch (e) { if (request === mapRequest) $("map-title").textContent = ev.zone + " (map unavailable " + e.message + ")"; return; }
    if (request !== mapRequest) return;
    const img = new Image();
    img.onload = () => {
      if (request !== mapRequest) return;
      drawMap(info, img.naturalWidth, img.naturalHeight, ev.cells || []);
      mapDims = { w: img.naturalWidth, h: img.naturalHeight, zone: ev.zone };
      loadPins();
    };
    img.onerror = () => { if (request === mapRequest) $("map-title").textContent = ev.zone + " (image not found)"; };
    img.src = info.image_url;
    mapState = ev;
  }
  function drawMap(info, w, h, cells) {
    ensureMap(); mapLayers.clearLayers(); if (pinLayer) pinLayer.clearLayers();
    const bounds = L.latLngBounds(P(0, h), P(w, 0));
    L.imageOverlay(info.image_url, bounds).addTo(mapLayers);
    const box = info.box || [0, 0, w, h];
    const cols = info.cols || settings.map_grid_cols || 15, rows = info.rows || settings.map_grid_rows || 15;
    const [x0, y0, x1, y1] = box, cw = (x1 - x0) / cols, ch = (y1 - y0) / rows;
    const gridStyle = { color: "#ffffff", weight: 1, opacity: 0.35, interactive: false };
    for (let c = 0; c <= cols; c++) L.polyline([P(x0 + c * cw, y0), P(x0 + c * cw, y1)], gridStyle).addTo(mapLayers);
    for (let r = 0; r <= rows; r++) L.polyline([P(x0, y0 + r * ch), P(x1, y0 + r * ch)], gridStyle).addTo(mapLayers);
    const label = (x, y, text) => L.marker(P(x, y), { interactive: false, icon: L.divIcon({ className: "grid-label", html: text, iconSize: [24, 14], iconAnchor: [12, 7] }) }).addTo(mapLayers);
    for (let c = 0; c < cols; c++) label(x0 + (c + 0.5) * cw, y0 + ch * 0.25, colName(c));
    for (let r = 0; r < rows; r++) label(x0 + cw * 0.25, y0 + (r + 0.5) * ch, String(r + 1));
    for (const cell of cells) {
      const p = parseCell(cell); if (!p || p.col >= cols || p.row >= rows) continue;
      L.rectangle([P(x0 + p.col * cw, y0 + p.row * ch), P(x0 + (p.col + 1) * cw, y0 + (p.row + 1) * ch)],
        { color: "#f43f5e", weight: 3, fillColor: "#f43f5e", fillOpacity: 0.7, interactive: false }).addTo(mapLayers);
    }
    mapBounds = bounds; map.invalidateSize(); map.fitBounds(bounds);
  }

  // ---------- player pins (labels and notes are user text: only textContent, never HTML)
  let pinMode = false, pinDraft = null, pinEditId = null;
  const SPOKEN_WORDS = new Set(("where do does can i we you the a an to of in on at for find fish fishing catch buy sell get " +
    "is are what which who there here some about tell show map location locate place near from with and or please jarvis " +
    "area spot zone").split(" "));
  function guessEntity() {
    const q = lastQuestion;
    const words = q.replace(/[?!.,;:]/g, " ").split(/\s+/).filter((w) => w && !SPOKEN_WORDS.has(w.toLowerCase()));
    return (words.join(" ") || q).slice(0, 80);
  }
  function setPinMode(on) {
    pinMode = on && !!mapDims;
    $("btn-pin").classList.toggle("active", pinMode); $("btn-pin").setAttribute("aria-pressed", String(pinMode));
    $("pin-hint").classList.toggle("hidden", !pinMode);
    $("map").classList.toggle("pinning", pinMode);
    if (!pinMode && !pinEditId) closePinForm();
  }
  function closePinForm() { pinDraft = null; pinEditId = null; $("pin-form").classList.add("hidden"); }
  function openPinForm(label, note, cellText) {
    $("pin-label").value = label; $("pin-note").value = note; $("pin-cell").textContent = cellText || "";
    $("pin-form").classList.remove("hidden"); $("pin-label").focus(); $("pin-label").select();
  }
  function onMapClick(e) {
    if (!pinMode || !mapDims) return;
    const x = e.latlng.lng / mapDims.w, y = -e.latlng.lat / mapDims.h;
    if (x < 0 || x > 1 || y < 0 || y > 1) return;
    pinDraft = { zone: mapDims.zone, x, y }; pinEditId = null;
    if (pinLayer) { pinLayer.eachLayer((l) => { if (l._draft) pinLayer.removeLayer(l); }); const m = L.circleMarker(e.latlng, { radius: 6, color: "#facc15", weight: 3, interactive: false }); m._draft = true; m.addTo(pinLayer); }
    openPinForm(guessEntity(), "", "Zone " + mapDims.zone);
  }
  async function loadPins() {
    if (!mapDims || !pinLayer) return;
    const request = mapRequest;
    $("btn-pin").disabled = false; $("btn-pin").title = "";
    let r; try { r = await api("GET", "/pins?zone=" + encodeURIComponent(mapDims.zone)); } catch (e) { return; }
    if (request !== mapRequest) return;
    pinLayer.clearLayers();
    for (const p of r.pins) drawPin(p);
  }
  function drawPin(p) {
    const ll = P(p.x * mapDims.w, p.y * mapDims.h);
    const m = L.marker(ll, { icon: L.divIcon({ className: "", html: '<div class="pin-dot"></div>', iconSize: [16, 16], iconAnchor: [4, 16] }) });
    const tip = document.createElement("span"); tip.textContent = p.label + (p.cell ? " (" + p.cell + ")" : "");
    m.bindTooltip(tip, { permanent: true, direction: "right", offset: [10, -8] });
    const box = document.createElement("div"); box.className = "pin-popup";
    const t = document.createElement("div"); t.className = "pin-title"; t.textContent = p.label;
    const n = document.createElement("div"); n.className = "pin-note"; n.textContent = p.note || "";
    const be = document.createElement("button"); be.className = "btn"; be.textContent = "Edit";
    const bd = document.createElement("button"); bd.className = "btn danger"; bd.textContent = "Delete";
    be.addEventListener("click", () => { map.closePopup(); pinDraft = null; pinEditId = p.id; openPinForm(p.label, p.note || "", "Zone " + p.zone + (p.cell ? " · " + p.cell : "")); });
    bd.addEventListener("click", async () => {
      if (!confirm("Delete pin “" + p.label + "”?")) return;
      try { await api("DELETE", "/pins/" + encodeURIComponent(p.id)); map.closePopup(); toast("Pin deleted"); loadPins(); }
      catch (e) { showError(e.message); }
    });
    box.append(t, n, be, bd); m.bindPopup(box); m.addTo(pinLayer);
  }
  $("btn-pin").addEventListener("click", () => setPinMode(!pinMode));
  $("pin-cancel").addEventListener("click", () => { closePinForm(); setPinMode(false); loadPins(); });
  $("pin-save").addEventListener("click", async () => {
    const label = $("pin-label").value.trim(), note = $("pin-note").value.trim();
    if (!label) { showError("Give the pin a name."); return; }
    try {
      if (pinEditId) await api("PATCH", "/pins/" + encodeURIComponent(pinEditId), { label, note });
      else if (pinDraft) await api("POST", "/pins", Object.assign({ label, note }, pinDraft));
      else return;
      toast("Pin saved"); closePinForm(); setPinMode(false); loadPins();
    } catch (e) { showError("Could not save pin. " + e.message); }
  });
  $("btn-pins-export").addEventListener("click", async () => {
    try {
      const r = await api("GET", "/pins/export");
      const a = document.createElement("a");
      a.href = URL.createObjectURL(new Blob([JSON.stringify(r, null, 2)], { type: "application/json" }));
      a.download = "jarvis-pins.json"; document.body.appendChild(a); a.click(); a.remove();
      $("pins-state").textContent = r.pins.length + " pins exported.";
    } catch (e) { showError(e.message); }
  });
  $("btn-pins-import").addEventListener("click", () => $("pins-file").click());
  $("pins-file").addEventListener("change", async (e) => {
    const f = e.target.files[0]; e.target.value = ""; if (!f) return;
    try {
      const r = await api("POST", "/pins/import", JSON.parse(await f.text()));
      $("pins-state").textContent = r.imported + " pins imported, " + r.total + " total.";
      loadPins();
    } catch (err) { $("pins-state").textContent = "Import failed. " + err.message; }
  });

  // ---------- events (SSE)
  function wikiStatus(ev) {
    if (ev.last_update !== undefined) $("wiki-date").textContent = fmtDate(ev.last_update);
    $("wiki-state").textContent = ev.running ? (ev.text || "updating…") : (ev.error ? "failed " + ev.error : "");
    const base = $("service-wiki");
    base.textContent = ev.running && ev.text ? "Local wiki · " + ev.text : "Local wiki";
    $("btn-wiki").disabled = !!ev.running; $("btn-graph").disabled = !!ev.running; $("btn-wiki2").disabled = !!ev.running;
    $("wiki-date2").textContent = $("wiki-date").textContent;
    $("wiki-state2").textContent = $("wiki-state").textContent ? "· " + $("wiki-state").textContent : "";
    if (!ev.running) graphStatus();
  }
  async function graphStatus() {
    try {
      const g = await api("GET", "/graph-status");
      const when = g.built_at ? fmtDate(g.built_at) : "";
      $("graph-state").textContent = !g.built ? "Not built yet"
        : g.error ? "Last build failed. " + g.error
        : (g.entities ?? 0).toLocaleString("en-US") + " entities · " + (g.edges ?? 0).toLocaleString("en-US") + " links" + (when ? " · " + when : "");
    } catch { $("graph-state").textContent = "Status unavailable"; }
  }
  function setPaused(p) {
    settings._paused = p;
    $("paused-flag").classList.toggle("hidden", !p);
    $("btn-pause").textContent = p ? "Resume" : "Pause";
  }
  let requestedModel = null;
  function onPull(ev) {
    if (requestedModel && requestedModel.name === ev.name && (ev.done || ev.error)) {
      const request = requestedModel;
      requestedModel = null;
      if (ev.done && request.previous === settings.llm_model)
        save({llm_model: request.value}).then(loadModels).catch(() => {});
    }
    const bar = $("pull-bar"), st = $("pull-state");
    bar.classList.remove("hidden");
    if (ev.error) { st.textContent = "Failed " + ev.error; bar.classList.add("hidden"); return; }
    if (ev.done) { st.textContent = ev.name + " installed."; bar.classList.add("hidden"); loadModels(); return; }
    if (ev.total) { bar.max = ev.total; bar.value = ev.completed || 0; }
    st.textContent = ev.name + " : " + (ev.status || "") + (ev.total ? " (" + Math.round(100 * (ev.completed || 0) / ev.total) + " %)" : "");
  }
  function onSetup(ev) {
    const key = String(ev.step || "") + "|" + String(ev.name || "");
    setupState[key] = ev;
    const box = $("setup");
    box.innerHTML = "<strong>First-time setup</strong>" + renderSetup(setupState);
    const busy = Object.values(setupState).some((e) => e.status === "running" || e.status === "error");
    box.classList.toggle("hidden", !busy);
  }
  const handlers = {
    replay_start: () => { clearChat(); replaying = true; },
    replay_end: () => { replaying = false; loadHistory(false); },
    state: (ev) => { if (ev.state === "LISTENING" || ev.state === "SPEAKING") stopPreview(); setState(ev.state); if (ev.state !== "LISTENING") hidePartial(); },
    ...chatHandlers,
    error_clear: () => $("error").classList.add("hidden"),  // e.g. Ollama came back
    wiki_status: wikiStatus,
    paused: (ev) => setPaused(!!ev.paused),
    achievement_update: () => achievements.open(),
    achievement_banner: ev => achievements.banner(ev.item, ev.preview),
    pull: onPull,
    setup: onSetup,
    diag_start: () => { diagLines = []; $("diag-out").textContent = ""; $("diag-state").textContent = "in progress…"; },
    diag: (ev) => { diagLines.push(ev.line); $("diag-out").textContent = diagLines.join("\n"); },
    diag_done: () => { $("diag-state").textContent = "done"; },
    ui: (ev) => ev.tab && showTab(ev.tab),
  };
  function connect() {
    const es = new EventSource("/events");
    es.onopen = () => { $("conn").className = "conn on"; refreshProfile(); };
    es.onerror = () => { $("conn").className = "conn off"; $("connection-text").textContent = "Offline"; };
    es.onmessage = (m) => {
      let ev; try { ev = JSON.parse(m.data); } catch (e) { return; }
      const h = handlers[ev.type]; if (h) { try { h(ev); } catch (e) { console.error(e); } }
    };
  }

  // ---------- settings
  async function save(changes) {
    try {
      if ("tts_volume" in changes || "tts_length_scale" in changes) stopPreview();
      const r = await api("POST", "/settings", changes);
      settings = Object.assign(settings, r.settings);
      if ("tts_volume" in changes || "tts_length_scale" in changes) paintVoices();
      if ("llm_model" in changes || "character_name" in changes) refreshProfile();
      if (r.restart_required) banner("These settings will apply after restarting Eleven Companion. " + (r.pending || []).join(", ") + ".");
      toast("Saved");
      return r;
    } catch (e) { showError("Unable to save settings. " + e.message); fillSettings(); throw e; }
  }
  function fillSettings() {
    document.querySelectorAll("[data-key]").forEach((el) => {
      const v = settings[el.dataset.key]; if (v === undefined) return;
      if (el.type === "checkbox") el.checked = !!v;
      else if (el.tagName === "TEXTAREA") el.value = String(v).split(/\s*;\s*/).filter(Boolean).join("\n");
      else el.value = v;
    });
    $("hotkey-name").textContent = settings.hotkey || "?";
    paintPadBindings();
    $("out-volume").textContent = Math.round((settings.tts_volume ?? 1) * 100) + " %";
    const speed = 1 / (settings.tts_length_scale || 1);
    $("speed").value = speed.toFixed(2); $("out-speed").textContent = "× " + speed.toFixed(2);
    $("token-state").textContent = settings.psxi_token_set ? "Token saved." : "Prices disabled. No token set.";
  }
  function fillSelect(sel, items, current, extra) {
    sel.innerHTML = "";
    for (const [value, label] of extra.concat(items)) {
      const o = document.createElement("option"); o.value = value; o.textContent = label; sel.appendChild(o);
    }
    if (current && ![...sel.options].some((o) => o.value === current)) {
      const o = document.createElement("option"); o.value = current; o.textContent = current + " (absent)"; sel.appendChild(o);
    }
    sel.value = current || "";
  }
  async function loadModels() {
    const sel = $("llm_model");
    try {
      const r = await api("GET", "/models");
      fillSelect(sel, r.models.map((m) => [m.name, m.name + " : " + m.size_gb + " GB" + (m.vram_warning ? " (uses over 7 GB of VRAM)" : "")]), settings.llm_model, []);
      $("models-note").textContent = r.models.length + " models installed in Ollama.";
    } catch (e) {
      fillSelect(sel, [], settings.llm_model, []);
      $("models-note").textContent = e.message;
    }
  }
  async function loadDevices() {
    try {
      const r = await api("GET", "/devices");
      const tag = (d) => d.name + (d.bluetooth ? " (Bluetooth)" : "");
      fillSelect($("input_device"), r.input.map((d) => [d.name, tag(d)]), settings.input_device, [["", "Default microphone (communications)"]]);
      // empty setting = the effective default (Bluetooth present -> follow communications)
      fillSelect($("output_device"), r.output.map((d) => [d.name, tag(d)]), settings.output_device || r.default_output || effective.output_device || "",
        [["", "Default system output"], [r.communications, "Use communications device (Bluetooth)"]]);
    } catch (e) {
      fillSelect($("input_device"), [], settings.input_device, [["", "Default microphone"]]);
      fillSelect($("output_device"), [], settings.output_device, [["", "Default output"]]);
      $("models-note").textContent = e.message;
    }
  }
  let voices = {}, selectedVoice = "", preview = null, applyingVoice = false;
  let selectedSpeaker = 0, legacyVoice = "";
  function voiceLabel(id, speaker) {
    const v = voices[id];
    if (!v) return legacyVoice;
    return v.name + (v.quality ? " · " + v.quality : "") + (v.speakers?.length ? " · #" + speaker : "");
  }
  function voiceChoice() {
    return {voice_en:selectedVoice, voice_speaker:selectedSpeaker};
  }
  function paintVoices(message) {
    const v = voices[selectedVoice], current = settings.voice_en;
    const active = selectedVoice === current && selectedSpeaker === (settings.voice_speaker || 0);
    $("voice-current").textContent = "Current · " + voiceLabel(current, settings.voice_speaker || 0);
    for (const engine of ["Kokoro", "Piper"]) {
      const b = $("engine-" + engine.toLowerCase());
      b.setAttribute("aria-pressed", String(engine === v?.engine));
      b.disabled = applyingVoice;
    }
    for (const b of $("voice-list").children) {
      b.setAttribute("aria-pressed", String(b.dataset.voice === selectedVoice));
      b.disabled = applyingVoice;
    }
    for (const id of ["voice-model", "voice-speaker", "speaker-prev", "speaker-next"]) $(id).disabled = applyingVoice;
    $("voice-speaker").value = String(selectedSpeaker);
    $("voice-preview").disabled = !v || applyingVoice || settings.tts_volume === 0;
    $("voice-preview").textContent = preview ? "■ Stop" : v?.installed ? "▶ Preview" : "Download & preview";
    $("voice-apply").disabled = !v || !v.installed || active || applyingVoice || (!!preview && !preview.audio);
    $("voice-apply").textContent = v && !active ? "Use " + v.name + (v.speakers?.length ? " #" + selectedSpeaker : "") : "In use";
    $("voice-note").textContent = message || (!v ? "" : settings.tts_volume === 0 ?
      "Raise Voice volume to hear the preview." : v.installed ?
      "Preview uses your speaking speed and volume." :
      v.engine === "Kokoro" ? "One 354 MB download for all Kokoro voices. Runs locally on CPU." :
      "One-time download · " + v.mb + " MB" + (v.speakers?.length ? " for all " + v.speakers.length + " speakers." : ". Runs locally."));
  }
  function stopPreview(message) {
    if (!preview) return;
    preview.controller.abort();
    if (preview.audio) {
      preview.audio.pause();
      URL.revokeObjectURL(preview.audio.src);
    }
    preview = null;
    paintVoices(message);
  }
  function voiceOption(value, label) {
    const option = el("option", "", label);
    option.value = String(value);
    return option;
  }
  function chooseVoice(id) {
    stopPreview();
    selectedVoice = id;
    const speakers = voices[id]?.speakers || [];
    selectedSpeaker = id === settings.voice_en ? (settings.voice_speaker || 0) : 0;
    $("speaker-controls").hidden = !speakers.length;
    $("speaker-count").textContent = "Speaker · " + speakers.length + " available";
    $("voice-speaker").replaceChildren(...speakers.map((label, i) => voiceOption(i, "#" + i + " · " + label)));
    paintVoices();
  }
  function chooseSpeaker(index) {
    stopPreview();
    const count = voices[selectedVoice]?.speakers?.length;
    if (!count) return;
    selectedSpeaker = (index + count) % count;
    paintVoices();
  }
  $("voice-model").onchange = e => chooseVoice(e.target.value);
  $("voice-speaker").onchange = e => chooseSpeaker(Number(e.target.value));
  $("speaker-prev").onclick = () => chooseSpeaker(selectedSpeaker - 1);
  $("speaker-next").onclick = () => chooseSpeaker(selectedSpeaker + 1);
  function loadVoices(catalog, current) {
    stopPreview();
    voices = catalog || {};
    legacyVoice = current || "";
    showEngine(voices[settings.voice_en]?.engine || "Piper");
  }
  $("engine-kokoro").onclick = () => showEngine("Kokoro");
  $("engine-piper").onclick = () => showEngine("Piper");
  function showEngine(engine) {
    stopPreview();
    const piper = engine === "Piper";
    const items = Object.entries(voices).filter(([,v]) => v.engine === engine);
    const active = items.find(([id]) => id === settings.voice_en);
    const id = (active || items.find(([key]) => key === "en_US-libritts-high") || items[0])?.[0] || "";
    $("voice-model-label").hidden = !piper;
    $("voice-list").hidden = piper;
    if (piper) {
      $("voice-model").replaceChildren(...items.map(([key, v]) => voiceOption(key,
        v.name + " · " + v.quality + (v.speakers?.length ? " · " + v.speakers.length + " speakers" : "") +
        (v.installed ? " · Installed" : ""))));
      $("voice-model").value = id;
    } else {
      $("voice-list").replaceChildren(...items.map(([key, v]) => {
        const b = el("button", "btn");
        b.type = "button";
        b.dataset.voice = key;
        b.append(el("strong", "", v.name), el("small", "", "US · English"));
        b.onclick = () => chooseVoice(key);
        return b;
      }));
    }
    chooseVoice(id);
  }
  $("voice-preview").onclick = async () => {
    if (preview) { stopPreview(); return; }
    const id = selectedVoice, v = voices[id];
    const job = preview = {controller: new AbortController()};
    paintVoices(v.installed ? "Preparing " + v.name + "…" : "Downloading " + v.name + " for offline use…");
    try {
      const r = await fetch("/voices/preview", {method:"POST", signal:job.controller.signal,
        headers:{"X-Jarvis-Token":TOKEN, "Content-Type":"application/json"}, body:JSON.stringify(voiceChoice())});
      if (!r.ok) throw new Error((await r.json()).detail || "Preview failed.");
      const wav = await r.blob();
      if (preview !== job) return;
      if (!v.installed && v.engine === "Piper") {
        const option = $("voice-model").selectedOptions?.[0];
        if (option) option.textContent += " · Installed";
      }
      v.installed = true;
      if (v.engine === "Kokoro") {
        for (const other of Object.values(voices)) if (other.engine === "Kokoro") other.installed = true;
      }
      const audio = job.audio = new Audio(URL.createObjectURL(wav));
      audio.onended = () => { if (preview === job) stopPreview(); };
      await audio.play();
      if (preview === job) paintVoices("Playing " + voiceLabel(id, selectedSpeaker) + " · " + $("out-speed").textContent);
    } catch (e) {
      if (preview === job) stopPreview(e.message);
    }
  };
  $("voice-apply").onclick = async () => {
    stopPreview();
    applyingVoice = true;
    paintVoices("Checking voice…");
    try { await save(voiceChoice()); }
    catch { /* save shows the error and keeps the previous voice */ }
    finally { applyingVoice = false; paintVoices(); }
  };
  async function loadSettings() {
    try {
      const r = await api("GET", "/settings");
      settings = Object.assign(settings, r.settings); effective = r.effective || {};
      fillSettings();
      if (r.hardware) {
        const h = r.hardware;
        $("hardware-note").textContent = [h.gpu, h.vram_mb ? (h.vram_mb / 1024).toFixed(1) + " GB dedicated" : "",
          h.ram_gb ? h.ram_gb + " GB RAM" : "", h.threads + " CPU threads"].filter(Boolean).join(" · ");
        $("recommended-model").textContent = "Recommended · " + h.recommended;
      }
      loadVoices(r.voices, r.current_voice);
      caps = await api("GET", "/capabilities");
      applyCaps();
      loadModels(); loadDevices();
    } catch (e) { showError("Unable to load settings. " + e.message); }
  }
  function applyCaps() {
    $("controller-ptt").hidden = !caps.capture_controller;
    const need = { "btn-capture": "capture_key", "btn-char": "check_character", "btn-cache": "clear_cache",
      "btn-pause": "set_paused", "btn-wiki": "on_update_wiki", "btn-wiki2": "on_update_wiki", "btn-graph": "rebuild_graph",
      "btn-ask": "ask_text", "btn-diag-quick": "run_diag", "btn-diag-full": "run_diag" };
    for (const [id, cap] of Object.entries(need)) {
      const el = $(id); if (!el) continue;
      el.disabled = !caps[cap]; el.title = caps[cap] ? "" : "not yet available";
    }
  }
  document.querySelectorAll("[data-key]").forEach((el) => {
    el.addEventListener("change", () => {
      const k = el.dataset.key;
      let v = el.type === "checkbox" ? el.checked : el.value;
      if (el.type === "range") v = parseFloat(v);
      if (el.type === "number") v = parseInt(v, 10);
      if (el.tagName === "TEXTAREA") v = v.split("\n").map((x) => x.trim()).filter(Boolean).join(" ; ");  // one line in config.toml
      save({ [k]: v }).then(() => { if (k.startsWith("map_grid") && mapState) showMap(mapState); }).catch(() => {});
    });
  });
  document.querySelector('[data-key="tts_volume"]').addEventListener("input", (e) => { $("out-volume").textContent = Math.round(e.target.value * 100) + " %"; });
  $("speed").addEventListener("input", (e) => { $("out-speed").textContent = "× " + parseFloat(e.target.value).toFixed(2); });
  $("speed").addEventListener("change", (e) => {
    const ls = Math.round((1 / parseFloat(e.target.value)) * 100) / 100;
    save({ tts_length_scale: Math.min(2, Math.max(0.5, ls)) }).catch(() => {});
  });
  document.querySelectorAll("[data-shortcut]").forEach((b) => b.addEventListener("click", async () => {
    if (requestedModel) return;
    try {
      const r = await api("GET", "/settings");
      const name = r.model_shortcuts[b.dataset.shortcut];
      const value = b.dataset.shortcut === "recommended" ? "auto" : name;
      const available = await api("GET", "/models");
      if (available.models.some(m => m.name === name)) {
        await save({llm_model: value});
        await loadModels();
      } else {
        if (requestedModel) return;
        requestedModel = {name, value, previous: settings.llm_model};
        await api("POST", "/models/pull", {name});
      }
    } catch (e) {
      requestedModel = null;
      showError("Could not select the model. " + e.message);
    }
  }));
  $("btn-delete-model").addEventListener("click", async () => {
    const name = $("llm_model").value;
    if (!name || !confirm("Delete " + name + " from Ollama?")) return;
    try { await api("DELETE", "/models/" + encodeURIComponent(name)); toast(name + " removed"); loadModels(); }
    catch (e) { showError(e.message); }
  });
  $("btn-pull").addEventListener("click", async () => {
    const name = $("pull-name").value.trim(); if (!name) return;
    try { await api("POST", "/models/pull", { name }); $("pull-state").textContent = name + " starting…"; }
    catch (e) { showError(e.message); }
  });
  let padCapture = null, padSaving = false;
  const padHint = "Add a button or combination on any connected controller. The game still receives these buttons.";
  function padLabel(binding) {
    const names = {A:"A / ×", B:"B / ○", X:"X / □", Y:"Y / △", LT:"LT / L2", RT:"RT / R2",
      LB:"LB / L1", RB:"RB / R1", LS:"LS / L3", RS:"RS / R3", Back:"Back / Share", Start:"Start / Options",
      Up:"D-pad ↑", Down:"D-pad ↓", Left:"D-pad ←", Right:"D-pad →"};
    return binding.split("+").map(k => names[k] || k.replace(/^B(\d+)$/, "Button $1")
      .replace(/^H(\d+)(\w+)$/, "Hat $1 $2")).join(" + ");
  }
  function paintPadBindings(message) {
    const list = $("pad-bindings"), add = $("pad-add");
    const bindings = settings.controller_bindings || [];
    list.replaceChildren();
    $("controller-ptt").setAttribute("aria-busy", String(!!padCapture));
    add.textContent = padCapture ? "Cancel" : "Add shortcut";
    add.disabled = padSaving || !!padCapture?.cancelled;
    $("pad-hint").textContent = message || (padCapture
      ? "Release all buttons, then hold your shortcut and let go within 15 seconds." : padHint);
    for (const binding of bindings) {
      const row = document.createElement("div"), label = document.createElement("code");
      row.className = "row";
      label.textContent = padLabel(binding);
      const remove = document.createElement("button");
      remove.type = "button"; remove.className = "btn";
      remove.textContent = "Remove";
      remove.setAttribute("aria-label", "Remove " + label.textContent);
      remove.disabled = !!padCapture || padSaving;
      remove.onclick = () => savePadBindings(bindings.filter(b => b !== binding));
      row.append(label, remove); list.append(row);
    }
  }
  async function savePadBindings(bindings) {
    padSaving = true;
    paintPadBindings("Saving…");
    try { await save({controller_bindings: bindings}); }
    catch { /* save already reports errors */ }
    finally { padSaving = false; paintPadBindings(); }
  }
  function cancelPadCapture() {
    if (!padCapture || padCapture.cancelled) return;
    padCapture.cancelled = true;
    paintPadBindings("Cancelling…");
    api("POST", "/controller/cancel").catch(() => {});
  }
  $("pad-add").addEventListener("click", async () => {
    if (padCapture) return cancelPadCapture();
    const request = padCapture = {cancelled: false};
    paintPadBindings();
    let result, message;
    try { result = await api("POST", "/controller/capture"); }
    catch (e) { message = e.message; }
    padCapture = null;
    if (request.cancelled || !result) return paintPadBindings(request.cancelled ? "" : message);
    const saved = settings.controller_bindings || [];
    if (saved.includes(result.binding)) return paintPadBindings("That shortcut is already assigned.");
    await savePadBindings([...saved, result.binding]);
  });
  $("btn-capture").addEventListener("click", async () => {
    const b = $("btn-capture"); b.disabled = true; b.textContent = "Press the new key…";
    try {
      const r = await api("POST", "/hotkey/capture", { timeout: 10 });
      await save({ hotkey: r.key }); $("hotkey-name").textContent = r.key;
    } catch (e) { showError(e.message); }
    b.disabled = false; b.textContent = "Press a key to change";
  });
  $("btn-token").addEventListener("click", async () => {
    await save({ psxi_token: $("psxi_token").value.trim() }).catch(() => {});
    $("psxi_token").value = ""; fillSettings();
  });
  $("btn-char").addEventListener("click", async () => {
    const name = document.querySelector('[data-key="character_name"]').value.trim();
    $("char-state").textContent = "Checking…";
    try { const r = await api("POST", "/character/check", { name }); $("char-state").textContent = name + " : " + r.job; }
    catch (e) { $("char-state").textContent = e.message; }
  });
  $("btn-pause").addEventListener("click", async () => {
    try { const r = await api("POST", "/pause", { paused: !settings._paused }); setPaused(r.paused); }
    catch (e) { showError(e.message); }
  });
  $("btn-cache").addEventListener("click", async () => {
    try { await api("POST", "/cache/clear"); toast("Cache cleared"); } catch (e) { showError(e.message); }
  });
  $("btn-chat-copy").addEventListener("click", async () => {
    let turns = [], before = null, r;
    try {
      do {  // every stored turn, oldest first (the page may show only the latest ones)
        r = await api("GET", "/history?limit=300" + (before ? "&before=" + before : ""));
        turns = r.turns.concat(turns);
        before = r.turns.length ? r.turns[0].id : null;
      } while (r.more && before);
    } catch (e) { showError(e.message); return; }
    if (!turns.length) { toast("No messages to copy"); return; }
    const text = turns.map((t) => {
      const [q, ...rest] = plainText(t).split("\n\n");
      const route = ROUTE[t.route] ? " (" + ROUTE[t.route][0] + ")" : "";
      return "[" + hhmm(t.ts) + "] You · " + q + "\n\nEleven Companion" + route + " : " + rest.join("\n\n");
    }).join("\n\n----------\n\n");
    copyText(text, "Conversation copied (" + turns.length + " turns)");
  });
  $("btn-chat-clear").addEventListener("click", async () => {
    if (!confirm("Clear the conversation and start over? Your settings and saved levels will be kept.")) return;
    try { await api("DELETE", "/history"); clearChat(); toast("Conversation cleared"); } catch (e) { showError(e.message); }
  });
  $("btn-history-clear").addEventListener("click", async () => {
    if (!confirm("Clear the entire chat history?")) return;
    try { await api("DELETE", "/history"); clearChat(); toast("History cleared"); } catch (e) { showError(e.message); }
  });
  async function updateWiki() {
    try { await api("POST", "/update-wiki"); wikiStatus({ running: true }); } catch (e) { showError(e.message); }
  }
  $("btn-wiki").addEventListener("click", updateWiki);
  $("btn-graph").addEventListener("click", async () => {
    try {
      const r = await api("POST", "/rebuild-graph");
      if (r.running) toast("An update is already running");
      else wikiStatus({ running: true, text: "Building the knowledge graph (about 2 minutes)…" });
    } catch (e) { showError(e.message); }
  });
  $("btn-wiki2").addEventListener("click", updateWiki);

  // ---------- Character (names, item labels and craft values are text: textContent only)
  const EQUIP_LABEL = { main: "Main", sub: "Sub", ranged: "Ranged", ammo: "Ammo", head: "Head", neck: "Neck", ear1: "Ear 1", ear2: "Ear 2",
    body: "Body", hands: "Hands", ring1: "Ring 1", ring2: "Ring 2", back: "Back", waist: "Waist", legs: "Legs", feet: "Feet" };
  let charData = null, bazaarData = null, selectedItem = null;
  const ageText = (s) => (s == null ? "" : s < 60 ? "Updated just now" : "Updated " + Math.floor(s / 60) + " min ago");
  function charMsg(text, warn, link) {
    const m = $("char-msg");
    m.textContent = text || ""; m.classList.toggle("hidden", !text); m.classList.toggle("warn", !!warn);
    if (text && link) {
      m.append(" ");
      const a = el("a", "", "Open Settings"); a.href = "#";
      a.addEventListener("click", (e) => { e.preventDefault(); showTab("settings"); });
      m.appendChild(a);
    }
  }
  function iconImg(itemid, name) {
    const i = document.createElement("img"); i.alt = ""; i.loading = "lazy";
    i.src = "/icons/" + (itemid == null ? 0 : itemid) + ".png"; if (name) i.title = name; return i;
  }
  function renderSheet(d) {
    const head = $("char-head");
    const ch = d.character;
    head.classList.toggle("hidden", !ch);
    $("equip-grid").replaceChildren(); $("job-grid").replaceChildren(); $("job-progress").replaceChildren();
    $("gear-card").classList.toggle("hidden", !ch);
    $("jobs-card").classList.toggle("hidden", !ch);
    $("item-detail").classList.add("hidden");
    selectedItem = null;
    if (!ch) return;
    $("ch-initial").textContent = ch.name.slice(0, 1);
    showPortrait($("ch-portrait"), ch.avatar);
    $("ch-name").textContent = ch.name;
    $("ch-jobs").textContent = ch.main_job + " " + ch.main_level + (ch.sub_job ? " / " + ch.sub_job + " " + ch.sub_level : "");
    $("ch-nation").textContent = [ch.nation, ch.rank].filter(Boolean).join(" · ");
    $("ch-ls").textContent = ch.linkshell || "";
    $("ch-ls").title = "Linkshell";
    $("ch-ls").classList.toggle("hidden", !ch.linkshell);
    if (ch.linkshell && /^rgb\(\d{1,3},\s*\d{1,3},\s*\d{1,3}\)$/.test(ch.linkshell_color)) {
      const pearl = el("span", "", "● ");
      pearl.style.color = ch.linkshell_color;
      $("ch-ls").prepend(pearl);
    }
    $("ch-status").textContent = [!d.offline && ch.online != null && (ch.online ? "Online" : "Offline"),
      ch.mentor && "Mentor"].filter(Boolean).join(" · ");
    $("ch-comment").textContent = ch.search_comment || "";
    for (const e of d.equipment) {
      const b = el("button", "slot " + (e.name ? "full" : "empty")); b.type = "button";
      b.title = e.name || "(empty) " + (EQUIP_LABEL[e.slot] || e.slot);
      b.disabled = !e.name;
      b.setAttribute("aria-label", b.title);
      if (e.name) b.appendChild(iconImg(e.itemid, e.name));
      b.appendChild(el("span", "slot-name", e.name ? "" : EQUIP_LABEL[e.slot] || e.slot));
      if (e.name) b.addEventListener("click", () => showItem(e, b));
      $("equip-grid").appendChild(b);
    }
    for (const j of d.jobs) {
      const n = el("div", "job" + (j.unlocked ? "" : " off") + (j.main ? " main" : "") + (j.sub ? " jsub" : ""));
      n.append(el("span", "l", String(j.level)), el("span", "j", j.job));
      $("job-grid").appendChild(n);
    }
    for (const key of ["main", "sub"]) {
      const job = ch[key + "_job"], level = ch[key + "_level"];
      if (!job || level == null) continue;
      const label = el("label", "job-meter");
      const bar = el("progress");
      bar.max = 75; bar.value = level;
      label.append(el("span", "", (key === "main" ? "Main · " : "Support · ") + job),
        el("span", "", level + " / 75"), bar);
      $("job-progress").appendChild(label);
    }
  }
  function renderCrafts(crafts) {
    const g = $("craft-grid"); g.replaceChildren();
    for (const name of Object.keys(crafts)) {
      const row = el("div", "craft"), val = crafts[name];
      const btn = el("button", "cv", val == null ? "—" : String(val)); btn.type = "button"; btn.title = "Edit";
      btn.setAttribute("aria-label", "Edit " + name + " · " + btn.textContent);
      row.append(el("span", "cn", name), btn);
      btn.addEventListener("click", () => {
        const inp = document.createElement("input"); inp.type = "number"; inp.min = 0; inp.max = 100;
        inp.setAttribute("aria-label", name);
        inp.value = val == null ? "" : val;
        btn.replaceWith(inp); inp.focus(); inp.select();
        let done = false;
        const save = async () => {
          if (done) return; done = true;
          const raw = inp.value.trim();
          try {
            const r = await api("PUT", "/crafts", { name, level: raw === "" ? null : parseInt(raw, 10) });
            ++craftRevision;  // Ignore older profile responses still in flight.
            renderCrafts(r.crafts); profileCrafts(r.crafts); toast("Saved");
          } catch (e) { toast(e.message); renderCrafts(crafts); }
        };
        inp.addEventListener("blur", save);
        inp.addEventListener("keydown", (ev) => { if (ev.key === "Enter") save(); if (ev.key === "Escape") { done = true; renderCrafts(crafts); } });
      });
      g.appendChild(row);
    }
  }
  function renderBazaar(d) {
    const body = $("bz-body"); body.replaceChildren();
    const rows = d ? d.rows : [];
    const ok = d && (d.status === "ok" || d.offline);
    $("bz-empty").classList.toggle("hidden", !(d && d.status === "ok" && !rows.length));
    $("bz-table").classList.toggle("hidden", !rows.length);
    if (d && d.status === "no_name") { $("bz-empty").textContent = "No character set."; $("bz-empty").classList.remove("hidden"); }
    else if (d && d.status === "down" && !rows.length) { $("bz-empty").textContent = "Bazaar unavailable (offline)."; $("bz-empty").classList.remove("hidden"); }
    else if (ok) $("bz-empty").textContent = "Your bazaar is empty.";
    for (const r of rows) {
      const tr = document.createElement("tr");
      const td0 = document.createElement("td"); td0.appendChild(iconImg(r.itemid, r.name));
      const td2 = el("td", "n", String(r.quantity)), td3 = el("td", "n", r.price.toLocaleString("en-US") + " gil");
      tr.append(td0, el("td", "", r.name), td2, td3); body.appendChild(tr);
    }
  }
  function showGil(amount) {
    $("profile-gil").textContent = amount == null ? "—" : amount.toLocaleString("en-US");
    $("ch-gil").textContent = amount == null ? "Enter gil" : amount.toLocaleString("en-US") + " g";
  }
  function editGil(open) {
    $("gil-form").classList.toggle("hidden", !open);
    $("gil-edit").setAttribute("aria-expanded", String(open));
    $("gil-input").value = charData?.gil ?? "";
    if (open) $("gil-input").focus();
  }
  $("gil-edit").addEventListener("click", () => editGil($("gil-form").classList.contains("hidden")));
  $("gil-cancel").addEventListener("click", () => editGil(false));
  $("gil-form").addEventListener("submit", async ev => {
    ev.preventDefault();
    const name = charData?.name, input = $("gil-input");
    if (!name || !input.reportValidity()) return;
    try {
      const r = await api("PUT", "/gil", { name, gil: input.value === "" ? null : input.valueAsNumber });
      if (charData?.name !== name) return;
      charData.gil = r.gil;
      showGil(r.gil);
      editGil(false);
      toast(r.gil == null ? "Balance cleared" : "Balance saved");
    } catch (e) { showError(e.message); }
  });
  function applyChar(d) {
    profileSheet(d);
    charData = d;
    editGil(!!d.name && !d.character);
    const age = $("char-age"); age.textContent = d.offline ? "offline · last known profile" : ageText(d.updated_ago_s);
    if (d.status === "no_name") charMsg("No character name set.", false, true);
    else if (d.status === "not_found") charMsg("Character “" + d.name + "” not found on HorizonXI. Check your name in Settings.", true, true);
    else if (d.status === "down" && !d.character) charMsg("The HorizonXI API is currently offline.", true);
    else charMsg(d.offline ? "Offline. Showing the last known profile." : "", d.offline);
    renderSheet(d); renderCrafts(d.crafts || {});
  }
  async function loadCharacter(refresh, shortcut) {
    $("btn-char-refresh").disabled = true;
    try { applyChar(refresh ? await api("POST", "/character/refresh") : await api("GET", "/character")); }
    catch (e) { charMsg("Profile unavailable. " + e.message, true); }
    if ($("tab-character").classList.contains("active")) {
      if (shortcut === "crafts") $("craft-card").scrollIntoView({block: "nearest"});
    }
    try { renderBazaar(await api("GET", "/character/bazaar")); }
    catch (e) { toast("Bazaar unavailable. " + e.message); }
    $("btn-char-refresh").disabled = false;
  }
  function showSub(name) {
    document.querySelectorAll("[data-sub]").forEach((b) => {
      b.classList.toggle("active", b.dataset.sub === name);
      b.setAttribute("aria-pressed", String(b.dataset.sub === name));
    });
    document.querySelectorAll(".subpanel").forEach((p) => p.classList.toggle("active", p.id === "sub-" + name));
  }
  document.querySelectorAll("[data-sub]").forEach((b) => b.addEventListener("click", () => showSub(b.dataset.sub)));
  $("btn-char-refresh").addEventListener("click", () => loadCharacter(true));
  async function showItem(e, btn) {
    document.querySelectorAll(".slot.sel").forEach((n) => n.classList.remove("sel")); btn.classList.add("sel");
    selectedItem = e.name;
    $("item-detail").classList.remove("hidden");
    $("id-name").textContent = e.name; $("id-icon").src = "/icons/" + (e.itemid == null ? 0 : e.itemid) + ".png";
    $("id-facts").textContent = "Loading…";
    try {
      const d = await api("GET", "/item?name=" + encodeURIComponent(e.name));
      if (selectedItem !== e.name) return;
      const f = d.facts;
      if (!f) $("id-facts").textContent = "No official listing for this item.";
      else {
        const flags = [f.rare ? "Rare" : "", f.ex ? "Ex" : "", f.ah === false ? "Not auctionable" : ""].filter(Boolean).join(" · ");
        $("id-facts").textContent = [f.desc ? String(f.desc).replace(/\n/g, " ") : "", flags].filter(Boolean).join("\n");
      }
    } catch (err) { $("id-facts").textContent = "Official listing unavailable."; }
  }
  $("id-close").addEventListener("click", () => { $("item-detail").classList.add("hidden"); selectedItem = null; });
  $("id-ask").addEventListener("click", async () => {
    if (!selectedItem) return;
    askAbout(selectedItem);
  });

  // ---------- Recherche: field, suggestions, card loading (renderers are defined at the top)
  const RECENT_KEY = "jarvis-recherches";
  let sugg = [], suggActive = -1, suggSeq = 0, suggTimer = null, cardSeq = 0, currentCard = null;
  function recent() { try { const r = JSON.parse(localStorage.getItem(RECENT_KEY) || "[]"); return Array.isArray(r) ? r.filter((x) => typeof x === "string").slice(0, 5) : []; } catch (e) { return []; } }
  function addRecent(t) {
    const r = [t].concat(recent().filter((x) => x !== t)).slice(0, 5);
    try { localStorage.setItem(RECENT_KEY, JSON.stringify(r)); } catch (e) { /* private mode */ }
    renderRecent();
  }
  function renderRecent() {
    const r = recent();
    $("search-recent").innerHTML = r.length ? '<span class="muted small">Recent</span> ' + r.map((t) => '<button type="button" class="chip light" data-card="' + attr(t) + '">' + esc(t) + "</button>").join("") : "";
  }
  function closeSugg() { sugg = []; suggActive = -1; $("search-list").classList.add("hidden"); $("search-input").setAttribute("aria-expanded", "false"); }
  function drawSugg() {
    const l = $("search-list");
    l.innerHTML = renderSuggest(sugg, suggActive);
    l.classList.toggle("hidden", !sugg.length); $("search-input").setAttribute("aria-expanded", String(!!sugg.length));
  }
  async function fetchSugg(q) {
    const seq = ++suggSeq;
    let r; try { r = await api("GET", "/search/suggest?q=" + encodeURIComponent(q)); } catch (e) { if (seq === suggSeq) { closeSugg(); } return; }
    if (seq !== suggSeq || $("search-input").value.trim() !== q) return;
    sugg = r || []; suggActive = sugg.length ? 0 : -1; drawSugg();
  }
  async function openCard(title, fuzzy) {
    closeSugg(); suggSeq++;
    const seq = ++cardSeq, box = $("search-card");
    box.innerHTML = '<p class="muted">Loading…</p>';
    let c;
    try { c = await api("GET", "/card?title=" + encodeURIComponent(title) + (fuzzy ? "&fuzzy=1" : "")); }
    catch (e) { if (seq === cardSeq) box.innerHTML = '<p class="muted">' + esc(e.message) + "</p>"; return; }
    if (seq !== cardSeq) return;
    currentCard = c; box.innerHTML = renderCard(c);
    $("search-input").value = c.title; addRecent(c.title);
    if (c.kind === "item") { loadPrices(c.title, seq); loadUsed(c.title, seq); }
  }
  async function loadUsed(title, seq) {
    let d; try { d = await api("GET", "/card/used?title=" + encodeURIComponent(title)); } catch (e) { return; }
    if (seq !== cardSeq || !d || !d.used_in || !d.used_in.length) return;
    const box = $("card-used"), secEl = $("card-used-sec");
    if (box && secEl) { box.innerHTML = renderUsed(d.used_in); secEl.classList.remove("hidden"); }
  }
  async function loadPrices(title, seq) {
    let d; try { d = await api("GET", "/card/prices?title=" + encodeURIComponent(title)); }
    catch (e) { if (seq === cardSeq && $("card-prices")) $("card-prices").textContent = "Prices unavailable. " + e.message; return; }
    if (seq !== cardSeq) return;
    const p = $("card-prices"); if (p) { p.innerHTML = renderPrices(d); p.classList.remove("muted"); }
    const f = d.facts;
    if (f) {
      const flags = [f.rare ? "Rare" : "", f.ex ? "Ex" : "", f.stackable === true ? "Stackable" : f.stackable === false ? "Not stackable" : "",
        f.ah === false ? "Not auctionable" : ""].filter(Boolean);
      if ($("card-flags")) $("card-flags").textContent = flags.length ? "Official data " + flags.join(" · ") : "";
      if (Number.isInteger(f.id) && $("card-icon")) { $("card-icon").src = "/icons/" + f.id + ".png"; $("card-icon").classList.remove("hidden"); }
    }
    const w = $("card-conflict");
    if (w) { w.replaceChildren(); for (const line of d.conflict || []) w.appendChild(el("div", "warn", line)); }
  }
  $("search-input").addEventListener("input", () => {
    clearTimeout(suggTimer);
    sugg = []; suggActive = -1; drawSugg();  // the old list never answers Enter for new text
    const q = $("search-input").value.trim();
    if (!q) { suggSeq++; closeSugg(); return; }
    suggTimer = setTimeout(() => fetchSugg(q), 120);
  });
  $("search-input").addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      if (!sugg.length) return;
      e.preventDefault();
      suggActive = (suggActive + (e.key === "ArrowDown" ? 1 : -1) + sugg.length) % sugg.length; drawSugg();
    } else if (e.key === "Enter") {
      e.preventDefault(); clearTimeout(suggTimer);
      const q = $("search-input").value.trim();
      if (suggActive >= 0 && sugg[suggActive]) openCard(sugg[suggActive].title, false);
      else if (q) openCard(q, true);  // free text: exact title, else the best fuzzy match
    } else if (e.key === "Escape") { closeSugg(); }
  });
  $("search-input").addEventListener("blur", () => setTimeout(closeSugg, 150));
  $("search-list").addEventListener("mousedown", (e) => {
    const li = e.target.closest && e.target.closest("li[data-i]"); if (!li) return;
    e.preventDefault(); const s = sugg[+li.dataset.i]; if (s) openCard(s.title, false);
  });
  async function askAbout(title) {
    const text = "Tell me about " + title;
    try { await api("POST", "/ask", { text, speak: true }); showTab("assistant"); }
    catch (e) { toast(e.message); }
  }
  function onCardClick(e) {
    const t = e.target.closest && e.target.closest("[data-card],[data-map],[data-ask],[data-goto],[data-guide]");
    if (!t) return;
    e.preventDefault();
    const inQuests = e.currentTarget === questCard;
    const card = inQuests ? currentQuest : currentCard;
    if (t.dataset.guide && inQuests) openQuest(t.dataset.guide);
    else if (t.dataset.card || t.dataset.guide) {
      if (inQuests) showTab("search");
      openCard(t.dataset.card || t.dataset.guide, false);
    }
    else if (t.dataset.map !== undefined) openDestination({ zone: t.dataset.map, cells: t.dataset.cells ? t.dataset.cells.split(",") : [] });
    else if (t.dataset.goto) showTab(t.dataset.goto);
    else if (t.dataset.ask && card) askAbout(card.title);
  }
  document.querySelector("#tab-search").addEventListener("click", onCardClick);
  questCard.addEventListener("click", onCardClick);
  renderRecent();

  // ---------- diagnostic
  async function runDiag(quick) {
    try { await api("POST", "/diag", { quick }); } catch (e) { $("diag-state").textContent = e.message; }
  }
  $("btn-diag-quick").addEventListener("click", () => runDiag(true));
  $("btn-diag-full").addEventListener("click", () => runDiag(false));
  $("btn-diag-copy").addEventListener("click", async () => {
    const text = $("diag-out").textContent;
    try { await navigator.clipboard.writeText(text); toast("Report copied"); }
    catch (e) {
      const r = document.createRange(); r.selectNodeContents($("diag-out"));
      const s = getSelection(); s.removeAllRanges(); s.addRange(r); document.execCommand("copy"); toast("Report copied");
    }
  });

  // ---------- help tab
  let helpData = null, helpLoading = false;
  function filterHelp() {
    if (!helpData) return;
    const words = fold($("help-search").value).split(/\s+/).filter(Boolean);
    let shown = 0;
    document.querySelectorAll("#help-body .help-sec").forEach((n) => {
      const sec = helpData.sections.find((x) => x.id === n.dataset.id);
      const ok = !!sec && words.every((w) => sec.text.includes(w));
      n.classList.toggle("hidden", !ok); if (ok) shown++;
    });
    document.querySelectorAll("#help-toc a").forEach((a) => {
      const sec = helpData.sections.find((x) => x.id === a.dataset.id);
      a.classList.toggle("hidden", !(sec && words.every((w) => sec.text.includes(w))));
    });
    $("help-count").textContent = words.length ? (shown ? shown + " section(s)" : "No results") : "";
  }
  function buildHelp(md) {
    helpData = renderHelp(md);
    const body = $("help-body"), toc = $("help-toc");
    body.innerHTML = '<div class="help-intro">' + helpData.intro + "</div>" +
      helpData.sections.map((s) => '<section class="help-sec" data-id="' + s.id + '">' + s.html + "</section>").join("");
    toc.innerHTML = "";
    for (const s of helpData.sections) {
      const a = document.createElement("a"); a.href = "#" + s.id; a.dataset.id = s.id; a.dataset.anchor = "1"; a.textContent = s.title; toc.appendChild(a);
    }
    filterHelp();
  }
  async function loadHelp() {
    if (helpData || helpLoading) return;
    helpLoading = true;
    try {
      const r = await fetch("/help");
      if (!r.ok) throw new Error("HTTP " + r.status);
      buildHelp(await r.text());
    } catch (e) { $("help-body").textContent = "Unable to load help. " + e.message; }
    finally { helpLoading = false; }
  }
  $("help-search").addEventListener("input", filterHelp);
  document.querySelector("#tab-help").addEventListener("click", (e) => {
    const a = e.target.closest && e.target.closest("a[data-anchor]");
    if (!a) return;
    e.preventDefault();
    const t = document.getElementById(a.getAttribute("href").slice(1));
    if (!t) return;
    const sec = t.closest(".help-sec"); if (sec) sec.classList.remove("hidden");
    t.scrollIntoView({ behavior: "smooth", block: "start" });
  });

  // App releases and wiki refreshes are independent. The server verifies all release metadata.
  let release = {}, deferred = "", updateTimer, updateBusy = false;
  function displayUpdate(info) {
    release = info;
    const state = info.state, version = "v" + info.version;
    const offered = state === "available" && info.installed;
    const downloading = state === "downloading", installing = state === "installing";
    const status = {
      idle: info.installed ? "Checks automatically at startup and every 12 hours." : "Development build. Install updates manually.",
      checking: "Checking GitHub…", current: "You’re up to date.",
      available: "Version " + info.latest + " is available." + (info.installed ? " The app will restart." : " Install manually."),
      downloading: "Downloading v" + info.latest + " · " + info.percent + "%",
      installing: "Starting the installer…", error: info.note, disabled: "Manual installation only."
    }[state];
    $("app-version").textContent = version;
    $("app-version").classList.remove("hidden");
    $("installed-version").textContent = version;
    $("update-status").textContent = status;
    $("update-action").disabled = updateBusy || ["disabled", "checking", "downloading", "installing"].includes(state);
    $("update-action").textContent = offered ? "Update now" : "Check for updates";
    $("update-action").classList.toggle("active", offered);
    $("update-progress").classList.toggle("hidden", !downloading);
    $("update-progress").value = info.percent || 0;
    $("release-notice").classList.toggle("hidden", !(offered && deferred !== info.latest || downloading || installing));
    $("release-summary").textContent = status;
    $("release-now").classList.toggle("hidden", !offered);
    $("release-now").disabled = updateBusy;
    $("release-later").classList.toggle("hidden", !offered);
  }
  async function pollUpdate() {
    clearTimeout(updateTimer);
    try {
      const info = await api("GET", "/app-update");
      if (info.version && (!updateBusy || info.state === "downloading")) displayUpdate(info);
    } catch (e) { /* the app may be restarting */ }
    updateTimer = setTimeout(pollUpdate, ["idle", "checking", "downloading"].includes(release.state)
      && release.installed ? 1000 : 60000);
  }
  async function updateAction() {
    if (updateBusy) return;
    const install = release.state === "available" && release.installed;
    updateBusy = true;
    displayUpdate({ ...release, state: install ? "downloading" : "checking", percent: 0 });
    clearTimeout(updateTimer);
    updateTimer = setTimeout(pollUpdate, 500);
    try {
      const url = install ? "/app-update/install?version=" + encodeURIComponent(release.latest) : "/app-update/check";
      const info = await api("POST", url);
      updateBusy = false;
      displayUpdate(info);
      if (install && info.state === "error") showError(info.note);
    } catch (e) {
      updateBusy = false;
      showError(e.message);
      await pollUpdate();
    }
  }
  $("release-later").onclick = () => { deferred = release.latest; displayUpdate(release); };
  $("release-now").onclick = $("update-action").onclick = updateAction;
  $("app-version").onclick = () => {
    showTab("settings");
    $("app-updates").scrollIntoView({ block: "center" });
    $("update-action").focus();
  };
  pollUpdate();

  // ---------- start
  const achievements = window.initAchievements({$, api, esc, toast, token: TOKEN,
    quiet: () => !settings._paused && !preview && (!$("voice-orb").dataset.state || $("voice-orb").dataset.state === "IDLE"),
    quest: title => { showTab("quests"); openQuest(title); }, map: openDestination});
  (async () => {
    try {
      const [st, ws] = await Promise.all([api("GET", "/status"), api("GET", "/wiki-status")]);
      setPaused(st.paused); wikiStatus(ws);
      const s = await api("GET", "/settings"); settings = Object.assign(settings, s.settings);
      caps = await api("GET", "/capabilities"); applyCaps();
    } catch (e) { /* the events stream will tell */ }
    connect();
    setInterval(() => {
      if (!document.hidden && $("conn").classList.contains("on") && $("tab-assistant").classList.contains("active")) refreshProfile();
    }, 45000);
    const h = location.hash.replace('#', '');
    if (h === 'settings' || h === 'diag' || h === 'help' || h === 'search' || h === 'achievements') showTab(h);
  })();
})();
