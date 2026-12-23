"use strict";
window.initAchievements = function ({$, api, esc, toast, token, quiet, quest, map}) {
  const alert = $("ra-alert"), account = $("ra-account");
  const sound = $("ra-sound"), pop = $("ra-pop"), status = $("ra-status");
  const overlay = $("ra-overlay"), chime = $("ra-chime"), corner = $("ra-corner");
  let data, selected = 0, busy = false, timer, audio, generation = 0, queue = [];
  const medal = '<svg class="ra-medal" viewBox="0 0 64 64" aria-hidden="true">' +
    '<path d="M17 7h30v13c0 12-6 19-15 19S17 32 17 20ZM16 12H6c0 13 4 18 15 18m26-18h11c0 13-4 18-15 18M32 40v10m-11 5h22M25 51h14"/>' +
    '<path fill="currentColor" stroke="none" d="m32 12 3 6 7 1-5 5 1 7-6-4-6 4 1-7-5-5 7-1z"/></svg>';
  for (const [box, key] of [[sound,"achievement_voice"], [pop,"achievement_banner"],
    [overlay,"achievement_overlay"], [chime,"achievement_chime"], [corner,"achievement_corner"]]) {
    box.onchange = async () => {
      if (!box.checked && box === sound) stop();
      box.disabled = true;
      try {
        const value = box === corner ? box.value : box.checked;
        await api("POST", "/settings", {[key]:value});
        if (box === corner) box.defaultValue = value;
      } catch (e) {
        if (box === corner) box.value = box.defaultValue;
        else box.checked = !box.checked;
        toast("Could not save notification preferences.");
      }
      finally { box.disabled = false; }
    };
  }
  function stop() {
    generation++;
    if (audio) { audio.pause(); URL.revokeObjectURL(audio.src); audio = null; }
  }
  async function speak(item) {
    const ticket = generation;
    try {
      const r = await fetch("/achievements/voice", {method:"POST",
        headers:{"X-Jarvis-Token":token, "Content-Type":"application/json"}, body:JSON.stringify({id:item.id})});
      if (!r.ok) throw new Error();
      const blob = await r.blob();
      if (ticket !== generation || !quiet()) return;
      audio = new Audio(URL.createObjectURL(blob));
      audio.onended = stop;
      await audio.play();
    } catch (e) {
      if (ticket === generation) { stop(); toast("Voice unavailable. Check your voice settings."); }
    }
  }
  function notify(item, example = false, desktop = false) {
    clearTimeout(timer);
    stop();
    alert.className = "hidden";
    if (example || pop.checked) {
      alert.innerHTML = '<div class="ra-emblem">' + medal + '</div><div><small>' +
        (example ? 'Preview · ' : '') + 'Achievement unlocked</small><strong>' +
        esc(item.title) + '</strong></div><b>+' + esc(item.points) + ' pts</b>';
      void alert.offsetWidth;
      alert.dataset.corner = corner.value;
      alert.className = item.tier === "legendary" ? "ra-gold" : item.tier === "rare" ? "ra-rare" : "ra-blue";
    }
    if (!desktop && sound.checked && quiet()) speak(item);
    timer = setTimeout(() => {
      alert.className = "hidden";
      if (queue.length) notify(queue.shift());
    }, 5600);
  }
  [1,2,3].forEach(n => {
    $("ra-example-" + n).onclick = async () => {
      if (!data) return;
      const item = data.previews[n - 1];
      try {
        const result = await api("POST", "/achievements/preview", {id:item.id});
        if (!result.desktop) notify(item, true);
      } catch (e) { toast("Preview unavailable."); }
    };
  });
  const sum = (sets, fn) => sets.reduce((n, s) => n + fn(s), 0);
  function paint() {
    const sets = data.sets, total = sum(sets, s => s.items.length), earned = sum(sets, s => s.earned);
    const points = sum(sets, s => s.points);
    if (!sets.some(s => s.id === selected)) selected = 0;
    $("ra-library").classList.toggle("hidden", !total);
    $("ra-sync").classList.toggle("hidden", !data.user);
    $("ra-disconnect").classList.toggle("hidden", !data.user);
    account.querySelector("summary").textContent = data.user ? "Account · " + data.user : "Connect RetroAchievements";
    const hero = $("ra-overview");
    const pending = $("ra-pending");
    const missed = data.pending || [];
    pending.classList.toggle("hidden", !missed.length);
    pending.replaceChildren();
    if (missed.length) {
      pending.innerHTML = '<strong>Possibly missing · ' + missed.length + '</strong>' +
        '<p>' + esc(data.character) + ' appears to meet these milestones, but they are locked on ' +
        esc(data.user) + '. Check the account link, then talk to Lorekeeper Isa in Lower Jeuno and sync again.</p>' +
        missed.map(a => '<div>' + esc(a.title) + ' · ' + esc(a.kind) + ' ' + a.current +
          ' / ' + a.target + '</div>').join("") +
        '<div class="ra-line"><button class="btn">Open Lower Jeuno in Atlas</button>' +
        '<a href="https://retroachievements.org/forums/topic/25139?comment=340299" target="_blank" rel="noopener">Sync advice ↗</a></div>';
      pending.querySelector("button").onclick = () => map({zone:"Lower Jeuno",cells:[]});
    }
    if (!total) {
      $("ra-list").replaceChildren();
      $("ra-goal").replaceChildren();
      hero.innerHTML = '<div class="ra-line ra-intro">' + medal +
        '<div><strong>Final Fantasy XI</strong><div>Track the base game and three expansions. Preview alerts below without an account.</div></div></div>';
      return;
    }
    const percent = Math.floor(100 * earned / total);
    hero.innerHTML = '<div class="ra-line ra-head"><div class="ra-ring" style="--pct:' + percent + '%"><b>' + percent +
      '%</b></div><div><small>RetroAchievements · ' + esc(data.user) + '</small><strong>' + earned + ' / ' + total +
      ' unlocked</strong></div><div class="ra-points">' + medal + points.toLocaleString("en-US") + ' pts</div></div>' +
      '<div class="ra-sets">' + sets.map(s => '<button data-set="' + s.id + '" aria-pressed="' + (s.id === selected) +
        '" title="Last sync · ' + esc(new Date(s.updated * 1000).toLocaleString("en-US")) + '">' +
        esc(s.name) + '<progress max="' + s.items.length + '" value="' + s.earned + '"></progress><span>' +
        s.earned + ' / ' + s.items.length + ' · ' + s.points + ' pts</span></button>').join("") + '</div>';
    hero.querySelectorAll("button").forEach(b => b.onclick = () => {
      selected = selected === +b.dataset.set ? 0 : +b.dataset.set;
      paint();
    });
    const target = data.suggestions.find(a => !selected || sets.find(s => s.id === selected).items.some(i => i.id === a.id));
    const goal = $("ra-goal");
    goal.textContent = "";
    if (target) {
      goal.innerHTML = '<button><span>Suggested for ' + esc(data.character) + ' · ' + esc(target.kind) +
        ' ' + target.current + ' → ' + target.target + '</span> ' + esc(target.title) + ' ›</button>';
      goal.firstChild.onclick = () => {
        $("ra-search").value = target.title;
        $("ra-filter").value = "locked";
        list();
        const row = $("ra-list").querySelector("details");
        if (row) { row.open = true; row.scrollIntoView({block:"nearest"}); }
      };
    } else {
      goal.textContent = data.character ? "No verified level or rank target in this selection." :
        "Set a character in Settings and refresh Character for level and rank suggestions.";
    }
    list();
  }
  async function guide(item, row) {
    const links = row.querySelector(".ra-links");
    if (links.childElementCount) return;
    links.textContent = "Checking the local wiki…";
    try {
      const g = await api("POST", "/achievements/guide", {id:item.id});
      links.textContent = "";
      function add(label, action) {
        const b = document.createElement("button");
        b.className = "btn"; b.textContent = label; b.onclick = action; links.append(b);
      }
      for (const title of g.quests) add("Guide · " + title, () => quest(title));
      for (const zone of g.zones) add("Atlas · " + zone, () => map({zone, cells:[]}));
      if (!links.childElementCount) links.textContent = "No matching local walkthrough or map found.";
    } catch (e) { links.textContent = "Local guide unavailable."; }
  }
  function list() {
    const text = $("ra-search").value.trim().toLowerCase(), filter = $("ra-filter").value;
    const items = data.sets.filter(s => !selected || selected === s.id)
      .flatMap(s => s.items.map(a => ({...a, set:s.name})))
      .filter(a => (filter === "all" || (filter === "earned") === !!a.date) &&
        (a.title + " " + a.description).toLowerCase().includes(text));
    if (filter === "earned") items.sort((a,b) => b.date.localeCompare(a.date));
    $("ra-count").textContent = items.length + " shown";
    $("ra-list").innerHTML = items.map(a => '<details class="ra-entry' + (a.date ? ' earned' : '') +
      '"><summary><span class="ra-icon">' + (a.date ? medal : '◇') + '</span><span><strong>' + esc(a.title) +
      '</strong><small>' + esc(a.set) + ' · ' + (a.date ? 'Unlocked ' + esc(a.date.slice(0,10)) : 'Locked') +
      (a.percent == null ? "" : " · " + esc(a.tier) + " · " + esc(a.percent) + "%") +
      '</small></span><b>' + a.points + ' pts</b></summary><div class="ra-body">' + esc(a.description) +
      '<div class="ra-links"></div><a target="_blank" rel="noopener" href="https://retroachievements.org/achievement/' +
      a.id + '">RetroAchievements ↗</a></div></details>').join("") || "No achievements match your filters.";
    $("ra-list").querySelectorAll("details").forEach((row,i) => {
      row.ontoggle = () => { if (row.open) guide(items[i], row); };
    });
  }
  $("ra-filter").onchange = $("ra-search").oninput = list;
  async function load(action = "", body) {
    if (busy) return;
    busy = true;
    const post = !!action;
    const buttons = [$("ra-connect"), $("ra-disconnect"), $("ra-sync")];
    buttons.forEach(b => b.disabled = true);
    if (post) status.textContent = action === "/disconnect" ? "Disconnecting…" : "Syncing RetroAchievements…";
    try {
      const result = await api(post ? "POST" : "GET", "/achievements" + action, body);
      if (!result?.sets) return;
      if (!data) {
        sound.checked = result.voice;
        pop.checked = result.banner;
        overlay.checked = result.overlay;
        chime.checked = result.chime;
        corner.defaultValue = corner.value = result.corner;
      }
      const changed = !data || data.user !== result.user;
      if (changed || action === "/connect") {
        selected = 0; account.open = !result.user;
        $("ra-user").value = result.user;
        $("ra-search").value = ""; $("ra-filter").value = "all";
        queue = []; clearTimeout(timer); stop(); alert.className = "hidden";
      }
      const redraw = changed || JSON.stringify(data.sets.map(s => s.items)) !==
        JSON.stringify(result.sets.map(s => s.items)) || data.character !== result.character ||
        JSON.stringify(data.pending) !== JSON.stringify(result.pending) ||
        JSON.stringify(data.suggestions) !== JSON.stringify(result.suggestions) ||
        action === "/connect" || result.new.length;
      data = result;
      status.classList.toggle("ra-error", !!data.error);
      status.textContent = data.error || (data.sets.length ?
        "Full sync " + new Date(Math.max(...data.sets.map(s => s.updated))*1000).toLocaleString("en-US") +
        (data.desktop ? " · Recent unlocks every 30 s" : " · Checks every 5 min") + " · Select an expansion to filter" : "");
      if (redraw) paint();
      if (!data.desktop && data.new.length) {
        queue = data.new.slice(1, 4);
        notify(data.new[0]);
        if (data.new.length > 4) toast(data.new.length + " new achievements. See Unlocked for all.");
      }
    } catch (e) { status.classList.add("ra-error"); status.textContent = e.message; }
    finally { busy = false; buttons.forEach(b => b.disabled = false); }
  }
  $("ra-form").onsubmit = e => {
    e.preventDefault();
    const key = $("ra-key").value.trim();
    $("ra-key").value = "";
    load("/connect", {user:$("ra-user").value.trim(), key});
  };
  $("ra-disconnect").onclick = () => load("/disconnect");
  $("ra-sync").onclick = () => load("/sync");
  load().then(() => { if (data?.user && !data.desktop) load("/sync"); });
  setInterval(() => { if (data?.user && !data.desktop) load("/sync"); }, 300000);
  return {open: () => load(), stop, banner: (item, preview) => notify(item, preview, true)};
};
