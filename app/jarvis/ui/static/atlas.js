"use strict";
// Leaflet renderer for the wiki's public map resources. No remote scripts run here.
(() => {
  const $ = id => document.getElementById(id);
  const el = (tag, text) => {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    return node;
  };
  const button = (text, fn) => {
    const b = el("button", text);
    b.type = "button";
    b.onclick = fn;
    return b;
  };
  let maps, map, loading, current, bounds, layers, selected, controller, grid, gridWanted = false;
  const stack = [], enabled = new Set(), urls = new Set();
  const search = $("at-query"), results = $("at-results"), options = $("at-options");
  const fold = s => s.toLowerCase().normalize("NFD").replace(/[\u0300-\u036f'’:-]/g, "").trim();
  const message = text => {
    $("at-message").textContent = text;
    $("at-message").classList.toggle("hidden", !text);
  };
  const fit = () => { if (bounds) map.fitBounds(bounds, {animate:false}); };
  const visible = () => $("tab-atlas").classList.contains("active") && !$("atlas-explorer").classList.contains("hidden");
  let answer = null, destination = null, highlights = null;
  const floor = $("at-floor");

  function drawDestination() {
    if (highlights) layers.removeLayer(highlights);
    highlights = null;
    if (destination?.id !== current) return;
    highlights = L.featureGroup().addTo(layers);
    const landmark = destination.landmark;
    for (const cell of landmark ? [] : destination.cells) {
      L.rectangle(cell.box, {interactive:false, color:"#fff4c4", weight:3, fillColor:"#ff6229", fillOpacity:0.48})
        .bindTooltip(el("strong", cell.ref), {permanent:true, direction:"center", className:"atlas-cell"})
        .addTo(highlights);
    }
    if (landmark) {
      L.circleMarker(landmark.position, {radius:12, weight:3, color:"#fff4c4", fillColor:"#ff6229",
        fillOpacity:0.45}).bindTooltip(el("strong", landmark.name), {permanent:true, direction:"top",
        offset:[0,-14], className:"atlas-cell"}).addTo(highlights);
    }
    for (const index of destination.points) {
      const [, , lat, lng] = maps[current].points[index];
      L.circleMarker([lat,lng], {radius:12, weight:3, color:"#ffec91", fillColor:"#ff521a",
        fillOpacity:0.55, interactive:false}).addTo(highlights);
      marker(maps[current], index).setZIndexOffset(1000).addTo(highlights);
    }
    const area = highlights.getBounds();
    if (area.isValid()) {
      map.fitBounds(area, {padding:[60,60], maxZoom:landmark ? 0.5 : 2, animate:false});
    } else fit();
  }

  function locate(chosen) {
    destination = atlasDestination(maps, answer, chosen);
    const {id, choices, cells = [], points = []} = destination;
    if (!choices.length) {
      $("at-clear").click();
      if (visible()) $("atlas-local").click();
      return;
    }
    $("at-answer").classList.remove("hidden");
    floor.classList.toggle("hidden", choices.length < 2);
    floor.replaceChildren();
    if (!id) floor.add(new Option("Choose a map…", ""));
    for (const k of choices) floor.add(new Option(maps[k].name, k));
    floor.value = id || "";
    $("at-return").disabled = !id;
    const labels = [answer.zone];
    if (destination.landmark) labels.push(destination.landmark.name);
    if (cells.length) labels.push(cells.map(c => c.ref).join(", "));
    if (points.length) labels.push([...new Set(points.map(i => maps[id].points[i][1]))].join(", "));
    if (!id) labels.push("Choose a floor");
    else if (!cells.length && !points.length && !destination.landmark) labels.push("Zone found, exact location unknown");
    $("at-answer-text").textContent = labels.join(" · ");
    map.invalidateSize();
    if (id) visit(id);
    else {
      if (highlights) layers.removeLayer(highlights);
      if (!current) visit("0");
      floor.focus();
    }
  }
  floor.onchange = () => { if (floor.value) locate(floor.value); };
  $("at-return").onclick = () => {
    if (destination?.id === current) drawDestination();
    else if (destination?.id) visit(destination.id);
  };
  $("at-clear").onclick = () => {
    if (highlights) layers.removeLayer(highlights);
    highlights = destination = answer = null;
    $("at-answer").classList.add("hidden");
    map?.invalidateSize();
  };

  async function image(path, signal, pending, valid = () => true) {
    while (!signal.aborted && valid()) {
      if (!visible()) { await new Promise(resolve => setTimeout(resolve, 900)); continue; }
      const r = await fetch("/atlas/image/" + path, {signal});
      if (r.status === 429) {
        const delay = Number(r.headers.get("Retry-After")) || 1;
        if (pending) pending(delay);
        await new Promise(resolve => setTimeout(resolve, delay * 1000));
        continue;
      }
      if (!r.ok) throw Error("Image unavailable");
      const data = await r.blob();
      if (signal.aborted || !valid()) break;
      const url = URL.createObjectURL(data);
      urls.add(url);
      return url;
    }
    throw new DOMException("Cancelled", "AbortError");
  }

  // Keep the overview visible while more detailed world tiles arrive.
  function worldTiles(signal) {
    const Tiles = L.GridLayer.extend({
      createTile(coords, done) {
        const tile = el("img");
        tile.alt = "";
        tile.onload = () => done(null, tile);
        tile.onerror = () => done(Error("Tile unavailable"), tile);
        image("tiles/" + coords.z + "/" + coords.x + "/" + coords.y + ".jpeg", signal,
          () => message("Loading map details. The wiki allows one image every 10 seconds. Loaded images are cached."),
          () => !tile.retired).then(url => { tile.src = url; message(""); })
          .catch(e => { if (!tile.retired) done(e, tile); });
        return tile;
      }
    });
    const tiles = new Tiles({bounds, noWrap:true, minZoom:0, minNativeZoom:1, maxZoom:6,
      zIndex:2, keepBuffer:0, updateWhenIdle:true});
    tiles.on("tileunload", ({tile}) => {
      tile.retired = true;
      if (urls.delete(tile.src)) URL.revokeObjectURL(tile.src);
    });
    tiles.addTo(layers);
  }

  function showGrid(on) {
    gridWanted = on;
    if (!on) { if (grid) layers.removeLayer(grid); return; }
    if (grid) { layers.addLayer(grid); return; }
    const signal = controller.signal;
    image("zones/grid_overlay.png", signal, null, () => gridWanted).then(url => {
      grid = L.imageOverlay(url, bounds, {opacity:0.9, zIndex:3}).addTo(layers);
    }).catch(e => { if (!signal.aborted && gridWanted) message("Grid unavailable"); });
  }

  function exits(page) {
    const group = L.layerGroup().addTo(layers);
    for (const [id, link] of Object.entries(page.connections)) {
      const ids = (id === "multiple" ? link.links || [] : [id]).map(String).filter(k => maps[k]);
      if (!ids.length || !link.hover.length) continue;
      const highlights = L.layerGroup();
      for (const point of link.pulse || []) {
        L.marker(point, {interactive:false, icon:L.divIcon({className:"exit-pulse", iconSize:[20,20]})}).addTo(highlights);
      }
      const target = L.polygon(link.hover, {color:"#ffe69d", weight:1, opacity:0, fillOpacity:0}).addTo(group);
      target.bindTooltip(el("span", ids.map(k => maps[k].name).join(" / ")));
      target.on("mouseover", () => { target.setStyle({fillOpacity:0.18}); group.addLayer(highlights); });
      target.on("mouseout", () => { target.setStyle({fillOpacity:0}); group.removeLayer(highlights); });
      if (ids.length === 1) target.on("click", () => visit(ids[0]));
      else {
        const links = el("div");
        ids.forEach(k => links.append(button(maps[k].name, () => visit(k))));
        target.bindPopup(links);
      }
    }
    return group;
  }

  function option(label, checked, change) {
    const row = el("label"), box = el("input");
    box.type = "checkbox"; box.checked = checked;
    box.onchange = () => change(box.checked);
    row.append(box, el("span", label));
    options.append(row);
    return box;
  }
  function marker(page, index) {
    const [types, name, y, x, low, high] = page.points[index];
    const title = name + (low == null ? "" : " · niv. " + low + (high != null && high !== low ? "–" + high : ""));
    const icon = L.divIcon({className:"atlas-dot " + (types.includes("Enemies") ? "enemy" :
      types.some(t => /Point|HELM/.test(t)) ? "resource" : "npc"), iconSize:[15,15]});
    const pin = L.marker([y,x], {icon, title, alt:title, riseOnHover:true});
    const tip = el("div");
    tip.className = "atlas-tip";
    tip.append(el("strong", title), el("span", types.join(" · ")), el("span", "(" + y + ", " + x + ")"));
    pin.bindTooltip(tip, {direction:"top", offset:[0,-8]});
    const signal = controller.signal, id = current;
    let timer, shown = false;
    pin.on("tooltipopen", () => {
      if (shown) return;
      timer = setTimeout(async () => {
        for (const ext of ["jpg","png"]) {
          try {
            const url = await image("photo/" + id + "/" + index + "." + ext, signal, null, () => pin.isTooltipOpen());
            const img = el("img");
            img.onload = () => pin.getTooltip()?.update();
            img.alt = ""; img.src = url; tip.prepend(img); shown = true;
            return;
          } catch { if (!pin.isTooltipOpen() || signal.aborted) return; }
        }
      }, 450);
    });
    pin.on("tooltipclose", () => clearTimeout(timer));
    let tapped = 0;
    pin.on("click", e => {
      if (e.originalEvent?.pointerType === "touch" && Date.now() - tapped > 4000) {
        tapped = Date.now(); pin.openTooltip(); return;
      }
      window.open("https://horizonffxi.wiki/" + encodeURIComponent(name.replaceAll(" ", "_")), "_blank", "noopener,noreferrer");
    });
    return pin;
  }
  function controls(page, focus) {
    options.replaceChildren();
    $("at-layers").open = false;
    $("at-layers").classList.toggle("hidden", current === "0");
    if (current === "0") return;
    option("Grid", gridWanted, showGrid);
    if (Object.keys(page.connections).length) {
      const connections = exits(page);
      option("Exits", true, on => on ? layers.addLayer(connections) : layers.removeLayer(connections));
    }
    const counts = new Map(), pins = new Map(), boxes = [];
    page.points.forEach(([types]) => types.forEach(t => counts.set(t, (counts.get(t) || 0) + 1)));
    if (!counts.size) { options.append(el("small", "No markers available.")); return; }
    if (focus != null) {
      selected = page.points[focus][1];
      enabled.add(page.points[focus][0][0]);
    }
    const filter = el("input");
    filter.type = "search"; filter.placeholder = "Filter markers"; filter.value = selected || "";
    filter.setAttribute("aria-label", filter.placeholder);
    const refresh = () => {
      const q = fold(filter.value);
      page.points.forEach(([types, name], i) => {
        if (types.some(t => enabled.has(t)) && fold(name).includes(q)) {
          if (!pins.has(i)) pins.set(i, marker(page, i));
          layers.addLayer(pins.get(i));
        } else if (pins.has(i)) layers.removeLayer(pins.get(i));
      });
    };
    filter.oninput = () => { selected = filter.value; refresh(); };
    options.append(filter);
    const toggle = on => {
      for (const [type, box] of boxes) { box.checked = on; on ? enabled.add(type) : enabled.delete(type); }
      refresh();
    };
    options.append(button("All", () => toggle(true)), button("None", () => toggle(false)));
    for (const type of [...counts.keys()].sort()) {
      boxes.push([type, option(type + " (" + counts.get(type) + ")", enabled.has(type), on => {
        on ? enabled.add(type) : enabled.delete(type);
        refresh();
      })]);
    }
    refresh();
    if (focus != null) {
      const pin = pins.get(focus);
      map.setView(pin.getLatLng(), Math.max(map.getZoom(), 2), {animate:false});
      pin.openTooltip();
    }
  }

  async function visit(id, focus, remember = true) {
    id = String(id);
    const page = maps?.[id];
    if (!page) return;
    if (remember && current != null && id !== current) stack.push(current);
    current = id; selected = "";
    controller?.abort();
    controller = new AbortController();
    const signal = controller.signal;
    layers.clearLayers();
    urls.forEach(url => URL.revokeObjectURL(url)); urls.clear();
    grid = null;
    results.classList.add("hidden"); search.value = "";
    $("at-caption").textContent = page.name + " · № " + id;
    $("at-back").disabled = !stack.length;
    $("at-coords").textContent = "";
    $("at-status").textContent = page.points.length + " markers · " + Object.keys(page.connections).length + " passages";
    bounds = L.latLngBounds(id === "0" ? [[-256,0],[0,256]] : page.bounds);
    map.setMaxBounds(null); fit(); map.setMaxBounds(bounds);
    message("Loading map…");
    const path = id === "0" ? "tiles/0/0/0.jpeg" : "zones/" + page.filename;
    const base = image(path, signal, delay => message("Loading in " + delay + " s · wiki rate limit"));
    controls(page, focus);
    if (destination?.id === id && focus == null) drawDestination();
    try {
      const url = await base;
      if (signal.aborted) return;
      L.imageOverlay(url, bounds, id === "0" ? {pane:"tilePane", zIndex:1} : {}).addTo(layers);
      message("");
      if (id === "0") worldTiles(signal);
      else if (gridWanted) showGrid(true);
    } catch {
      if (signal.aborted) return;
      message("Map image unavailable. ");
      $("at-message").append(button("Retry", () => visit(id, focus, false)));
    }
  }

  let entries = [];
  function suggestions() {
    const q = fold(search.value).replace(/^#/, "");
    const numeric = /^\d+$/.test(q);
    const found = entries.filter(e => !q ? !e.point : numeric ? !e.point && e.id.startsWith(q) : e.key.includes(q));
    const score = e => (numeric ? e.id === q : e.key === q) ? 0 : e.key.startsWith(q) ? 1 : 2;
    if (q) found.sort((a,b) => score(a) - score(b) || Number(a.point) - Number(b.point));
    results.replaceChildren();
    for (const e of found.slice(0, q ? 100 : entries.length)) {
      const b = button(e.name, () => { visit(e.id, e.index); search.blur(); });
      b.append(el("small", (e.point ? maps[e.id].name + " · " : "") + "№ " + e.id));
      results.append(b);
    }
    if (!found.length) results.append(el("span", maps ? "No results" : "Loading…"));
    results.scrollTop = 0;
    results.classList.remove("hidden");
  }
  search.oninput = search.onfocus = suggestions;
  search.onclick = () => { if (results.classList.contains("hidden")) suggestions(); };
  document.addEventListener("pointerdown", e => {
    if (!e.target.closest(".atlas-search")) results.classList.add("hidden");
  });
  search.parentElement.onkeydown = e => {
    const first = results.querySelector("button");
    if (e.key === "Escape") { search.focus(); results.classList.add("hidden"); }
    if (e.key === "Enter" && e.target === search) { e.preventDefault(); first?.click(); }
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      (e.target === search ? first : e.key === "ArrowDown" ? e.target.nextElementSibling : e.target.previousElementSibling || search)?.focus();
    }
  };

  async function start() {
    if (loading) return;
    if (maps) {
      map.invalidateSize();
      if (answer && !destination) locate();
      else if (!current) visit("0");
      return;
    }
    loading = true;
    message("Loading HorizonXI maps…");
    try {
      const r = await fetch("/atlas/maps");
      if (!r.ok) throw Error("Map catalog unavailable");
      const data = await r.json();
      map = L.map("at-map", {crs:L.CRS.Simple, minZoom:-2.75, maxZoom:6, zoomSnap:0.25, attributionControl:false});
      layers = L.layerGroup().addTo(map);
      L.control.attribution({prefix:false}).addAttribution("HorizonXI Wiki · Remapster · Square Enix · FFXI-Atlas").addTo(map);
      map.on("mousemove", e => {
        $("at-coords").textContent = e.latlng.lat.toFixed(2) + ", " + e.latlng.lng.toFixed(2) + " · Zoom " + map.getZoom();
      });
      map.on("click", () => { $("at-layers").open = false; });
      maps = data;
      for (const [id, page] of Object.entries(maps)) {
        entries.push({name:page.name, key:fold(page.name), point:false, id});
        const names = new Set();
        page.points.forEach(([,name], index) => {
          if (names.has(name)) return;
          names.add(name);
          entries.push({name, key:fold(name), point:true, index, id});
        });
      }
      if (answer && visible()) locate();
      else visit("0");
      if (document.activeElement === search) suggestions();
    } catch {
      message("Map catalog unavailable. Use local maps or ");
      $("at-message").append(button("try again", start));
      if (answer && visible()) $("atlas-local").click();
    } finally { loading = false; }
  }

  function open(local = false, target) {
    if (target) {
      answer = target;
      destination = null;
    }
    $("atlas-explorer").classList.toggle("hidden", local);
    $("atlas-pins").classList.toggle("hidden", !local);
    for (const b of [$("atlas-local"), $("atlas-online")]) {
      const active = (b.id === "atlas-local") === local;
      b.classList.toggle("active", active);
      b.setAttribute("aria-pressed", String(active));
    }
    if (!local) start();
  }
  function expand(on) {
    $("atlas-explorer").classList.toggle("expanded", on);
    $("at-expand").textContent = on ? "Collapse" : "Expand";
    $("at-expand").setAttribute("aria-pressed", String(on));
    map?.invalidateSize();
  }
  document.addEventListener("keydown", e => { if (e.key === "Escape" && visible()) expand(false); });
  $("at-expand").onclick = () => expand(!$("atlas-explorer").classList.contains("expanded"));
  $("at-back").onclick = () => { if (stack.length) visit(stack.pop(), null, false); };
  $("at-world").onclick = () => visit("0");
  $("at-fit").onclick = fit;
  $("atlas-online").onclick = () => open();
  $("atlas-local").onclick = () => open(true);
  function prepare(target) {
    // Keep the latest answer without switching tabs or focusing a hidden map.
    answer = target;
    destination = null;
    if (visible()) start();
  }
  window.jarvisAtlas = {open, prepare};
})();
