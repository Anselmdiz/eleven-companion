"use strict";

// Keep wiki grid references separate from the local pin map's pixel calibration.
function atlasDestination(maps, event, chosen) {
  const key = text => String(text).replace(/[_\s]+/g, " ").replace(/['’]/g, "").trim().toLowerCase();
  const aliases = new Map([["the sanctuary of zitah", "the santuary of zitah"],
    ["outer horutoto ruins", "outter horutoto"]]);
  const zone = key(event.zone);
  const all = Object.keys(maps).filter(id => id !== "0");
  let choices = all.filter(id => key(maps[id].name) === zone);
  if (!choices.length) choices = all.filter(id => {
    const base = key(maps[id].name.split(":")[0]);
    return base === zone || base === aliases.get(zone);
  });
  const names = new Set((event.targets || []).map(key).filter(Boolean));
  const matches = point => names.has(key(point[1]));
  const named = choices.filter(id => maps[id].points.some(matches));
  const candidates = named.length ? named : choices;
  const id = choices.includes(chosen) ? chosen : candidates.length === 1 ? candidates[0] : null;
  if (!id) return {choices:candidates};
  const page = maps[id];
  const points = [];
  page.points.forEach((point, i) => { if (matches(point)) points.push(i); });

  // FFXIMap's 1024px grid has a half-cell margin and 15 cells of 64px per axis.
  const [[south, west], [north, east]] = page.bounds;
  const dx = (east - west) / 16, dy = (north - south) / 16;
  const cells = [];
  for (const raw of event.cells || []) {
    const m = /^([A-O])\s*-?\s*(1[0-5]|[1-9])$/i.exec(String(raw).trim());
    if (!m) continue;
    const letter = m[1].toUpperCase(), ref = letter + "-" + m[2];
    if (cells.some(c => c.ref === ref)) continue;
    const x = west + (letter.charCodeAt(0) - 64) * dx;
    const y = north - Number(m[2]) * dy;
    cells.push({ref, box:[[y - dy/2, x - dx/2], [y + dy/2, x + dx/2]]});
  }
  // The lake is labelled on Remapster's West Ronfaure image, not in the NPC data.
  // Its printed leader line meets the lake at (475,673) on the 1024px map.
  const lake = page.filename === "west_ronfaure.png" && zone === "west ronfaure" && names.has("knightwell");
  const landmark = lake ? {name:"Knightwell", position:[
    north - (north-south)*673/1024, west + (east-west)*475/1024
  ]} : null;
  const inCell = i => {
    const [, , y, x] = page.points[i];
    return cells.some(({box:[[s,w],[n,e]]}) => y >= s && y <= n && x >= w && x <= e);
  };
  return {id, choices, points:cells.length ? points.filter(inCell) : points, cells, landmark};
}
