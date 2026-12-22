// Safranbolu land value DSS — map page
const $ = (id) => document.getElementById(id);
const fmt = (v, d = 0) => (v === null || v === undefined || isNaN(v)) ? "–" : Number(v).toLocaleString("tr-TR", { maximumFractionDigits: d });
const CLASS_COL = { underpriced: "#1a9850", fair: "#4575b4", overpriced: "#d73027", unknown: "#999" };
let INIT, LISTINGS = [], activeTab = "explore", markersLayer, highlightLayer, pickMarker, scenarioLayer;

async function api(url, body) {
  const r = await fetch(url, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  const j = await r.json();
  if (!r.ok || j.ok === false) throw new Error(j.error || (j.errors || []).join("; ") || "Request failed");
  return j;
}

// ------------------------------------------------------------------ map
const map = L.map("map", { preferCanvas: true }).setView([41.30, 32.78], 10);
const osm = L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", { maxZoom: 19, attribution: "© OpenStreetMap (optional online basemap)" });
const layers = {};

function colorRamp(v, lo, hi) {           // magma-like ramp on log scale
  const stops = ["#fcfdbf", "#fc8961", "#b73779", "#51127c", "#000004"];
  let t = (Math.log10(v) - Math.log10(lo)) / (Math.log10(hi) - Math.log10(lo));
  t = Math.max(0, Math.min(0.999, t));
  return stops[Math.floor(t * (stops.length))] || stops[stops.length - 1];
}

function pointColor(l) {
  const mode = $("f-color").value;
  if (mode === "unit") return colorRamp(l.unit_tl_m2, 100, 15000);
  if (mode === "pred") return colorRamp(l.pred_tl_m2, 100, 15000);
  return CLASS_COL[l.value_class] || "#999";
}

function listingPopup(l) {
  return `<b>Listing ${l.ilan_no}</b> · ${l.mahalle_koy || ""}<br>
  İmar: <b>${l.imar}</b> · ${fmt(l.area_m2)} m²<br>
  Asking: <b>${fmt(l.fiyat_tl)} TL</b> (${fmt(l.unit_tl_m2)} TL/m²)<br>
  Predicted (spatial CV): <b>${fmt(l.pred_cv_tl_m2)} TL/m²</b><br>
  Predicted (final model): ${fmt(l.pred_tl_m2)} TL/m² · index ${fmt(l.price_index, 1)}<br>
  Asking ÷ predicted: ${fmt(l.ratio, 2)} <span class="badge ${l.value_class}">${l.value_class}</span><br>
  Date: ${l.ilan_tarihi || "–"}<br>
  <button class="btn" style="padding:3px 8px;margin-top:5px" onclick='useListing(${JSON.stringify(l.ilan_no)})'>Check this listing</button>`;
}

function drawListings() {
  const imars = [...document.querySelectorAll("#f-imar input:checked")].map(i => i.value);
  const classes = [...document.querySelectorAll("#f-class input:checked")].map(i => i.value);
  markersLayer.clearLayers();
  const shown = LISTINGS.filter(l => imars.includes(l.imar) && classes.includes(l.value_class));
  shown.forEach(l => {
    L.circleMarker([l.latitude, l.longitude], { radius: 5.5, weight: 1, color: "#222", fillColor: pointColor(l), fillOpacity: .9 })
      .bindPopup(listingPopup(l)).addTo(markersLayer);
  });
  const cnt = (c) => shown.filter(l => l.value_class === c).length;
  const med = (a) => { a = a.slice().sort((x, y) => x - y); return a.length ? a[Math.floor(a.length / 2)] : NaN; };
  $("f-summary").innerHTML = `<b>${shown.length}</b> of ${LISTINGS.length} listings shown<br>
    <span class="badge underpriced">${cnt("underpriced")}</span> underpriced ·
    <span class="badge fair">${cnt("fair")}</span> fair ·
    <span class="badge overpriced">${cnt("overpriced")}</span> overpriced<br>
    Median asking: ${fmt(med(shown.map(l => l.unit_tl_m2)))} TL/m² · median predicted: ${fmt(med(shown.map(l => l.pred_tl_m2)))} TL/m²`;
}

window.useListing = (id) => {
  const l = LISTINGS.find(x => String(x.ilan_no) === String(id));
  if (!l) return;
  switchTab("fair");
  $("fp-lat").value = l.latitude.toFixed(6); $("fp-lon").value = l.longitude.toFixed(6);
  $("fp-imar").value = l.imar; $("fp-area").value = l.area_m2; $("fp-price").value = l.fiyat_tl;
  setPick(l.latitude, l.longitude);
  $("fp-go").click();
};

function setPick(lat, lon) {
  if (pickMarker) pickMarker.setLatLng([lat, lon]); else pickMarker = L.marker([lat, lon]).addTo(map);
}

function legendControl() {
  const c = L.control({ position: "bottomright" });
  c.onAdd = () => {
    const d = L.DomUtil.create("div", "legend");
    const ix = INIT.overlays.index, v = INIT.overlays.value;
    d.innerHTML = `<b>Price index</b> (study-area median = 100 = ${fmt(INIT.overlays.median_tl_m2)} TL/m²)<br>` +
      ix.labels.map((lab, i) => `<i style="background:${ix.colors[i]}"></i>${lab}`).join("<br>") +
      `<hr style="margin:4px 0"><b>Predicted value</b> (TL/m², reference 1000 m² arsa)<div class="bar"></div>
       <span>${fmt(v.vmin)}</span><span style="float:right">${fmt(v.vmax)}</span>
       <hr style="margin:4px 0"><b>Listings</b><br>` +
      Object.entries(CLASS_COL).slice(0, 3).map(([k, c]) => `<i style="background:${c};border-radius:50%"></i>${k}`).join("<br>");
    return d;
  };
  return c;
}

async function init() {
  INIT = await api("/api/init");
  const o = INIT.overlays;
  layers["Sentinel-2 RGB 2026-10-22 (offline basemap)"] = L.imageOverlay(o.s2.url.replace(/^/, "/static/"), o.s2.bounds, { opacity: 1, zIndex: 1 });
  layers["Predicted land value (TL/m²)"] = L.imageOverlay("/static/" + o.value.url, o.value.bounds, { opacity: .75, zIndex: 2 });
  layers["Land price index (median = 100)"] = L.imageOverlay("/static/" + o.index.url, o.index.bounds, { opacity: .75, zIndex: 3 });
  const bnd = L.geoJSON(INIT.boundary, { style: { color: "#111", weight: 2, fill: false } });
  markersLayer = L.layerGroup(); highlightLayer = L.layerGroup(); scenarioLayer = L.layerGroup();
  layers["Sentinel-2 RGB 2026-10-22 (offline basemap)"].addTo(map);
  layers["Land price index (median = 100)"].addTo(map);
  bnd.addTo(map); markersLayer.addTo(map); highlightLayer.addTo(map); scenarioLayer.addTo(map);
  L.control.layers({ "No online basemap": L.layerGroup(), "OpenStreetMap (online, optional)": osm },
    { ...layers, "District boundary": bnd, "Listings": markersLayer, "Search results": highlightLayer, "Scenario change": scenarioLayer },
    { collapsed: true }).addTo(map);
  map.fitBounds(bnd.getBounds());
  legendControl().addTo(map);
  L.control.scale({ imperial: false }).addTo(map);
  LISTINGS = await api("/api/listings");
  drawListings();
}

// ------------------------------------------------------------------ tabs
function switchTab(t) {
  activeTab = t;
  document.querySelectorAll(".tabs button").forEach(b => b.classList.toggle("on", b.dataset.tab === t));
  document.querySelectorAll(".tab").forEach(s => s.classList.toggle("on", s.id === "tab-" + t));
}
document.querySelectorAll(".tabs button").forEach(b => b.onclick = () => switchTab(b.dataset.tab));

// ------------------------------------------------------------------ map click
map.on("click", async (e) => {
  const { lat, lng } = e.latlng;
  setPick(lat, lng);
  if (activeTab === "fair") { $("fp-lat").value = lat.toFixed(6); $("fp-lon").value = lng.toFixed(6); return; }
  if (activeTab === "scenario") { $("sc-lat").value = lat.toFixed(6); $("sc-lon").value = lng.toFixed(6); return; }
  switchTab("explore");
  $("ex-result").innerHTML = "Predicting…";
  try {
    const r = await api("/api/predict", { lat, lon: lng, imar: $("ex-imar").value, area_m2: $("ex-area").value, emsal: $("ex-emsal").value, hisseli: $("ex-hisseli").value });
    const f = r.features;
    $("ex-result").innerHTML = `<div class="big">${fmt(r.pred_tl_m2)} TL/m²</div>
      ≈ <b>${fmt(r.pred_total_tl)} TL</b> for ${fmt(r.parcel.area_m2)} m² ${r.parcel.imar}<br>
      Price index: <b>${fmt(r.price_index, 1)}</b> (median = 100)<br>
      <span class="hint">${lat.toFixed(5)}, ${lng.toFixed(5)} · model ${r.model_version}</span>
      <table class="t"><tr><th>Feature</th><th>Value</th></tr>
      <tr><td>Distance to Safranbolu centre</td><td>${fmt(f.dist_centre / 1000, 2)} km</td></tr>
      <tr><td>Distance to Karabük centre</td><td>${fmt(f.dist_karabuk / 1000, 2)} km</td></tr>
      <tr><td>Distance to main road</td><td>${fmt(f.dist_main_road)} m</td></tr>
      <tr><td>Distance to school / hospital</td><td>${fmt(f.dist_schools)} / ${fmt(f.dist_hospitals)} m</td></tr>
      <tr><td>Distance to transit / park</td><td>${fmt(f.dist_transit)} / ${fmt(f.dist_parks)} m</td></tr>
      <tr><td>Elevation / slope</td><td>${fmt(f.elevation)} m / ${fmt(f.slope, 1)}°</td></tr>
      <tr><td>NDVI / NDBI / MNDWI</td><td>${fmt(f.ndvi, 2)} / ${fmt(f.ndbi, 2)} / ${fmt(f.mndwi, 2)}</td></tr>
      <tr><td>Built-up share (330 m)</td><td>${fmt(f.built_share_wc * 100, 1)} %</td></tr></table>`;
  } catch (err) { $("ex-result").innerHTML = `<div class="error">${err.message}</div>`; }
});

// ------------------------------------------------------------------ fair price
$("fp-go").onclick = async () => {
  const lat = +$("fp-lat").value, lon = +$("fp-lon").value;
  if (!lat || !lon) { $("fp-result").innerHTML = `<div class="error">Click the parcel location on the map first.</div>`; return; }
  setPick(lat, lon);
  $("fp-result").innerHTML = `<div class="result">Checking…</div>`;
  try {
    const r = await api("/api/fair_price", { lat, lon, imar: $("fp-imar").value, area_m2: $("fp-area").value, asking_price: $("fp-price").value, emsal: $("fp-emsal").value, hisseli: $("fp-hisseli").value });
    const pct = (r.ratio - 1) * 100;
    $("fp-result").innerHTML = `<div class="result"><span class="badge ${r.value_class}" style="font-size:15px">${r.value_class.toUpperCase()}</span><br><br>
      Asking: <b>${fmt(r.asking_total_tl)} TL</b> = ${fmt(r.asking_tl_m2)} TL/m²<br>
      Predicted: <b>${fmt(r.pred_total_tl)} TL</b> = ${fmt(r.pred_tl_m2)} TL/m²<br>
      Fair range (±${r.band * 100}%): ${fmt(r.fair_range_tl[0])} – ${fmt(r.fair_range_tl[1])} TL<br>
      The asking price is <b>${fmt(Math.abs(pct), 1)} % ${pct >= 0 ? "above" : "below"}</b> the model estimate.</div>`;
  } catch (err) { $("fp-result").innerHTML = `<div class="error">${err.message}</div>`; }
};

// ------------------------------------------------------------------ search
$("s-go").onclick = async () => {
  const imar = [...document.querySelectorAll("#s-imar input:checked")].map(i => i.value);
  try {
    const r = await api("/api/search", { budget_min: $("s-bmin").value, budget_max: $("s-bmax").value, area_min: $("s-amin").value, area_max: $("s-amax").value, imar, top: 15 });
    highlightLayer.clearLayers();
    const rows = r.results.map((l, i) => {
      L.circleMarker([l.latitude, l.longitude], { radius: 11, color: "#e8a33d", weight: 3, fill: false }).bindPopup(listingPopup(l)).addTo(highlightLayer);
      L.marker([l.latitude, l.longitude], { icon: L.divIcon({ className: "", html: `<b style="color:#000;background:#ffd27a;border-radius:8px;padding:0 4px">${i + 1}</b>` }) }).addTo(highlightLayer);
      return `<tr><td>${i + 1}</td><td>${l.imar}</td><td>${fmt(l.area_m2)}</td><td>${fmt(l.fiyat_tl)}</td><td>${fmt(l.ratio, 2)}</td><td><span class="badge ${l.value_class}">${l.value_class[0].toUpperCase()}</span></td></tr>`;
    }).join("");
    $("s-result").innerHTML = `<div class="result"><b>${r.count}</b> listings match. Top ${r.results.length} best value:
      <table class="t"><tr><th>#</th><th>İmar</th><th>m²</th><th>TL</th><th>ask/pred</th><th></th></tr>${rows}</table></div>`;
    if (r.results.length) map.fitBounds(highlightLayer.getLayers().filter(x => x.getLatLng).map(x => x.getLatLng()), { padding: [40, 40], maxZoom: 13 });
  } catch (err) { $("s-result").innerHTML = `<div class="error">${err.message}</div>`; }
};

// ------------------------------------------------------------------ filter
document.querySelectorAll("#f-imar input, #f-class input, #f-color").forEach(el => el.onchange = drawListings);

// ------------------------------------------------------------------ scenarios
$("sc-go").onclick = async () => {
  const lat = +$("sc-lat").value, lon = +$("sc-lon").value;
  if (!lat || !lon) { $("sc-result").innerHTML = `<div class="error">Click a location on the map first.</div>`; return; }
  $("sc-result").innerHTML = `<div class="result">Recomputing distances and predictions…</div>`;
  try {
    const r = await api("/api/scenario/facility", { lat, lon, kind: $("sc-kind").value, radius_km: $("sc-rad").value });
    scenarioLayer.clearLayers();
    L.imageOverlay("/static/" + r.overlay.url, r.overlay.bounds, { opacity: .9, zIndex: 50 }).addTo(scenarioLayer);
    L.circleMarker([lat, lon], { radius: 8, color: "#000", fillColor: "#ffd27a", fillOpacity: 1 }).bindTooltip("New " + r.kind).addTo(scenarioLayer);
    const st = Object.entries(r.stats).sort((a, b) => parseInt(a[0].split("_")[1]) - parseInt(b[0].split("_")[1])).map(([k, v]) => `<tr><td>${k.replace("within_", "≤ ")}</td><td>${fmt(v.mean_before)}</td><td>${fmt(v.mean_after)}</td><td>${v.mean_change_pct > 0 ? "+" : ""}${fmt(v.mean_change_pct, 2)} %</td></tr>`).join("");
    const aff = r.affected_listings.slice(0, 8).map(a => `${a.ilan_no}: ${a.change_pct > 0 ? "+" : ""}${a.change_pct}%`).join(", ");
    $("sc-result").innerHTML = `<div class="result"><b>New ${r.kind}</b> · max change ${r.max_change_pct > 0 ? "+" : ""}${fmt(r.max_change_pct, 1)} %
      <table class="t"><tr><th>Area</th><th>Before</th><th>After</th><th>Change</th></tr>${st}</table>
      <p class="hint">Mean predicted TL/m² for the reference parcel. Red = value increase, blue = decrease (map layer “Scenario change”, colour scale ±${r.overlay.lim} %).</p>
      ${r.n_affected} listings affected${aff ? ": " + aff : ""}</div>`;
  } catch (err) { $("sc-result").innerHTML = `<div class="error">${err.message}</div>`; }
};

$("sp-go").onclick = async () => {
  const lat = +$("sc-lat").value, lon = +$("sc-lon").value;
  if (!lat || !lon) { $("sp-result").innerHTML = `<div class="error">Click a location on the map first.</div>`; return; }
  try {
    const r = await api("/api/scenario/parcel", { lat, lon, imar: $("sp-imar").value, emsal: $("sp-emsal").value, area_m2: $("sp-area").value,
      changes: { imar: $("sp-imar2").value, emsal: $("sp-emsal2").value, gabari_m: $("sp-gab2").value } });
    $("sp-result").innerHTML = `<div class="result">Before: <b>${fmt(r.before.pred_tl_m2)} TL/m²</b> (${r.before.parcel.imar}, emsal ${r.before.parcel.emsal})<br>
      After: <b>${fmt(r.after.pred_tl_m2)} TL/m²</b> (${r.after.parcel.imar}, emsal ${r.after.parcel.emsal}, gabari ${r.after.parcel.gabari_m})<br>
      Change: <b>${r.change_pct > 0 ? "+" : ""}${fmt(r.change_pct, 2)} %</b> · total ${fmt(r.before.pred_total_tl)} → ${fmt(r.after.pred_total_tl)} TL</div>`;
  } catch (err) { $("sp-result").innerHTML = `<div class="error">${err.message}</div>`; }
};

init().catch(e => alert("Could not load the application data: " + e.message));
