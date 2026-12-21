/*
 * F1 Strategy Lab - dashboard logic (plain JavaScript, no build step).
 *
 * HOW THE PAGE IS ORGANISED
 *   1. Pure helpers      formatting, CSV, grouping, the strategy simulator (no DOM, unit-testable in Node)
 *   2. State + loading   what is selected (year / Grand Prix / driver / tab) and which JSON files are fetched
 *   3. Charts            one function per plot type; ALL of them draw from `chart.rows`
 *   4. Expand modal      Chart | Data | Method | Rejected tabs for every chart
 *   5. Track map         canvas drawing + time slider + running order
 *   6. Tabs              Race, Driver, Track map, Prediction, Strategy lab, Model report, Data quality
 *   7. Refresh button    asks the Python server (server.py) to look for new races; shows progress
 *
 * KEY RULE: the chart and its data table are both built from the SAME `chart.rows` list that the
 * pipeline wrote, so they can never disagree. Nothing is recalculated here except the strategy
 * simulator and the track-map data table.
 */
'use strict';

/* ====================================================================== 1. PURE HELPERS */
const COMPOUND = { SOFT: '#e10600', MEDIUM: '#ffd12e', HARD: '#e8e8e8', INTERMEDIATE: '#39b54a', WET: '#2f7fe0' };
const PALETTE = ['#4cc9f0', '#f72585', '#ffd166', '#06d6a0', '#b388ff', '#ff9f1c', '#80ed99', '#e5989b'];
const LAP_KEYS = new Set(['lap_time', 'best_lap', 'median_lap', 'avg_pace']);

/** Seconds -> "1:32.456" (lap-time style). */
function fmtLap(s) {
  if (s == null) return '–';
  const m = Math.floor(s / 60), r = s - m * 60;
  return m + ':' + r.toFixed(3).padStart(6, '0');
}
/** One table cell value as text. */
function fmtVal(v, key) {
  if (v == null) return '–';
  if (typeof v === 'number') return LAP_KEYS.has(key) && v > 60 ? fmtLap(v) : String(Number(v.toFixed(3)));
  return String(v);
}
/** Group rows by a key, keeping first-seen order. Returns a Map. */
function groupBy(rows, key) {
  const m = new Map();
  for (const r of rows) { if (!m.has(r[key])) m.set(r[key], []); m.get(r[key]).push(r); }
  return m;
}
/** Rows + column definitions -> CSV text (header uses the labels incl. units). */
function toCSV(columns, rows) {
  const esc = v => { v = v == null ? '' : String(v); return /[",\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v; };
  const head = columns.map(c => esc(c.label + (c.unit ? ` (${c.unit})` : '')));
  return [head.join(','), ...rows.map(r => columns.map(c => esc(r[c.key])).join(','))].join('\n');
}
/** removed / received, as a percentage string. */
function rate(removed, received) { return received ? (100 * removed / received).toFixed(1) + '%' : '–'; }

/** A starting strategy: n stops spread evenly over the race, compounds alternating MEDIUM / HARD / SOFT. */
function defaultPlan(stops, laps) {
  const cycle = ['MEDIUM', 'HARD', 'SOFT', 'HARD', 'MEDIUM'];
  return { stops: Array.from({ length: stops }, (_, i) => Math.round(laps * (i + 1) / (stops + 1))),
           compounds: Array.from({ length: stops + 1 }, (_, i) => cycle[i % cycle.length]) };
}
/** Same rules as the server's StrategyPlan check, so mistakes are shown before any request is sent. */
function validatePlan(plan, minStint = 3, maxStint = 45) {
  const errors = [], edges = [0, ...plan.stops, plan.laps];
  if (plan.compounds.length !== plan.stops.length + 1) errors.push('Each stint needs a compound.');
  for (let i = 1; i < edges.length; i++) {
    const len = edges[i] - edges[i - 1];
    if (len < minStint) errors.push(`Stint ${i} is ${len} lap(s) long: the minimum is ${minStint}.`);
    else if (len > maxStint) errors.push(`Stint ${i} is ${len} laps long: the model only knows tyres up to ${maxStint} laps.`);
  }
  if (new Set(plan.compounds).size < 2) errors.push('Use at least two different compounds (dry-race rule).');
  return errors;
}
/** Seconds -> 1:23:45.678 (race time). */
function fmtRace(s) {
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s - h * 3600 - m * 60;
  return `${h}:${String(m).padStart(2, '0')}:${r.toFixed(3).padStart(6, '0')}`;
}
if (typeof module !== 'undefined') module.exports = { fmtLap, fmtVal, groupBy, toCSV, rate, defaultPlan, validatePlan, fmtRace };
if (typeof document !== 'undefined') {   // ---- everything below needs a browser (skipped under Node tests)

/* ============================================================== 2. STATE + LOADING */
const DATA = 'data/';
const S = {            // everything the page knows about "what is selected"
  index: null, year: null, key: null, driver: null, tab: 'race',
  charts: [],          // live Chart.js instances (destroyed on every re-render)
  timers: [],          // setInterval ids of the track animation
  marker: null,        // lap shown as a vertical line on lap-based charts (set by the track slider)
  trackState: null,    // {t, i, race} of the most recently drawn track map
};
const cache = new Map();
const drawQueue = [];   // chart drawings waiting until their canvas is attached to the page
function flushDraws() { while (drawQueue.length) drawQueue.shift()(); }
const TABS = [['race', 'Race'], ['driver', 'Driver'], ['track', 'Track map'], ['predict', 'Prediction'],
              ['strategy', 'Strategy lab'], ['models', 'Model report'], ['quality', 'Data quality']];
const $ = (sel, el = document) => el.querySelector(sel);

/** Fetch + cache a JSON file from data/. */
async function load(file) {
  if (!cache.has(file)) {
    cache.set(file, fetch(DATA + file, { cache: 'no-cache' }).then(r => {
      if (!r.ok) throw new Error(`${file}: HTTP ${r.status}`);
      return r.json();
    }));
  }
  try { return await cache.get(file); } catch (e) { cache.delete(file); throw e; }
}

/** Tiny DOM builder: h('div', {class:'x', onclick: fn}, child, ...). */
function h(tag, props = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v == null || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k === 'html') el.innerHTML = v;
    else if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v);
  }
  for (const kid of kids.flat()) if (kid != null && kid !== false) el.append(kid.nodeType ? kid : String(kid));
  return el;
}
function select(options, value, onchange) {
  const el = h('select', { onchange: e => onchange(e.target.value) },
    options.map(([v, label]) => h('option', { value: v }, label)));
  el.value = value ?? '';
  return el;
}

/* URL <-> state, so a link reopens the same view. */
function readHash() {
  const p = new URLSearchParams(location.hash.slice(1));
  S.year = p.get('y') ? +p.get('y') : null; S.key = p.get('gp') ? +p.get('gp') : null;
  S.driver = p.get('d') || null; S.tab = p.get('tab') || 'race';
}
function writeHash() {
  const p = new URLSearchParams();
  if (S.year) p.set('y', S.year); if (S.key) p.set('gp', S.key);
  if (S.driver) p.set('d', S.driver); p.set('tab', S.tab);
  history.replaceState(null, '', '#' + p);
}

const sessionsOf = y => (S.index.sessions[String(y)] || []);
const sessionInfo = () => sessionsOf(S.year).find(s => s.session_key === S.key);
let teamColours = {};
function indexTeamColours() {
  for (const y in S.index.sessions) for (const s of S.index.sessions[y]) for (const d of s.drivers)
    if (d.colour) teamColours[d.team] = d.colour;
}
const teamColour = t => teamColours[t] || '#8a8f9c';

/** Colour + dash for a driver code within a race (teammates share a colour; the 2nd is dashed). */
function driverStyle(code, race) {
  const d = race && race.drivers.find(x => x.code === code);
  if (!d) return { color: PALETTE[0], dash: [] };
  const mates = race.drivers.filter(x => x.team === d.team).sort((a, b) => a.number - b.number);
  return { color: d.colour || teamColour(d.team), dash: mates[0] === d ? [] : [6, 3] };
}

/* ======================================================================== 3. CHARTS */
Chart.defaults.color = '#98a0b3';
Chart.defaults.borderColor = '#2a2f3a';
Chart.register({   // draws a vertical line at S.marker on charts whose x axis is "lap"
  id: 'marker',
  afterDatasetsDraw(c) {
    if (!c.options.plugins.marker || !c.options.plugins.marker.on || S.marker == null || !c.scales.x) return;
    const x = c.scales.x.getPixelForValue(S.marker), a = c.chartArea, g = c.ctx;
    g.save(); g.strokeStyle = '#ffffff'; g.setLineDash([4, 3]); g.beginPath();
    g.moveTo(x, a.top); g.lineTo(x, a.bottom); g.stroke(); g.restore();
  },
});

/** Rows to show: in the Driver tab, charts with a "driver" column are cut down to the selected driver. */
function visibleRows(chart) {
  const hasDriver = chart.columns.some(c => c.key === 'driver');
  return (S.tab === 'driver' && S.driver && hasDriver) ? chart.rows.filter(r => r.driver === S.driver) : chart.rows;
}
const labelOf = (chart, key) => (chart.columns.find(c => c.key === key) || { label: key }).label;

function axisOpts(p, extra = {}) {
  return {
    responsive: true, maintainAspectRatio: false, animation: false,
    interaction: { mode: 'nearest', intersect: false },
    scales: {
      x: { title: { display: !!p.xlabel, text: p.xlabel }, ...(extra.x || {}) },
      y: { title: { display: !!p.ylabel, text: p.ylabel }, reverse: !!p.yreverse, ...(extra.y || {}) },
    },
    plugins: { legend: { display: extra.legend !== false, labels: { boxWidth: 10, font: { size: 10 } } },
               marker: { on: p.x === 'lap' }, ...(extra.plugins || {}) },
  };
}

/** Draw one chart type into a canvas. Returns the Chart.js instance. */
function drawChart(cv, chart, rows, race) {
  const p = chart.plot;
  if (p.type === 'line') {
    const mk = (label, pts, color, dash) => ({ label, data: pts, borderColor: color, backgroundColor: color,
      borderDash: dash || [], pointRadius: 0, pointHoverRadius: 3, borderWidth: 1.6, spanGaps: true, parsing: false });
    let ds = [];
    if (p.group) {
      for (const [g, rs] of groupBy(rows, p.group)) {
        const st = p.group === 'driver' ? driverStyle(g, race)
          : { color: COMPOUND[g] || PALETTE[ds.length % PALETTE.length], dash: [] };
        ds.push(mk(g, rs.filter(r => r[p.y] != null).map(r => ({ x: r[p.x], y: r[p.y] })), st.color, st.dash));
      }
    } else {
      p.ys.forEach((y, i) => ds.push(mk(labelOf(chart, y),
        rows.filter(r => r[y] != null).map(r => ({ x: r[p.x], y: r[y] })), PALETTE[i % PALETTE.length])));
    }
    return new Chart(cv, { type: 'line', data: { datasets: ds }, options: axisOpts(p, { x: { type: 'linear' } }) });
  }
  if (p.type === 'bar') {
    const colors = rows.map(r => p.color_key ? teamColour(r[p.color_key]) : '#e10600');
    return new Chart(cv, { type: 'bar',
      data: { labels: rows.map(r => r[p.x]), datasets: [{ data: rows.map(r => r[p.y]), backgroundColor: colors }] },
      options: axisOpts(p, { legend: false }) });
  }
  if (p.type === 'stacked') {
    const cats = [...new Set(rows.map(r => r[p.x]))];
    const ds = [...groupBy(rows, p.group)].map(([g, rs], i) => ({ label: g, backgroundColor: COMPOUND[g] || PALETTE[i],
      data: cats.map(c => (rs.find(r => r[p.x] === c) || {})[p.y] || 0) }));
    return new Chart(cv, { type: 'bar', data: { labels: cats, datasets: ds },
      options: axisOpts(p, { x: { stacked: true }, y: { stacked: true, max: 100 } }) });
  }
  if (p.type === 'stints') {   // one floating bar per stint, drawn on top of each other (grouped:false)
    const drivers = [...new Set(rows.map(r => r.driver))];
    const maxStint = Math.max(...rows.map(r => r.stint));
    const ds = [];
    for (let n = 1; n <= maxStint; n++) {
      const per = drivers.map(d => rows.find(r => r.driver === d && r.stint === n));
      ds.push({ label: 'Stint ' + n, grouped: false, barPercentage: 0.75,
        data: per.map(r => r ? [r.lap_start - 1, r.lap_end] : null),
        backgroundColor: per.map(r => r ? (COMPOUND[r.compound] || '#888') : 'transparent'),
        borderColor: '#0f1115', borderWidth: 1, _rows: per });
    }
    return new Chart(cv, { type: 'bar', data: { labels: drivers, datasets: ds },
      options: { ...axisOpts({ xlabel: 'Lap', ylabel: '' }, { legend: false, x: { type: 'linear', min: 0 } }),
        indexAxis: 'y',
        plugins: { legend: { display: false }, marker: { on: true },
          tooltip: { callbacks: { label: c => { const r = c.dataset._rows[c.dataIndex];
            return r ? `${r.compound}: laps ${r.lap_start}-${r.lap_end}` : ''; } } } } } });
  }
  throw new Error('unknown plot type ' + p.type);
}

/** Sortable table. `columns` come from the chart, `rows` are the plotted rows. */
function tableEl(columns, rows, opt = {}) {
  let sortKey = null, dir = 1;
  const wrap = h('div', { class: 'tablewrap' });
  const draw = () => {
    const data = sortKey ? [...rows].sort((a, b) => {
      const x = a[sortKey], y = b[sortKey];
      return (x == null) - (y == null) || (x > y ? 1 : x < y ? -1 : 0) * dir;
    }) : rows;
    const shown = data.slice(0, opt.limit || 2000);
    wrap.replaceChildren(h('table', {},
      h('thead', {}, h('tr', {}, columns.map(c => h('th', { onclick: () => {
        dir = sortKey === c.key ? -dir : 1; sortKey = c.key; draw(); } },
        c.label + (c.unit ? ` (${c.unit})` : '') + (sortKey === c.key ? (dir > 0 ? ' ▲' : ' ▼') : ''))))),
      h('tbody', {}, shown.map(r => h('tr', {}, columns.map(c => {
        const v = r[c.key];
        if (c.key === 'compound' && v) return h('td', {}, h('span', { class: 'chip', style: `background:${COMPOUND[v] || '#888'}` }), v);
        return h('td', { class: (typeof v === 'number' ? 'num ' : '') + (c.key === 'raw' ? 'raw' : '') }, fmtVal(v, c.key));
      }))))));
    if (data.length > shown.length) wrap.append(h('p', { class: 'muted', style: 'padding:6px' },
      `Showing the first ${shown.length} of ${data.length} rows. Download the CSV for all of them.`));
  };
  draw();
  return wrap;
}

function stintLegend() {
  return h('div', { class: 'legend' }, Object.entries(COMPOUND).map(([c, col]) =>
    h('span', {}, h('span', { class: 'chip', style: `background:${col}` }), c)));
}

/** Body of a chart card (or of the Chart tab in the modal). */
async function chartBody(chart, race, big) {
  if (chart.status !== 'ok') {
    return h('div', { class: 'empty' }, `Not enough data to draw this (have ${chart.n} rows, need ${chart.need}). `,
      'Open Expand → Rejected to see what was removed.');
  }
  if (chart.plot.type === 'track') return trackView(chart, race);
  const rows = visibleRows(chart);
  if (!rows.length) return h('div', { class: 'empty' }, 'No rows for this selection.');
  if (chart.plot.type === 'table') return tableEl(chart.columns, rows);
  const cv = h('canvas');
  const box = h('div', { class: 'chartbox' + (big ? ' big' : '') }, cv);
  drawQueue.push(() => S.charts.push(drawChart(cv, chart, rows, race)));
  return h('div', {}, box, chart.plot.type === 'stints' ? stintLegend() : null);
}

/** One card: title, badges, Expand button, chart. `meta` = {quality, session_keys, drivers}. */
async function card(chart, race, meta) {
  const wide = ['table', 'track'].includes(chart.plot.type) || chart.id === 'tyre_strategy';
  const rej = chart.tables.reduce((n, t) => n + (meta.quality[t] ? meta.quality[t].rejected + meta.quality[t].excluded : 0), 0);
  return h('section', { class: 'card' + (wide ? ' wide' : '') },
    h('header', {}, h('h2', {}, chart.title),
      h('div', {}, h('span', { class: 'badge' + (rej ? ' warn' : '') }, `${rej} rows removed`),
        h('button', { onclick: () => openModal(chart, race, meta) }, '⤢ Expand'))),
    await chartBody(chart, race, false));
}

/* =================================================================== 4. EXPAND MODAL */
async function openModal(chart, race, meta) {
  const modal = $('#modal');
  let modalChart = null, tab = 'chart';
  const body = h('div', { class: 'mbody' });
  const tabsEl = h('div', { class: 'mtabs' });
  const close = () => { if (modalChart) modalChart.destroy(); modal.hidden = true; modal.replaceChildren(); document.onkeydown = null; };
  document.onkeydown = e => { if (e.key === 'Escape') close(); };

  const rows = visibleRows(chart);
  async function show(t) {
    tab = t;
    if (modalChart) { modalChart.destroy(); modalChart = null; }
    [...tabsEl.children].forEach(b => b.classList.toggle('on', b.dataset.t === t));
    body.replaceChildren(h('p', { class: 'muted' }, 'Loading…'));
    if (t === 'chart') {
      if (chart.status === 'ok' && !['table', 'track'].includes(chart.plot.type) && rows.length) {
        const cv = h('canvas');
        body.replaceChildren(h('div', { class: 'chartbox big' }, cv), chart.plot.type === 'stints' ? stintLegend() : null);
        modalChart = drawChart(cv, chart, rows, race);
      } else body.replaceChildren(await chartBody(chart, race, true));
    } else if (t === 'data') body.replaceChildren(...dataTab(chart, race, rows));
    else if (t === 'method') body.replaceChildren(...methodTab(chart));
    else body.replaceChildren(...await rejectedTab(chart, race, meta));
  }
  [['chart', 'Chart'], ['data', 'Data'], ['method', 'Method'], ['rejected', 'Rejected / excluded']].forEach(([t, l]) =>
    tabsEl.append(h('button', { 'data-t': t, onclick: () => show(t) }, l)));
  modal.replaceChildren(h('div', { class: 'box' },
    h('div', { class: 'mhead' }, h('h2', {}, chart.title), h('button', { onclick: close }, '✕ Close')), tabsEl, body));
  modal.hidden = false;
  flushDraws();
  modal.onclick = e => { if (e.target === modal) close(); };
  show('chart');
}

function download(name, text) {
  const a = h('a', { href: URL.createObjectURL(new Blob([text], { type: 'text/csv' })), download: name });
  document.body.append(a); a.click(); a.remove();
}

/** Data tab: the EXACT rows that were plotted. */
function dataTab(chart, race, rows) {
  let cols = chart.columns;
  if (chart.plot.type === 'track') { rows = trackRows(); }
  return [
    h('div', { class: 'toolbar' }, h('span', { class: 'badge' }, `${rows.length} rows (n = ${rows.length})`),
      h('span', { class: 'muted' }, 'These are the exact rows the chart is drawn from.'),
      h('button', { onclick: () => download(chart.id + '.csv', toCSV(cols, rows)) }, '⬇ Download CSV')),
    tableEl(cols, rows)];
}

/** Method tab: rendered from the method object written by the pipeline (methods.py). */
function methodTab(chart) {
  const m = chart.method, list = (t, a) => a.length ? [h('h3', {}, t), h('ul', {}, a.map(x => h('li', {}, x)))] : [];
  return [h('p', {}, m.summary),
    h('h3', {}, 'Data source'), h('p', {}, m.source.map(s => h('span', { class: 'badge' }, s))),
    h('h3', {}, 'Steps'), h('ol', {}, m.steps.map(s => h('li', {}, s))),
    h('h3', {}, 'Formula'), h('div', { class: 'formula' }, m.formula),
    h('h3', {}, 'Baseline'), h('p', {}, m.baseline),
    ...list('Assumptions', m.assumptions), ...list('Limitations', m.limitations)];
}

/** Rejected tab: counts + every removed row relevant to this chart. */
async function rejectedTab(chart, race, meta) {
  const keys = meta.session_keys;
  const files = await Promise.all(keys.map(k => load(`rejected_${k}.json`)));
  let rows = files.flatMap(f => f.rows).filter(r => chart.tables.includes(r.table));
  rows = rows.concat(chart.dropped);
  const drivers = meta.drivers || [];
  const num = (drivers.find(d => d.code === S.driver) || {}).number;
  if (S.tab === 'driver' && S.driver && num != null) rows = rows.filter(r => r.driver_number === num);
  rows.forEach(r => { r.driver = (drivers.find(d => d.number === r.driver_number) || {}).code || r.driver_number; });

  const counts = chart.tables.map(t => { const q = meta.quality[t] || { received: 0, rejected: 0, excluded: 0, used: 0 };
    return h('tr', {}, h('td', {}, t), [q.received, q.rejected, q.excluded, q.used].map(v => h('td', { class: 'num' }, v)),
      h('td', { class: 'num' }, rate(q.rejected, q.received)), h('td', { class: 'num' }, rate(q.excluded, q.received))); });
  const summary = h('table', {}, h('thead', {}, h('tr', {}, ['Table', 'Received', 'Rejected (validation)', 'Excluded (cleaning)',
    'Used', 'Rejection rate', 'Exclusion rate'].map(x => h('th', {}, x)))), h('tbody', {}, counts));

  const stage = select([['', 'all stages'], ['validation', 'validation'], ['cleaning', 'cleaning'], ['aggregation', 'aggregation']], '', () => draw());
  const rule = select([['', 'all rules'], ...[...new Set(rows.map(r => r.rule))].sort().map(x => [x, x])], '', () => draw());
  const rawBox = h('input', { type: 'checkbox', onchange: () => draw() });
  const out = h('div'), cols = [col('stage', 'Stage'), col('table', 'Table'), col('rule', 'Rule'), col('reason', 'Reason'),
    col('driver', 'Driver'), col('lap_number', 'Lap')];
  let shown = [];
  function draw() {
    shown = rows.filter(r => (!stage.value || r.stage === stage.value) && (!rule.value || r.rule === rule.value));
    const c = rawBox.checked ? [...cols, col('raw', 'Raw record')] : cols;
    out.replaceChildren(shown.length ? tableEl(c, shown, { limit: 500 }) : h('div', { class: 'empty' }, 'Nothing was removed here.'));
  }
  draw();
  return [h('p', { class: 'muted' }, 'Validation = failed a sanity check when loaded. Cleaning = valid but removed from the analysis ' +
      '(out-laps, safety-car laps, slow laps...). Aggregation = an age/team group too small to plot. ' +
      'For every table: received = rejected + excluded + used.'),
    summary, h('div', { class: 'toolbar', style: 'margin-top:12px' }, stage, rule,
      h('label', {}, rawBox, ' show raw records'), h('span', { class: 'badge' }, `${rows.length} rows`),
      h('button', { onclick: () => download(chart.id + '_removed.csv', toCSV([...cols, col('raw', 'Raw record')], shown)) }, '⬇ CSV')),
    out];
}
function col(key, label, unit = '') { return { key, label, unit }; }

/* ===================================================================== 5. TRACK MAP */
/** Rows shown in the Data tab of the track map: the dots currently on screen. */
function trackRows() {
  const st = S.trackState;
  if (!st) return [];
  const { t, i } = st;
  return Object.entries(t.cars).map(([code, c]) => ({ driver: code, x: c.x[i], y: c.y[i], position: c.pos[i],
    time_s: Math.round(t.t_start + i * t.step) })).sort((a, b) => (a.position ?? 99) - (b.position ?? 99));
}

async function trackView(chart, race) {
  if (!race.track_file) return h('div', { class: 'empty' }, 'Track map unavailable for this race (no location data).');
  const t = await load(race.track_file);
  const st = S.trackState = { t, i: 0, race };
  const cv = h('canvas'), order = h('div', { class: 'order' }), label = h('span', { class: 'muted' });
  const slider = h('input', { type: 'range', min: 0, max: t.n - 1, value: 0 });
  const speed = select([['1', 'slow'], ['3', 'normal'], ['8', 'fast'], ['20', 'very fast']], '3', () => {});
  const play = h('button', { class: 'primary' }, '▶ Play');

  // fixed scale from the outline so dots never jump
  const xs = t.outline.map(p => p[0]), ys = t.outline.map(p => p[1]);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];

  let tries = 0;
  function draw() {
    if (!cv.clientWidth && tries++ < 30) { requestAnimationFrame(draw); return; }   // not attached yet
    const dpr = window.devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
    cv.width = W * dpr; cv.height = H * dpr;
    const g = cv.getContext('2d'); g.scale(dpr, dpr);
    const pad = 28, sc = Math.min((W - 2 * pad) / ((x1 - x0) || 1), (H - 2 * pad) / ((y1 - y0) || 1));
    const px = x => pad + (x - x0) * sc + (W - 2 * pad - (x1 - x0) * sc) / 2;
    const py = y => H - (pad + (y - y0) * sc + (H - 2 * pad - (y1 - y0) * sc) / 2);   // flip y: up = north
    g.lineJoin = g.lineCap = 'round'; g.strokeStyle = '#3a4150'; g.lineWidth = 9; g.beginPath();
    t.outline.forEach((p, k) => k ? g.lineTo(px(p[0]), py(p[1])) : g.moveTo(px(p[0]), py(p[1]))); g.closePath(); g.stroke();
    g.font = '10px system-ui'; g.textAlign = 'center';
    cv._dots = [];
    for (const [code, c] of Object.entries(t.cars)) {
      if (c.x[st.i] == null) continue;
      const X = px(c.x[st.i]), Y = py(c.y[st.i]);
      g.fillStyle = driverStyle(code, race).color; g.strokeStyle = '#0f1115'; g.lineWidth = 2;
      g.beginPath(); g.arc(X, Y, 6, 0, 7); g.fill(); g.stroke();
      g.fillStyle = '#fff'; g.fillText(code, X, Y - 10); cv._dots.push([code, X, Y]);
    }
    const lap = t.lap_at[st.i];
    label.textContent = `race time ${Math.floor((t.t_start + st.i * t.step) / 60)}:${String(Math.floor((t.t_start + st.i * t.step) % 60)).padStart(2, '0')} · leader on lap ${lap}`;
    order.replaceChildren(h('div', { class: 'muted' }, 'Running order'),
      ...trackRows().map(r => h('div', {}, h('b', {}, r.position ?? '–'),
        h('span', { class: 'chip', style: `background:${driverStyle(r.driver, race).color}` }), r.driver)));
    S.marker = lap;
    S.charts.forEach(ch => { if (ch.options.plugins.marker && ch.options.plugins.marker.on) ch.draw(); });
  }
  slider.oninput = () => { st.i = +slider.value; draw(); };
  play.onclick = () => {
    if (S.timers.length) { S.timers.forEach(clearInterval); S.timers = []; play.textContent = '▶ Play'; return; }
    play.textContent = '⏸ Pause';
    S.timers.push(setInterval(() => {
      st.i = Math.min(t.n - 1, st.i + +speed.value); slider.value = st.i; draw();
      if (st.i >= t.n - 1) { S.timers.forEach(clearInterval); S.timers = []; play.textContent = '▶ Play'; }
    }, 100));
  };
  cv.onclick = e => {                                    // click a dot -> open that driver
    const r = cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    const hit = (cv._dots || []).find(([, X, Y]) => Math.hypot(X - x, Y - y) < 12);
    if (hit) { S.driver = hit[0]; S.tab = 'driver'; render(); }
  };
  const view = h('div', {}, h('div', { class: 'trackgrid' }, cv, order),
    h('div', { class: 'controls' }, play, slider, speed), h('div', {}, label));
  requestAnimationFrame(draw);
  return view;
}

/* ======================================================================== 6. TABS */
async function renderCharts(charts, race, meta, filter) {
  const grid = h('div', { class: 'grid' });
  for (const c of charts.filter(filter)) grid.append(await card(c, race, meta));
  return grid;
}
const needRace = msg => h('div', { class: 'empty' }, msg);

function qualityBadges(q) {
  const l = q.laps;
  return h('p', {}, h('span', { class: 'badge' }, `laps received ${l.received}`),
    h('span', { class: 'badge warn' }, `rejected ${l.rejected} (${rate(l.rejected, l.received)})`),
    h('span', { class: 'badge warn' }, `excluded ${l.excluded} (${rate(l.excluded, l.received)})`),
    h('span', { class: 'badge' }, `used ${l.used}`));
}

async function getRace() {
  const s = sessionInfo();
  return s ? load(s.file) : null;
}
function raceMeta(race) {
  return { quality: race.quality, session_keys: [race.session_key], drivers: race.drivers };
}

async function renderTab(main) {
  const tab = S.tab;
  if (tab === 'quality') return renderQuality(main);
  if (tab === 'strategy') return renderStrategy(main);
  if (tab === 'predict') return renderPredict(main);
  if (tab === 'models') return renderModels(main);

  const race = await getRace();
  if (!race) return main.append(needRace('Pick a year and a Grand Prix in the bar above.'));
  const meta = raceMeta(race);
  const head = h('div', {}, h('h2', {}, `${race.year} ${race.name}`),
    h('p', { class: 'muted' }, `${race.circuit}, ${race.country} · ${(race.date || '').slice(0, 10)}`), qualityBadges(race.quality));

  if (tab === 'race') {
    main.append(head, await renderCharts(race.charts, race, meta, c => c.scope === 'race' || c.scope === 'both'));
  } else if (tab === 'driver') {
    if (!S.driver) return main.append(head, needRace('Pick a driver in the bar above (or click a dot on the track map).'));
    const d = race.drivers.find(x => x.code === S.driver);
    main.append(head, h('h2', {}, d ? `${d.name} · ${d.team}` : S.driver),
      await renderCharts(race.charts, race, meta, c => ['both', 'driver'].includes(c.scope)));
  } else if (tab === 'track') {
    const byId = id => race.charts.find(c => c.id === id);
    main.append(head, await renderCharts(race.charts, race, meta, c => c.id === 'track'));
    S.marker = null;
    main.append(h('p', { class: 'muted' }, 'The white dashed line on the charts below follows the map’s time slider.'),
      await renderCharts(race.charts, race, meta, c => c.id === 'position_by_lap' || c.id === 'lap_times'));
  }
}

function renderQuality(main) {
  const rows = [], totals = {};
  for (const y of S.index.years) for (const s of sessionsOf(y)) {
    const l = s.quality.laps;
    rows.push({ year: y, race: s.name, received: l.received, rejected: l.rejected, excluded: l.excluded, used: l.used,
      rej_rate: rate(l.rejected, l.received), exc_rate: rate(l.excluded, l.received),
      other: Object.entries(s.quality).filter(([t]) => t !== 'laps').reduce((n, [, q]) => n + q.rejected + q.excluded, 0) });
    for (const [t, q] of Object.entries(s.quality)) {
      const k = `${y}|${t}`; totals[k] ||= { year: y, table: t, received: 0, rejected: 0, excluded: 0, used: 0 };
      for (const f of ['received', 'rejected', 'excluded', 'used']) totals[k][f] += q[f];
    }
  }
  const tot = Object.values(totals).map(t => ({ ...t, rej_rate: rate(t.rejected, t.received), exc_rate: rate(t.excluded, t.received) }));
  main.append(h('h2', {}, 'Data quality'),
    h('p', { class: 'muted' }, 'Rejected = failed validation when loaded. Excluded = valid but removed by a cleaning rule. ' +
      'For every table: received = rejected + excluded + used. Open any chart’s Expand → Rejected tab to see the rows.'),
    h('h3', {}, 'Per season and table'),
    tableEl([col('year', 'Year'), col('table', 'Table'), col('received', 'Received'), col('rejected', 'Rejected'),
      col('excluded', 'Excluded'), col('used', 'Used'), col('rej_rate', 'Rejection rate'), col('exc_rate', 'Exclusion rate')], tot),
    h('h3', {}, 'Per race (laps table)'),
    tableEl([col('year', 'Year'), col('race', 'Grand Prix'), col('received', 'Laps received'), col('rejected', 'Rejected'),
      col('excluded', 'Excluded'), col('used', 'Used'), col('rej_rate', 'Rejection rate'), col('exc_rate', 'Exclusion rate'),
      col('other', 'Other tables removed')], rows));
}

/* ============================================================ 6b. MACHINE-LEARNING TABS
 * Prediction     three forms (podium, stops, pit soon): POST api/predict/<model> -> probabilities
 * Strategy lab   the degradation model: you choose the stops, it predicts every lap
 * Model report   the training report written by train.py (data/ml_<model>.json): works without the server
 */
const ML = { available: false, models: {} };
const ML_NAMES = ['podium', 'stops', 'pit_soon', 'degradation'];
const MODEL_TITLES = { podium: 'Podium', stops: 'Pit stops', pit_soon: 'Pit soon', degradation: 'Tyre degradation' };
const f3 = v => (v == null ? '–' : Number(v).toFixed(3));

async function probeML() {
  try {
    const r = await api('ml/status');
    ML.available = r.ok && !!r.body && !!r.body.models;
    ML.models = (r.body && r.body.models) || {};
  } catch (e) { ML.available = false; }
}
async function loadReport(name) { try { return await load(`ml_${name}.json`); } catch (e) { return null; } }
async function callPredict(name, payload) {
  const r = await fetch('api/predict/' + name, { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload) });
  let body = null;
  try { body = await r.json(); } catch (e) { /* not JSON */ }
  return { ok: r.ok, code: r.status, body };
}
const notTrained = name => h('div', { class: 'empty' }, `The ${name} model has not been trained yet. Run `,
  h('code', {}, `python pipeline/train.py ${name}`), ' and reload this page.');
const needServer = () => h('div', { class: 'warnbox' }, 'Predictions need the Python server: ',
  h('code', {}, 'python pipeline/server.py'), '. The Model report tab works without it.');
const section = (title, ...kids) => h('section', { class: 'card wide' }, h('h2', {}, title), ...kids);
const kv = pairs => h('table', { class: 'kv' }, h('tbody', {}, pairs.map(([k, v]) => h('tr', {}, h('th', {}, k), h('td', {}, v)))));
function chartBox(config) {
  const cv = h('canvas');
  drawQueue.push(() => S.charts.push(new Chart(cv, config)));
  return h('div', { class: 'chartbox' }, cv);
}

/* ---------------------------------------------------------------- Prediction */
function probBars(probs) {
  return h('div', {}, Object.entries(probs).sort((a, b) => b[1] - a[1]).map(([label, p]) =>
    h('div', { class: 'bar' }, h('span', { class: 'lab' }, label),
      h('span', { class: 'track' }, h('span', { class: 'fill', style: `width:${(p * 100).toFixed(1)}%` })),
      h('b', {}, (p * 100).toFixed(1) + '%'))));
}

/** One prediction card: fields -> POST api/predict/<model> -> probabilities. */
function formCard(model, rep, title, blurb, fields) {
  const values = {}, els = {};
  const result = h('div', { class: 'result muted' }, 'Fill in the form and press Predict.');
  const inputs = fields.map(f => {
    let el;
    if (f.options) {
      el = select(f.options, f.value, v => { values[f.key] = f.number ? +v : v; if (f.onchange) f.onchange(v, values, els); });
    } else {
      el = h('input', { type: 'number', value: f.value ?? '', min: f.min, max: f.max, step: f.step || 1,
        oninput: e => { values[f.key] = e.target.value === '' ? null : +e.target.value; } });
    }
    values[f.key] = f.value ?? null;
    els[f.key] = el;
    return h('label', { class: 'field' }, h('span', {}, f.label), el);
  });
  const go = async () => {
    if (!ML.available) return result.replaceChildren(needServer());
    const payload = Object.fromEntries(Object.entries(values).filter(([, v]) => v !== null));
    result.replaceChildren(h('span', { class: 'muted' }, 'Predicting…'));
    const r = await callPredict(model, payload);
    if (!r.ok) {
      const d = r.body && r.body.details ? ' ' + r.body.details.map(x => `${x.field}: ${x.message}`).join('; ') : '';
      return result.replaceChildren(h('div', { class: 'warnbox' }, ((r.body && r.body.error) || `HTTP ${r.code}`) + d));
    }
    const b = r.body, top = Math.max(...Object.values(b.probabilities));
    result.replaceChildren(h('p', {}, h('b', {}, `Prediction: ${b.prediction}`), ` (${(top * 100).toFixed(1)}%)`),
      probBars(b.probabilities), ...(b.warnings || []).map(w => h('p', { class: 'muted' }, '⚠ ' + w)),
      h('p', { class: 'muted' }, `Checked on races the model never saw: ${rep.test.metric} = ${f3(rep.test.score)} ` +
        `(always-guess-the-common-answer baseline: ${f3(rep.baseline.test_score)}).`));
  };
  return h('section', { class: 'card' }, h('header', {}, h('h2', {}, title)), h('p', { class: 'muted' }, blurb),
    h('div', { class: 'form' }, inputs), h('div', { class: 'toolbar' }, h('button', { class: 'primary', onclick: go }, 'Predict')), result);
}

function raceFields(rep) {
  const o = rep.options, ex = rep.example || {}, si = sessionInfo();
  const pick = (list, want) => (list.includes(want) ? want : list[0]);
  const driver = pick(o.driver, S.driver || ex.driver), latest = Math.max(...o.years);
  return [
    { key: 'driver', label: 'Driver', options: o.driver.map(d => [d, d]), value: driver,
      onchange: (v, values, els) => { const t = o.driver_team[v]; if (t) { els.team.value = t; values.team = t; } } },
    { key: 'team', label: 'Team', options: o.team.map(t => [t, t]), value: o.driver_team[driver] || o.team[0] },
    { key: 'circuit', label: 'Circuit', options: o.circuit.map(c => [c, c]), value: pick(o.circuit, si ? si.circuit : ex.circuit) },
    { key: 'grid_position', label: 'Grid position', min: 1, max: 22, value: ex.grid_position || 5 },
    { key: 'year', label: 'Season', options: [...new Set([...o.years, latest + 1])].map(y => [y, y]), value: latest, number: true },
    { key: 'track_temp', label: 'Track temperature (°C)', min: 0, max: 70, step: 0.5, value: o.track_temp },
    { key: 'rain', label: 'Rain at the start', options: [[0, 'dry'], [1, 'rain']], value: 0, number: true }];
}
function pitFields(rep) {
  const o = rep.options, ex = rep.example || {}, si = sessionInfo();
  return [
    { key: 'circuit', label: 'Circuit', options: o.circuit.map(c => [c, c]), value: o.circuit.includes(si && si.circuit) ? si.circuit : o.circuit[0] },
    { key: 'compound', label: 'Tyre compound', options: o.compound.map(c => [c, c]), value: ex.compound || 'MEDIUM' },
    { key: 'lap_number', label: 'Lap just completed', min: 1, max: 100, value: ex.lap_number || 18 },
    { key: 'laps_remaining', label: 'Laps remaining', min: 0, max: 100, value: ex.laps_remaining ?? 35 },
    { key: 'tyre_age', label: 'Tyre age (laps)', min: 0, max: 70, value: ex.tyre_age ?? 18 },
    { key: 'stint_number', label: 'Stint number', min: 1, max: 8, value: ex.stint_number || 1 },
    { key: 'position', label: 'Race position', min: 1, max: 22, value: ex.position || 6 },
    { key: 'track_temp', label: 'Track temperature (°C)', min: 0, max: 70, step: 0.5, value: o.track_temp },
    { key: 'rain', label: 'Raining now', options: [[0, 'dry'], [1, 'rain']], value: 0, number: true },
    { key: 'lap_delta', label: 'Last lap vs own normal pace (s, optional)', step: 0.1, value: null }];
}

async function renderPredict(main) {
  const reps = await Promise.all(['podium', 'stops', 'pit_soon'].map(loadReport));
  main.append(h('h2', {}, 'Prediction'),
    h('p', { class: 'muted' }, 'Each card is a separate scikit-learn Pipeline, saved with joblib and reloaded by the server. ' +
      'The two race cards use only facts known before the start. These are educational estimates, not betting tips.'),
    ...(ML.available ? [] : [needServer()]));
  const grid = h('div', { class: 'grid' });
  grid.append(
    reps[0] ? formCard('podium', reps[0], 'Podium finish', 'Probability that this driver finishes in the top 3.', raceFields(reps[0])) : notTrained('podium'),
    reps[1] ? formCard('stops', reps[1], 'Number of pit stops', 'Which stop count is most likely: 0-1, 2 or 3 or more.', raceFields(reps[1])) : notTrained('stops'),
    reps[2] ? formCard('pit_soon', reps[2], 'Pit within 3 laps', 'Probability of a stop in the next 3 laps, given the situation at the end of a lap.', pitFields(reps[2])) : notTrained('pit_soon'));
  main.append(grid);
}

/* -------------------------------------------------------------- Strategy lab */
async function renderStrategy(main) {
  const rep = await loadReport('degradation');
  main.append(h('h2', {}, 'Strategy lab: predicted tyre degradation'));
  if (!rep) return main.append(notTrained('degradation'));
  const o = rep.options, ex = rep.extra, si = sessionInfo();
  main.append(h('p', { class: 'muted' }, 'Choose how many stops, where each one happens and which tyre goes on. The tyre model ' +
    '(gradient boosting, trained on clean dry laps) predicts how much slower than normal every lap will be.'),
    ...(ML.available ? [] : [needServer()]));
  const laps0 = 57;
  const plan = { circuit: o.circuit.includes(si && si.circuit) ? si.circuit : o.circuit[0], year: ex.default_year,
                 track_temp: ex.default_temp, laps: laps0, pit_loss: 22, ...defaultPlan(2, laps0) };
  const stopsBox = h('div', { class: 'stopsbox' }), errBox = h('div'), summary = h('div'), tableBox = h('div'), warnBox = h('div');
  const cv = h('canvas'), countLabel = h('b', {}, String(plan.stops.length));
  let chart = null, ticket = 0, timer = null;
  const field = (text, el) => h('label', { class: 'field' }, h('span', {}, text), el);
  const num = (key, min, max, step = 1, after) => h('input', { type: 'number', value: plan[key], min, max, step,
    oninput: e => { plan[key] = +e.target.value; if (after) after(); changed(); } });
  const drawStopControls = () => {
    const rows = [];
    plan.compounds.forEach((c, i) => {
      rows.push(h('div', { class: 'stoprow' }, h('b', {}, `Stint ${i + 1}`),
        select(['SOFT', 'MEDIUM', 'HARD'].map(x => [x, x]), c, v => { plan.compounds[i] = v; changed(); })));
      if (i < plan.stops.length) {
        const lab = h('span', { class: 'muted' }, `Stop ${i + 1}: end of lap ${plan.stops[i]}`);
        rows.push(h('div', { class: 'stoprow' }, lab, h('input', { type: 'range', min: 2, max: plan.laps - 2, value: plan.stops[i],
          oninput: e => { plan.stops[i] = +e.target.value; lab.textContent = `Stop ${i + 1}: end of lap ${plan.stops[i]}`; changed(); } })));
      }
    });
    stopsBox.replaceChildren(...rows);
  };
  const setStops = n => { Object.assign(plan, defaultPlan(n, plan.laps)); drawStopControls(); changed(); };
  const controls = h('div', { class: 'form' },
    field('Circuit', select(o.circuit.map(c => [c, c]), plan.circuit, v => { plan.circuit = v; changed(); })),
    field('Season', select([...new Set([...o.years, Math.max(...o.years) + 1])].map(y => [y, y]), plan.year, v => { plan.year = +v; changed(); })),
    field('Track temperature (°C)', num('track_temp', 0, 70, 0.5)),
    field('Race laps', num('laps', 20, 80, 1, () => { Object.assign(plan, defaultPlan(plan.stops.length, plan.laps)); drawStopControls(); })),
    field('Pit-lane time (s)', num('pit_loss', 5, 60, 0.5)),
    field('Number of stops', h('span', { class: 'inline' }, h('input', { type: 'range', min: 1, max: 4, value: plan.stops.length,
      oninput: e => { countLabel.textContent = e.target.value; setStops(+e.target.value); } }), countLabel)));

  function changed() { clearTimeout(timer); timer = setTimeout(run, 250); }
  async function run() {
    const errs = validatePlan(plan, 3, 45);
    errBox.replaceChildren(...errs.map(e => h('div', { class: 'warnbox' }, e)));
    if (errs.length || !ML.available) return;
    const mine = ++ticket;
    const r = await callPredict('degradation', plan);
    if (mine !== ticket) return;                              // a newer request is already on its way
    if (!r.ok) return errBox.replaceChildren(h('div', { class: 'warnbox' }, (r.body && r.body.error) || `HTTP ${r.code}`));
    show(r.body);
  }
  function show(b) {
    if (!chart) return;
    const ds = b.stints.map(s => ({ label: `Stint ${s.stint}: ${s.compound}`, borderColor: COMPOUND[s.compound],
      backgroundColor: COMPOUND[s.compound], borderWidth: 2, pointRadius: 0, parsing: false,
      data: b.laps.filter(l => l.stint === s.stint).map(l => ({ x: l.lap, y: l.delta })) }));
    ds.push({ type: 'scatter', label: 'Pit stop', parsing: false, pointStyle: 'triangle', pointRadius: 8,
      backgroundColor: '#ffffff', borderColor: '#ffffff', data: b.laps.filter(l => l.stop).map(l => ({ x: l.lap, y: l.delta })) });
    chart.data.datasets = ds;
    chart.options.scales.x.max = plan.laps;
    chart.update('none');
    const stat = (k, v) => h('div', { class: 'stat' }, h('span', { class: 'muted' }, k), h('b', {}, v));
    summary.replaceChildren(h('div', { class: 'statgrid' }, stat('Predicted race time', fmtRace(b.total_time)),
      stat('Stops', String(b.stops)), stat('Circuit base lap', fmtLap(b.base_lap)),
      stat('Pit-lane time included', `${(b.stops * plan.pit_loss).toFixed(1)} s`),
      stat('Typical model error', `±${f3(rep.test.metrics.mae)} s per lap`)));
    tableBox.replaceChildren(
      tableEl([col('stint', 'Stint'), col('compound', 'Compound'), col('from_lap', 'From lap'), col('to_lap', 'To lap'),
        col('laps', 'Laps'), col('time', 'Predicted time', 's')], b.stints),
      h('details', {}, h('summary', {}, 'Lap by lap'),
        tableEl([col('lap', 'Lap'), col('stint', 'Stint'), col('compound', 'Compound'), col('tyre_age', 'Tyre age'),
          col('delta', 'Time lost vs normal pace', 's'), col('lap_time', 'Predicted lap time', 's')], b.laps)));
    warnBox.replaceChildren(...(b.warnings || []).map(w => h('p', { class: 'muted' }, '⚠ ' + w)));
  }
  const cfg = { type: 'line', data: { datasets: [] }, options: { responsive: true, maintainAspectRatio: false, animation: false,
    parsing: false, interaction: { mode: 'nearest', intersect: false },
    scales: { x: { type: 'linear', min: 1, title: { display: true, text: 'Lap' } },
              y: { title: { display: true, text: 'Predicted time lost vs normal pace (s)' } } },
    plugins: { legend: { labels: { boxWidth: 10 } } } } };
  drawQueue.push(() => { chart = new Chart(cv, cfg); S.charts.push(chart); });
  drawStopControls();
  main.append(h('section', { class: 'card wide' }, controls, h('h3', {}, 'Your stops'), stopsBox, errBox),
    h('section', { class: 'card wide' }, h('div', { class: 'chartbox big' }, cv), summary, warnBox, tableBox));
  setTimeout(run, 0);
}

/* -------------------------------------------------------------- Model report */
function confusionTable(cm) {
  const max = Math.max(1, ...cm.matrix.flat());
  return h('table', { class: 'cm' },
    h('thead', {}, h('tr', {}, h('th', {}, 'actual ↓  predicted →'), cm.labels.map(l => h('th', {}, l)))),
    h('tbody', {}, cm.matrix.map((row, i) => h('tr', {}, h('th', {}, cm.labels[i]), row.map((v, j) =>
      h('td', { style: `background:rgba(${i === j ? '57,181,74' : '225,6,0'},${(0.15 + 0.7 * v / max).toFixed(2)})` }, v))))));
}

async function renderModels(main) {
  const name = ML_NAMES.includes(S.mlModel) ? S.mlModel : 'podium';
  main.append(h('h2', {}, 'Model report'),
    h('p', { class: 'muted' }, 'Written by train.py for each model: the problem, the split, the baseline, the Pipeline, the cross-validated search, ' +
      'the single test evaluation and the saved model. This tab needs no server.'),
    h('div', { class: 'toolbar' }, ML_NAMES.map(n => h('button', { class: n === name ? 'primary' : '',
      onclick: () => { S.mlModel = n; render(); } }, MODEL_TITLES[n]))));
  const r = await loadReport(name);
  if (!r) return main.append(notTrained(name));
  const cls = r.task === 'classification', se = r.search, sp = r.split, te = r.test, mt = se.higher_is_better ? '' : ' (lower is better)';

  // 1. problem and data
  const balCfg = cls ? { type: 'bar', data: { labels: r.data.balance.classes, datasets: [{ label: 'rows', data: r.data.balance.counts,
      backgroundColor: ['#4cc9f0', '#e10600', '#ffd12e', '#39b54a'] }] }, options: { responsive: true, maintainAspectRatio: false,
      animation: false, plugins: { legend: { display: false } } } } : null;
  main.append(section('1. Problem and data',
    kv([['Question', r.question], ['Target', `${r.target}`], ['Task type', r.task], ['Rows', `${r.data.rows} (${r.data.races} races, seasons ${r.data.years.join(', ')})`],
        ['Numeric features', r.data.features.num.join(', ')], ['Categorical features', r.data.features.cat.join(', ')],
        ['Class balance', cls ? r.data.balance.classes.map((c, i) => `${c}: ${r.data.balance.counts[i]} (${(100 * r.data.balance.shares[i]).toFixed(1)}%)`).join('   ')
          : `target mean ${f3(r.data.target_summary.mean)} s, std ${f3(r.data.target_summary.std)} s (regression: no classes)`]]),
    cls ? chartBox(balCfg) : null));

  // 2. split
  main.append(section('2. Test set split off FIRST',
    kv([['Method', sp.method], ['test_size', sp.test_size], ['random_state', sp.random_state], ['stratify', sp.stratify ? 'yes: class shares kept equal in train and test' : 'no (not possible for a regression target)'],
        ['Kept together by', sp.grouped_by || 'rows are independent'], ['Train / test rows', `${sp.train_rows} / ${sp.test_rows}`],
        ['Train / test races', `${sp.train_races} / ${sp.test_races}`],
        ...(cls ? [['Train shares', sp.train_balance.classes.map((c, i) => `${c} ${(100 * sp.train_balance.shares[i]).toFixed(1)}%`).join(', ')],
                   ['Test shares', sp.test_balance.classes.map((c, i) => `${c} ${(100 * sp.test_balance.shares[i]).toFixed(1)}%`).join(', ')]] : [])]),
    h('p', { class: 'muted' }, 'Why first: anything learned before the split (a mean, a scaling, a chosen setting) could carry information about ' +
      'the test rows into training. The same seed gives the same split every time.')));

  // 3. baseline
  main.append(section('3. Baseline to beat',
    kv([['Baseline', r.baseline.strategy], [`CV ${r.baseline.metric}${mt}`, f3(r.baseline.cv_score)],
        ...(cls ? [['Baseline test accuracy', f3(r.baseline.test_metrics.accuracy)]] : [])]),
    h('p', { class: 'muted' }, cls ? 'A model that always gives the common answer already scores a high accuracy on an imbalanced target, ' +
      'which is why the search uses a different metric.' : 'A model has to beat simply predicting the training average.')));

  // 4. pipeline
  main.append(section('4. The Pipeline (preprocessing inside it)',
    h('ol', {}, r.pipeline.steps.map(s => h('li', {}, h('b', {}, s.name), ': ', s.type,
      s.branches ? h('ul', {}, s.branches.map(b => h('li', {}, `${b.name} on [${b.columns.join(', ')}]: ${b.steps.join(' → ')}`))) : null))),
    h('p', {}, h('b', {}, 'Why this prevents leakage: '), r.pipeline.leakage_note)));

  // 5. search
  main.append(section('5. Cross-validated search',
    kv([['Search', se.type], ['Parameter grid (step__param)', Object.entries(se.param_grid).map(([k, v]) => `${k} = [${v.map(x => (x === null ? 'None' : x)).join(', ')}]`).join('   ')],
        ['Candidates × folds', `${se.n_candidates} × ${se.folds} = ${se.total_fits} fits (+ ${se.refit_fits} final refit on all training data)`],
        ['Cross-validation', se.cv], ['Scoring', se.scoring + mt],
        ['Best parameters', JSON.stringify(se.best_params)], ['Best CV score', `${f3(se.best_cv_score)} ± ${f3(se.best_cv_std)}`]]),
    h('h3', {}, 'All candidates'),
    tableEl([col('rank', 'Rank'), col('params', 'Parameters'), col('mean', 'Mean CV score'), col('std', 'Std')],
      se.results.map(x => ({ rank: x.rank, params: JSON.stringify(x.params), mean: x.mean, std: x.std })))));

  // 6. test evaluation
  const keys = [...new Set([...Object.keys(te.metrics), ...Object.keys(te.baseline_metrics)])];
  const evid = cls ? confusionTable(te.confusion) : h('div', { class: 'grid' },
    chartBox({ type: 'bar', data: { labels: te.residuals.hist_edges.slice(0, -1).map(x => x.toFixed(2)),
      datasets: [{ label: 'laps', data: te.residuals.hist_counts, backgroundColor: '#4cc9f0' }] },
      options: { responsive: true, maintainAspectRatio: false, animation: false, plugins: { legend: { display: false },
        title: { display: true, text: 'Residuals (actual − predicted, s)' } } } }),
    chartBox({ type: 'scatter', data: { datasets: [{ label: 'test laps', data: te.scatter.actual.map((a, i) => ({ x: a, y: te.scatter.predicted[i] })),
      backgroundColor: '#e10600', pointRadius: 2 }] }, options: { responsive: true, maintainAspectRatio: false, animation: false,
      plugins: { legend: { display: false }, title: { display: true, text: 'Predicted vs actual (s)' } },
      scales: { x: { title: { display: true, text: 'actual' } }, y: { title: { display: true, text: 'predicted' } } } } }));
  main.append(section('6. Held-out test evaluation (used once)',
    kv([['Test set touched', `${te.touched} time(s), first at ${te.first_touched_at}`], ['Metric', te.metric + mt],
        ['CV score → test score', `${f3(te.gap.cv)} → ${f3(te.gap.test)} (difference ${te.gap.difference >= 0 ? '+' : ''}${f3(te.gap.difference)})`]]),
    h('p', {}, h('b', {}, 'Reading the gap: '), te.gap.reading),
    tableEl([col('metric', 'Metric'), col('model', 'Model'), col('baseline', 'Baseline')],
      keys.map(k => ({ metric: k, model: te.metrics[k] ?? null, baseline: te.baseline_metrics[k] ?? null }))),
    h('h3', {}, cls ? 'Confusion matrix' : 'Residuals'), evid));

  // 7. saved model
  main.append(section('7. Saved model, seeds and versions',
    kv([['Pipeline file', r.saved.model_file], ['Metadata', r.saved.meta_file], ['Reload and predict a row', r.saved.reload],
        ['Trained at', r.trained_at], ['random_state', `${r.seeds.random_state} (${r.seeds.used_in.join(', ')})`],
        ['Library versions', Object.entries(r.versions).map(([k, v]) => `${k} ${v}`).join(', ')]]),
    r.top_features.length ? h('h3', {}, 'Largest model weights') : null,
    r.top_features.length ? tableEl([col('feature', 'Feature'), col('weight', 'Weight')], r.top_features) : null,
    h('p', { class: 'muted' }, 'requirements.txt pins these versions (python pipeline/train.py --freeze): a .joblib file is only guaranteed to load with the same scikit-learn.')));
}


/* ===================================================== selectors, tabs and start-up */
function renderBar() {
  const sel = $('#selectors'), idx = S.index;
  const races = S.year ? sessionsOf(S.year) : [];
  const drivers = (sessionInfo() || { drivers: [] }).drivers;
  sel.replaceChildren(
    select([['', 'Year…'], ...idx.years.map(y => [y, y])], S.year, v => {
      S.year = v ? +v : null; S.key = null; S.driver = null;
      if (S.year && ['race', 'driver', 'track'].includes(S.tab)) S.key = sessionsOf(S.year).at(-1)?.session_key ?? null;
      render();
    }),
    select([['', 'Grand Prix…'], ...races.map(s => [s.session_key, s.name])], S.key, v => {
      S.key = v ? +v : null;
      if (S.key && !(sessionInfo().drivers.some(d => d.code === S.driver))) S.driver = null;   // driver not in this race
      render();
    }),
    select([['', 'Driver…'], ...drivers.map(d => [d.code, `${d.code} · ${d.name}`])], S.driver, v => { S.driver = v || null; if (S.driver && ['race'].includes(S.tab)) S.tab = 'driver'; render(); }));
  $('#tabs').replaceChildren(...TABS.map(([id, label]) =>
    h('button', { class: S.tab === id ? 'on' : '', onclick: () => { S.tab = id; render(); } }, label)));
}

async function render() {
  S.charts.forEach(c => c.destroy()); S.charts = [];
  S.timers.forEach(clearInterval); S.timers = []; S.trackState = null; S.marker = null; drawQueue.length = 0;
  if (S.tab === 'driver' && S.driver && !S.key && S.year) S.key = sessionsOf(S.year).at(-1)?.session_key ?? null;
  writeHash(); renderBar();
  const main = $('#main');
  main.replaceChildren(h('p', { class: 'muted' }, 'Loading…'));
  const fresh = h('div');
  try {
    await renderTab(fresh);
    main.replaceChildren(fresh);
    flushDraws();
  } catch (e) {
    console.error(e);
    main.replaceChildren(h('div', { class: 'empty' }, `Could not load this view: ${e.message}. `,
      h('button', { onclick: render }, 'Retry')));
  }
}

/* ================================================================ 7. REFRESH BUTTON */
/* The Refresh button needs server.py (python pipeline/server.py). On a static host (plain Vercel)
 * /api/status does not exist, so the button is hidden and the site stays read-only. */
const R = { available: false, status: null, timer: null, note: '' };

async function api(path, opts = {}) {
  const r = await fetch('api/' + path, { cache: 'no-store', ...opts });
  let body = null;
  try { body = await r.json(); } catch (e) { /* not JSON (static host) */ }
  return { ok: r.ok, code: r.status, body };
}
async function probeRefresh() {
  try {
    const r = await api('status');
    R.available = r.ok && !!r.body && 'state' in r.body;
    R.status = r.body;
  } catch (e) { R.available = false; }
  if (R.available && R.status.state === 'running') pollRefresh();
  drawRefresh();
}
function drawRefresh() {
  const box = $('#refresh');
  if (!box) return;
  if (!R.available) { box.replaceChildren(h('span', { class: 'muted', title: 'Run python pipeline/server.py to enable refreshing' }, 'read-only')); return; }
  const st = R.status || {}, running = st.state === 'running', res = st.last_result;
  let text = R.note;
  if (running) text = `${st.message}${st.total ? ` (${st.done}/${st.total})` : ''}`;
  else if (st.state === 'error') text = `Refresh failed: ${st.error}`;
  else if (st.state === 'done' && res) {
    text = res.new.length ? `Loaded ${res.new.length} new race(s): ${res.new.join(', ')}.` : 'No new races.';
    if (res.remaining) text += ` ${res.remaining} more waiting: click Refresh again.`;
    if (res.waiting.length) text += ` Not published yet: ${res.waiting.join(', ')}.`;
    if (res.errors.length) text += ` Problems: ${res.errors.join('; ')}.`;
    if (res.blocked) text += ` ⚠ ${res.blocked}`;
    if (res.results_backfilled) text += ` Fetched the grid and official results of ${res.results_backfilled} race(s).`;
  }
  const updated = S.index ? `Data updated ${new Date(S.index.generated).toLocaleString()}` : 'No data yet';
  box.replaceChildren(
    h('button', { class: 'primary', disabled: running ? 'disabled' : null, onclick: startRefresh }, running ? '⟳ Refreshing…' : '⟳ Refresh data'),
    h('span', { class: 'muted' }, text || updated));
}
async function startRefresh() {
  const headers = {};
  if (R.status && R.status.requires_key) {
    const key = sessionStorage.getItem('f1key') || prompt('Refresh key:');
    if (!key) return;
    headers['X-Refresh-Key'] = key; sessionStorage.setItem('f1key', key);
  }
  const r = await api('refresh', { method: 'POST', headers });
  if (r.code === 401) sessionStorage.removeItem('f1key');
  if (r.code === 202 || r.code === 409) { R.note = ''; R.status = { ...R.status, state: 'running', message: 'Starting…', done: 0, total: 0 }; pollRefresh(); }
  else R.note = (r.body && r.body.error) || `Refresh failed (HTTP ${r.code})`;
  drawRefresh();
}
function pollRefresh() {
  clearInterval(R.timer);
  R.timer = setInterval(async () => {
    try { const r = await api('status'); if (r.ok) R.status = r.body; } catch (e) { return; }
    drawRefresh();
    if (R.status.state !== 'running') {
      clearInterval(R.timer);
      if (R.status.state === 'done') await reloadData();       // new files exist now: reload them
    }
  }, 1500);
}
async function reloadData() {
  cache.clear();
  try { await enter(); } catch (e) { /* keep the old view; the status line explains */ }
  drawRefresh();
}

/* ============================================================== start-up */
let listening = false;
/** Read the URL, then fill in sensible defaults: latest year, and its latest race. */
function applyUrlState() {
  readHash();
  if (!S.year || !S.index.years.includes(S.year)) S.year = S.index.years[S.index.years.length - 1] || null;
  if (S.year && !sessionsOf(S.year).some(s => s.session_key === S.key)) S.key = sessionsOf(S.year).at(-1)?.session_key ?? null;
}
/** (Re)load index.json and draw the page. Throws when there is no usable data. */
async function enter() {
  S.index = await load('index.json');
  if (S.index.schema_version !== 3) throw new Error('data files are from a different version - run the pipeline again');
  indexTeamColours();
  applyUrlState();
  if (!listening) { window.addEventListener('hashchange', () => { applyUrlState(); render(); }); listening = true; }
  render();
  drawRefresh();
}
async function start() {
  await probeRefresh();
  await probeML();
  try { await enter(); }
  catch (e) {
    $('#main').replaceChildren(h('div', { class: 'empty' }, `No data found (${e.message}). `,
      R.available ? 'Click “Refresh data” above to download the latest races (a few at a time).'
        : ['Run ', h('code', {}, 'python pipeline/demo.py'), ' for sample data or ', h('code', {}, 'python pipeline/run.py'),
           ' for real data, then serve with ', h('code', {}, 'python pipeline/server.py'), '.']));
  }
}
start();
}   // end of browser-only section
