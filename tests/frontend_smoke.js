// Frontend smoke test: runs the REAL dashboard code (public/app.js) in jsdom against the REAL server.
// Chart.js and the canvas are stubbed (no pixels are drawn), so it checks the logic and the DOM, not the look.
//
//   npm install jsdom                      (once, in the project folder)
//   python pipeline/demo.py                (sample data + trained models)
//   python pipeline/server.py              (leave running, then in another terminal:)
//   node tests/frontend_smoke.js 8000
const { JSDOM, VirtualConsole } = require('jsdom');
const fs = require('fs');
const path = require('path');
const PORT = process.argv[2] || '8000', BASE = `http://127.0.0.1:${PORT}/`;
const errors = [];
const vc = new VirtualConsole();
vc.on('jsdomError', e => errors.push('jsdomError: ' + e.message));
vc.on('error', (...a) => errors.push('console.error: ' + a.join(' ')));
(async () => {
  const dom = new JSDOM(fs.readFileSync(path.join(__dirname, '../public/index.html'), 'utf8').replace(/<script[^>]*><\/script>/g, ''),
    { url: BASE, runScripts: 'outside-only', pretendToBeVisual: true, virtualConsole: vc });
  const w = dom.window;
  w.fetch = (u, o) => fetch(new URL(u, BASE).href, o);
  w.HTMLCanvasElement.prototype.getContext = () => new Proxy({}, { get: () => () => {} });
  const charts = [];
  w.Chart = class { constructor(cv, cfg) { this.config = cfg; this.data = cfg.data; this.options = cfg.options; charts.push(this); }
    update() {} destroy() {} draw() {} static register() {} };
  w.Chart.defaults = {};
  w.sessionStorage; w.prompt = () => 'x';
  w.eval(fs.readFileSync(path.join(__dirname, '../public/app.js'), 'utf8'));
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const main = () => w.document.querySelector('#main');
  const settle = async (pred, label, ms = 8000) => { const t0 = Date.now(); while (Date.now() - t0 < ms) { if (pred()) return; await sleep(100); } throw new Error('timeout: ' + label + '\n' + main().textContent.slice(0, 300)); };
  const go = async (tab, extra = '') => { w.location.hash = `tab=${tab}${extra}`; await sleep(50); };
  const check = (cond, msg) => { if (!cond) throw new Error('FAIL: ' + msg); console.log('ok  ' + msg); };
  await settle(() => w.document.querySelectorAll('#tabs button').length >= 7, 'tabs');
  check([...w.document.querySelectorAll('#tabs button')].map(b => b.textContent).join('|') === 'Race|Driver|Track map|Prediction|Strategy lab|Model report|Data quality', 'seven tabs in order');
  check(w.document.querySelector('#refresh button'), 'refresh button present (server has /api/status)');

  await settle(() => main().textContent.includes('Race result'), 'race tab');
  check(!main().textContent.includes('Could not load'), 'Race tab renders');
  for (const tab of ['driver', 'track', 'quality']) { await go(tab, tab === 'driver' ? '&d=AAA' : ''); await settle(() => main().textContent.length > 200, tab); check(!main().textContent.includes('Could not load'), `${tab} tab renders`); }

  // ---- Prediction tab
  await go('predict'); await settle(() => w.document.querySelectorAll('#main .card').length >= 3, 'predict cards');
  const cards = [...w.document.querySelectorAll('#main .card')];
  check(cards.length === 3 && cards.every(c => c.querySelector('button.primary')), 'three prediction cards with a Predict button');
  for (const [i, name] of ['Podium', 'stops', 'Pit'].entries()) {
    cards[i].querySelector('button.primary').click();
    await settle(() => cards[i].querySelector('.result').textContent.includes('Prediction:'), `prediction ${i}`);
    check(cards[i].querySelector('.result .bar'), `card ${i} shows probability bars`);
  }
  // wrong input is refused by the server and shown
  const grid = cards[0].querySelectorAll('input[type=number]')[0]; grid.value = '99'; grid.dispatchEvent(new w.Event('input'));
  cards[0].querySelector('button.primary').click();
  await settle(() => cards[0].querySelector('.result').textContent.includes('grid_position'), 'validation message');
  check(true, 'impossible grid position shows the server validation message');

  // ---- Strategy lab
  await go('strategy'); await settle(() => main().textContent.includes('Predicted race time'), 'strategy result', 15000);
  check(main().querySelectorAll('.stoprow').length === 5, 'two stops -> 3 compound pickers + 2 stop sliders');
  const before = main().querySelector('.statgrid').textContent;
  const slider = main().querySelector('.form input[type=range]'); slider.value = '3'; slider.dispatchEvent(new w.Event('input'));
  await settle(() => main().querySelectorAll('.stoprow').length === 7, 'stop controls re-drawn');
  await settle(() => main().querySelector('.statgrid').textContent !== before, 'new prediction after changing the number of stops', 15000);
  check(main().textContent.includes('Stops3') || main().querySelector('.statgrid').textContent.includes('3'), 'three stops predicted');
  const lastChart = charts[charts.length - 1];
  check(lastChart.data.datasets.length === 5, 'chart has 4 stint lines + the pit-stop markers');
  const lapSlider = main().querySelectorAll('.stoprow input[type=range]')[0]; lapSlider.value = '2'; lapSlider.dispatchEvent(new w.Event('input'));
  await settle(() => main().textContent.includes('minimum is 3'), 'client-side validation');
  check(true, 'a too-short stint is flagged in the browser before any request');

  // ---- Model report, all four models
  for (const [i, label] of ['Podium', 'Pit stops', 'Pit soon', 'Tyre degradation'].entries()) {
    await go('models'); await settle(() => main().querySelectorAll('.toolbar button').length === 4, 'model buttons');
    [...main().querySelectorAll('.toolbar button')].find(b => b.textContent === label).click();
    await settle(() => main().textContent.includes('7. Saved model'), `report ${label}`);
    const t = main().textContent;
    check(['1. Problem', '2. Test set split off FIRST', '3. Baseline', '4. The Pipeline', '5. Cross-validated search', '6. Held-out', '7. Saved'].every(x => t.includes(x)), `${label}: all 7 report sections`);
    check(/candidates × folds[^]*fits/.test(t) || t.includes('fits'), `${label}: fits arithmetic shown`);
    check(i === 3 ? t.includes('Residuals') : main().querySelector('table.cm'), `${label}: ${i === 3 ? 'residuals' : 'confusion matrix'} shown`);
  }
  check(errors.length === 0, 'no script errors: ' + errors.join(' | '));
  console.log('\nFRONTEND SMOKE TEST PASSED'); process.exit(0);
})().catch(e => { console.error(e.message); console.error(errors.join('\n')); process.exit(1); });
