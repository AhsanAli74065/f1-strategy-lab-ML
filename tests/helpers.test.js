// Node test for the pure helpers in public/app.js:  node tests/helpers.test.js
// (The browser-only part of app.js is skipped under Node.)
const assert = require('assert'), fs = require('fs');
const { fmtLap, fmtVal, groupBy, toCSV, rate, makeCurves, curveAt, simulate } = require('../public/app.js');

assert.strictEqual(fmtLap(92.456), '1:32.456');
assert.strictEqual(fmtLap(null), '–');
assert.strictEqual(fmtVal(92.4561, 'lap_time'), '1:32.456');
assert.strictEqual(fmtVal(0.12345, 'delta'), '0.123');
assert.strictEqual(rate(5, 100), '5.0%');
assert.strictEqual(rate(0, 0), '–');
assert.deepStrictEqual([...groupBy([{a:1},{a:2},{a:1}], 'a').keys()], [1, 2]);
assert.strictEqual(toCSV([{key:'a',label:'A',unit:'s'}], [{a:'x,"y"'}]), 'A (s)\n"x,""y"""');

// strategy plans: the same rules the server enforces
const { defaultPlan, validatePlan, fmtRace } = require('../public/app.js');
const p2 = { laps: 57, ...defaultPlan(2, 57) };
assert.deepStrictEqual(p2.stops, [19, 38]);
assert.deepStrictEqual(p2.compounds, ['MEDIUM', 'HARD', 'SOFT']);
assert.deepStrictEqual(validatePlan(p2), []);
assert.ok(validatePlan({ ...p2, stops: [30, 20] })[0].includes('minimum'));          // stops out of order
assert.ok(validatePlan({ ...p2, stops: [2, 38] }).some(e => e.includes('Stint 1')));  // 2-lap stint
assert.ok(validatePlan({ ...p2, compounds: ['SOFT', 'SOFT', 'SOFT'] }).some(e => e.includes('two different')));
assert.ok(validatePlan({ laps: 80, stops: [60], compounds: ['SOFT', 'HARD'] }).some(e => e.includes('only knows')));
assert.strictEqual(fmtRace(5025.678), '1:23:45.678');
console.log('helpers OK');
