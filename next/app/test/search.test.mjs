import test from 'node:test';
import assert from 'node:assert/strict';
import { normalize, parseQuery, prepare, search, sublabel } from '../search-core.js';
import { places } from '../stubs/manifest.js';

const rows = prepare({ v: 1, rows: [
  ...places.rows,
  ['a', 'Dallas Fort Worth International Airport', 'KDFW', 'TX', 32.8968, -97.038, 3, 1],
  ['a', 'Ontario International Airport', 'KONT', 'CA', 34.056, -117.601, 3],
  ['p', 'Ontario', '', 'CA', 34.0633, -117.6509, 175265],
  ['p', 'Ontario', '', 'OR', 44.0266, -116.9629, 11645],
  ['p', 'Columbus', '', 'GA', 32.4610, -84.9877, 206922],
  ['a', 'John Glenn Columbus International Airport', 'KCMH', 'OH', 39.998, -82.8919, 3],
  ['a', 'Montréal Field', 'MTL1', 'VT', 44.9, -72.9, 1],
  ['c', 'Boston, MA', 'boston_ma', 'sectional', 42.5, -70.5, [-72, 41, -69, 44]]
] });
const first = text => search(rows, text).results[0];
const names = text => search(rows, text).results.map(r => `${r.name}|${r.region}`);

test('normalising strips case, accents and punctuation', () => {
  assert.equal(normalize('  Montréal–Field, VT '), 'montreal field vt');
  assert.equal(normalize(null), '');
});

test('an ident is matched exactly, with or without the K, before anything else', () => {
  assert.equal(first('KADS').name, 'Addison Airport');
  assert.equal(first('kads').name, 'Addison Airport');
  assert.equal(first('ads').name, 'Addison Airport');
  assert.equal(first('52F').name, 'Sanford Field');
  assert.equal(first('dfw').ident, 'KDFW');
  // An ident prefix still finds the airport.
  assert.equal(first('kft').ident, 'KFTW');
});

test('names: exact, prefix, word prefix, substring, in that order', () => {
  // Exact place name beats the airport that merely contains the word.
  assert.deepEqual(names('columbus').slice(0, 3), ['Columbus|OH', 'Columbus|GA', 'John Glenn Columbus International Airport|OH']);
  assert.equal(first('Meacham').ident, 'KFTW');
  assert.equal(first('fort w').name, 'Fort Worth');
  // Fort/Ft, Saint/St and Mount/Mt are one spelling, in the name and in the query; the code FTW is not "fort w".
  assert.equal(first('ft worth').name, 'Fort Worth'); assert.equal(first('ft. worth').name, 'Fort Worth');
  assert.equal(prepare({ v: 1, rows: [['p', 'St. Louis', '', 'MO', 38.63, -90.2, 280000]] })[0].n, 'st louis');
  assert.equal(search(prepare({ v: 1, rows: [['p', 'St. Louis', '', 'MO', 38.63, -90.2, 280000]] }), 'Saint Louis').results.length, 1);
  assert.equal(first('montreal').name, 'Montréal Field');
  assert.equal(first('sanford').name, 'Sanford');
  assert.deepEqual(search(rows, 'zzzz').results, []);
  assert.deepEqual(search(rows, '   ').results, []);
});

test('ties: large airport, places by population, medium airport, chart location, the rest', () => {
  // Both Ontarios match exactly; the larger comes first. The airport is a prefix match, so it follows.
  assert.deepEqual(names('ontario'), ['Ontario|CA', 'Ontario|OR', 'Ontario International Airport|CA']);
  assert.equal(first('boston').kind, 'c');
  // A town comes before the sheet named after it.
  assert.deepEqual(search(prepare({ v: 1, rows: [['c', 'Chicago', 'chicago', 'sectional', 42, -88, [-93, 40, -85, 44], '2003–2026'], ['p', 'Chicago', '', 'IL', 41.85, -87.65, 0]] }), 'chicago').results.map(r => r.kind), ['p', 'c']);
  assert.deepEqual(names('dal').slice(0, 3), ['Dallas Fort Worth International Airport|TX', 'Dallas|TX', 'Dalhart|TX']);
});

test('a trailing year or decade is a date hint, not part of the name', () => {
  assert.deepEqual(parseQuery('boston 1958'), { q: 'boston', hint: '1958-07-01', coords: null });
  assert.deepEqual(parseQuery('kdfw 1940s'), { q: 'kdfw', hint: '1945-01-01', coords: null });
  assert.deepEqual(parseQuery('1958'), { q: '1958', hint: null, coords: null });
  assert.equal(parseQuery('route 66').hint, null);
  const dated = search(rows, 'Dallas 1958'); assert.equal(dated.hint, '1958-07-01'); assert.equal(dated.results[0].name, 'Dallas');
});

test('a typed latitude, longitude pair is a result of its own', () => {
  const { results } = search(rows, '32.7767, -96.797');
  assert.equal(results.length, 1); assert.equal(results[0].kind, 'x'); assert.equal(results[0].lat, 32.7767); assert.equal(results[0].lng, -96.797);
  assert.equal(sublabel(results[0]), 'Coordinates');
  assert.equal(parseQuery('95, 200').coords, null);
});

test('the sublabel tells like-named results apart; a limit is honoured', () => {
  assert.equal(sublabel(first('kads')), 'KADS · TX'); assert.equal(sublabel(first('fort w')), 'TX'); assert.equal(sublabel(first('boston')), 'Sectional chart');
  assert.equal(sublabel(prepare({ v: 1, rows: [['c', 'Chicago, IL', 'chicago_il', 'sectional', 42, -88, [-93, 40, -85, 44], '1930–1970']] })[0]), 'Sectional chart, 1930–1970');
  assert.equal(search(rows, 'a', 3).results.length, 3);
  assert.throws(() => prepare({ v: 2, rows: [] }), /Unsupported/);
});

test('a date hint in a hole opens the nearer frame', async () => {
  const { nearestFrame } = await import('../search-core.js');
  const frames = ['1950-01-01', '1960-01-01', '1970-01-01', '1981-06-01'];
  assert.equal(nearestFrame(frames, '1975-01-01'), '1970-01-01'); assert.equal(nearestFrame(frames, '1976-07-01'), '1981-06-01');
  assert.equal(nearestFrame(frames, '1940-01-01'), '1950-01-01'); assert.equal(nearestFrame(frames, '1990-01-01'), '1981-06-01');
  assert.equal(nearestFrame(frames, '1960-01-01'), '1960-01-01'); assert.equal(nearestFrame([], '1960-01-01'), '1960-01-01');
});
