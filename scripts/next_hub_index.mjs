#!/usr/bin/env node
// Writes the hub index (next/pages/hub-index.mjs) from a built chart index folder:
//
//   node scripts/next_hub_index.mjs --charts ~/archive-next-build/prod/next/charts.<hash> --out <FILE> [--timeline timeline_data.json]
//
// The file is passed to the site build (`node next/build.mjs ... --hub-index <FILE>`), which publishes it as a
// hashed static asset; /sectionals/ is rendered from it. --timeline adds each location's chart area (`groups`)
// and the editions known to be missing (`missing_eds`); without it the page lists locations alphabetically by
// type. Nothing of the timeline file is printed, and only those two derived fields reach the output.
import { readFile, readdir, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { buildHubIndex } from '../next/pages/hub-index.mjs';

const args = process.argv.slice(2);
const value = flag => { const i = args.indexOf(flag); if (i < 0) return null; if (!args[i + 1] || args[i + 1].startsWith('--')) throw new Error(`${flag} needs a value`); return args[i + 1]; };
const home = p => p.startsWith('~/') ? path.join(process.env.HOME || '', p.slice(2)) : p;
const chartsDir = value('--charts'), out = value('--out'), timelineFile = value('--timeline');
if (!chartsDir || !out) { console.error('usage: next_hub_index.mjs --charts DIR --out FILE [--timeline FILE]'); process.exit(2); }

// index.json is reserved for a list a later data release may put in this folder; it is not a location.
const names = (await readdir(home(chartsDir))).filter(name => name.endsWith('.json') && name !== 'index.json').sort();
if (!names.length) throw new Error(`${chartsDir} holds no chart index records`);
const records = [];
for (const name of names) {
  const record = JSON.parse(await readFile(path.join(home(chartsDir), name), 'utf8'));
  if (record.slug !== name.slice(0, -5)) throw new Error(`${name}: the record's slug is ${record.slug}`);
  records.push(record);
}
let groups = null, missing = null;
if (timelineFile) {
  const timeline = JSON.parse(await readFile(home(timelineFile), 'utf8'));
  if (!Array.isArray(timeline.groups) || !timeline.locations) throw new Error(`${timelineFile} has no groups or locations`);
  groups = timeline.groups;
  missing = Object.fromEntries(Object.entries(timeline.locations).map(([name, location]) => [name, location.missing_eds || []]));
}
const index = buildHubIndex(records, { groups, missing });
await writeFile(home(out), JSON.stringify(index) + '\n');
const count = (type) => index.rows.filter(r => r.type === type).length;
console.log(`Hub index: ${index.rows.length} locations (${count('sectional')} sectional, ${count('tac')} TAC, ${count('wac')} WAC), ${index.rows.reduce((n, r) => n + r.tiled, 0)} tiled of ${index.rows.reduce((n, r) => n + r.total, 0)} editions, ${index.rows.filter(r => r.group).length} with a chart area, ${index.rows.filter(r => r.missing).length} with missing editions -> ${out}`);
