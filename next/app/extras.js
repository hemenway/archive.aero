// Features installed on idle, after the cards: a second lazy chunk, so nothing
// here costs the first paint or the cards a byte. install.js loads it and
// passes the same context plus the card objects.
import { installWelcome } from './welcome.js';
import { installSearch } from './search.js';

export function installExtras(ctx) {
  // One feature failing must not take the others with it.
  for (const install of [installWelcome, installSearch]) {
    try { install(ctx); } catch (error) { console.warn('Viewer extra failed to start', error); }
  }
  document.body.dataset.extrasReady = 'true';
}
