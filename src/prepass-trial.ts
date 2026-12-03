// Whether the leaves' depth prepass pays (src/nanite-lib/gpu/prepass.ts) depends on the GPU: its switch by leaf density was
// set on the dev GPU, and the AMD reference PC's iGPU saved 6.4 ms of 46 with it on where the switch said off (1080p,
// `amdground`). So auto quality times it both ways on the device: once settled, it flips the prepass for a few seconds and
// keeps the faster, moving the density it switches at so this density lands on that side. Again when the density has moved
// by a third since the last trial, at most every 20 s. `?prepasstrial=0` off; a forced `?leafpre=` has none.
import type { LeafPrepass } from './nanite-lib/gpu/prepass.ts';
import type { AutoQuality } from './hud.ts';

const ENABLED = new URLSearchParams(location.search).get('prepasstrial') !== '0';
const BEFORE_MS = 1500, STEADY_MS = 1000, SETTLE_MS = 1000, AFTER_MS = 1500, EVERY_MS = 20000, KEEP = 0.93;

export function createPrepassTrial(auto: AutoQuality, prepass: LeafPrepass, zoomed: () => boolean, log: (text: string) => void, quality: () => string = () => '') {
  const samples: [number, number][] = []; // (time, eased GPU ms)
  let trial: { at: number; before: number; was: boolean; density: number; quality: string } | null = null;
  let next = performance.now() + 6000, lastDensity = 0;
  // (the quality and since when: a trial's "before" and density need it unchanged over BEFORE_MS + STEADY_MS. The AMD PC's lite
  // start began one 1-3 s after the step: "64.1 -> 9.2 ms" from full-detail frames, density 1.04 from a read-back of before it
  // (0.07 at the lite tier), switch at 0.93: the prepass off at the lite tiers for good, +1.2..2 ms)
  let seen = '', seenAt = 0;
  const mean = (from: number, to: number): number => {
    const v = samples.filter(([t]) => t >= from && t <= to).map(([, m]) => m);
    return v.length >= 5 ? v.reduce((a, b) => a + b, 0) / v.length : NaN;
  };
  return {
    /** Per frame, after auto quality's step. */
    step(now: number): void {
      // (with auto quality off too: it only flips a switch that changes no pixel; not while Profile GPU holds it)
      if (!ENABLED || auto.holding || auto.gpuMs <= 0) return;
      samples.push([now, auto.gpuMs]);
      while (samples.length && samples[0][0] < now - 5000) samples.shift();
      if (trial) {
        if (zoomed()) { prepass.mode = 'auto'; trial = null; return; } // (the view changed under it)
        // (and auto quality changed under it: the AMD PC's lite start read "66 -> 13.5 ms, kept" from tau 2.6 -> 16, set the switch
        // for full-detail density, and the prepass was off at the low end, where it saves 1.4-2.7 ms, for 20 s)
        if (quality() !== trial.quality) { prepass.mode = 'auto'; trial = null; next = now + 2000; lastDensity = 0; return; } // (not tried: again)
        if (now - trial.at < SETTLE_MS + AFTER_MS) return;
        const after = mean(trial.at + SETTLE_MS, now), d = trial.density;
        const better = after < trial.before * KEEP;
        // (on pays here: on down to the density the next trial is due at, a third lower. At d x 0.9 one resolution step on the AMD PC's
        // lite start, 0.07 -> 0.05, turned it off again, +2 ms at 59%, and the density hadn't moved enough to try again)
        if (better && !trial.was) prepass.onAt = Math.min(prepass.onAt, d * (2 / 3));
        if (better && trial.was) prepass.onAt = Math.max(prepass.onAt, d * 1.5); // (off pays here: up to the next trial's density)
        prepass.offAt = prepass.onAt * 0.89;
        if (better) auto.forget?.(); // (the cost changed: what the resolution's trials learned before doesn't hold)
        prepass.mode = 'auto';
        log(`leaf prepass ${trial.was ? 'off' : 'on'} at density ${d.toFixed(2)}: ${trial.before.toFixed(1)} -> ${after.toFixed(1)} ms, ${better ? 'kept' : 'back'} (switches at ${prepass.onAt.toFixed(2)})`);
        trial = null;
        next = now + EVERY_MS;
        return;
      }
      const q = quality();
      if (q !== seen) (seen = q), (seenAt = now);
      const d = prepass.density;
      const wait = prepass.mode !== 'auto' ? 'mode' : zoomed() ? 'zoom' : now < next ? 'next' : now - seenAt < BEFORE_MS + STEADY_MS ? 'quality' : !(d > 0) ? 'density' : lastDensity && Math.abs(d / lastDensity - 1) < 1 / 3 ? `same density (${lastDensity.toFixed(2)})` : '';
      auto.prepassWait = wait;
      if (wait) return;
      const before = mean(now - BEFORE_MS, now);
      if (!(before > 0)) return;
      lastDensity = d;
      trial = { at: now, before, was: prepass.on, density: d, quality: quality() };
      prepass.mode = !prepass.on;
    },
  };
}
