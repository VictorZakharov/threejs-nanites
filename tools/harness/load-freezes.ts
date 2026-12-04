// --load's freezes: what a person sees stall while it loads. An init script records every animation frame's time and the
// main thread's long tasks (PerformanceObserver 'longtask', over 50 ms) from the navigation on; after the boot (and
// LOAD_TAIL ms more: the floor and the statues come in after the first frame) the gaps between frames over 50 ms are the
// freezes: the loading screen's progress and the first seconds of the forest stop for that long.
import type { Page } from 'playwright-core';

export interface Freezes { gaps: [number, number][]; tasks: [number, number][] }
/** The time after the boot the freezes are still counted (ms). */
export const LOAD_TAIL = 5000;

declare global {
  interface Window { __loadFrames?: number[]; __loadTasks?: [number, number][] }
}

/** Before the navigation: starts the recording in every page the context opens. */
export async function recordFreezes(page: Page): Promise<void> {
  await page.addInitScript(() => {
    const frames: number[] = (window.__loadFrames = []), tasks: [number, number][] = (window.__loadTasks = []);
    const tick = (t: number): void => {
      frames.push(t);
      if (frames.length < 20000) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
    try {
      new PerformanceObserver((l) => l.getEntries().forEach((e) => tasks.push([e.startTime, e.duration]))).observe({ type: 'longtask', buffered: true });
    } catch {
      /* no long tasks in this browser */
    }
  });
}

/** After the boot: waits LOAD_TAIL, then returns the frame gaps over 50 ms and the long tasks, [start ms, length ms]. */
export async function readFreezes(page: Page): Promise<Freezes> {
  await page.waitForTimeout(LOAD_TAIL);
  return page.evaluate(() => {
    const f = window.__loadFrames ?? [], gaps: [number, number][] = [];
    for (let i = 1; i < f.length; i++) if (f[i] - f[i - 1] > 50) gaps.push([f[i - 1], f[i] - f[i - 1]]);
    return { gaps, tasks: window.__loadTasks ?? [] };
  });
}

/** The first boot's freezes, and the worst per boot. */
export function printFreezes(all: Freezes[]): void {
  const f = all[0];
  if (!f) return;
  const sum = (v: [number, number][]) => v.reduce((s, [, d]) => s + d, 0);
  console.log(`\nfreezes while loading (frame gaps over 50 ms until ${LOAD_TAIL / 1000} s after ready; the first boot)`);
  console.log(`  ${f.gaps.length} gaps, ${Math.round(sum(f.gaps))} ms in all, worst ${Math.round(Math.max(0, ...f.gaps.map(([, d]) => d)))} ms; long tasks ${f.tasks.length}, ${Math.round(sum(f.tasks))} ms`);
  for (const [t, d] of [...f.gaps].sort((a, b) => b[1] - a[1]).slice(0, 12).sort((a, b) => a[0] - b[0])) console.log(`  gap   at ${(t / 1000).toFixed(2).padStart(6)}s ${String(Math.round(d)).padStart(5)} ms`);
  console.log(`  worst gap per boot: ${all.map((x) => Math.round(Math.max(0, ...x.gaps.map(([, d]) => d)))).join(', ')} ms; gaps over 50 ms: ${all.map((x) => x.gaps.length).join(', ')}`);
}
