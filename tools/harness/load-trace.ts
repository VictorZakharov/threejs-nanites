// --load --trace: Chrome's own trace of the first boot (tools/out/load-trace.json, opens in DevTools' Performance panel),
// and the page's main-thread tasks over 50 ms, each with what it spent its time on by self time (trace event names, the JS
// function for a FunctionCall). The CPU profile shows native work (texture uploads, WebGPU calls, script compiles, worker
// messages) as "(program)"; the trace names it.
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import type { Browser, Page } from 'playwright-core';

const CATEGORIES = ['devtools.timeline', 'disabled-by-default-devtools.timeline', 'v8', 'v8.execute', 'blink', 'blink.user_timing', 'gpu', 'toplevel', 'loading', 'mojom', 'ipc', 'gpu.dawn', 'webgpu', 'disabled-by-default-webgpu', 'renderer.scheduler'];

export async function startTrace(browser: Browser, page: Page): Promise<void> {
  await browser.startTracing(page, { categories: CATEGORIES });
}

interface Ev { name: string; ph: string; ts: number; dur?: number; pid: number; tid: number; args?: { name?: string; data?: { functionName?: string; url?: string; frame?: string } } }

/** Stops the trace, saves it, and prints the main thread's long tasks with their self time by event. */
export async function stopTrace(browser: Browser, outDir: string): Promise<void> {
  const buf = await browser.stopTracing();
  writeFileSync(join(outDir, 'load-trace.json'), buf);
  const events = (JSON.parse(buf.toString()) as { traceEvents: Ev[] }).traceEvents;
  // the page's main thread: the renderer's CrRendererMain with the most work
  const mains = events.filter((e) => e.ph === 'M' && e.name === 'thread_name' && e.args?.name === 'CrRendererMain').map((e) => `${e.pid}:${e.tid}`);
  const busy = new Map<string, number>();
  for (const e of events) if (e.ph === 'X' && mains.includes(`${e.pid}:${e.tid}`)) busy.set(`${e.pid}:${e.tid}`, (busy.get(`${e.pid}:${e.tid}`) ?? 0) + (e.dur ?? 0));
  const main = [...busy].sort((a, b) => b[1] - a[1])[0]?.[0];
  if (!main) return void console.log('\n(trace: no renderer main thread found)');
  const nav = events.find((e) => e.name === 'navigationStart' && `${e.pid}:${e.tid}` === main)?.ts ?? Math.min(...events.filter((e) => e.ts > 0).map((e) => e.ts));
  const xs = events.filter((e) => e.ph === 'X' && `${e.pid}:${e.tid}` === main && (e.dur ?? 0) > 0).sort((a, b) => a.ts - b.ts || (b.dur ?? 0) - (a.dur ?? 0));
  // nesting by a stack: each event's self time, and its top-level task
  const self = new Map<Ev, number>(), top = new Map<Ev, Ev>(), stack: Ev[] = [];
  for (const e of xs) {
    while (stack.length && stack[stack.length - 1].ts + (stack[stack.length - 1].dur ?? 0) <= e.ts) stack.pop();
    const parent = stack[stack.length - 1];
    if (parent) self.set(parent, (self.get(parent) ?? 0) - (e.dur ?? 0));
    self.set(e, (self.get(e) ?? 0) + (e.dur ?? 0));
    top.set(e, parent ? top.get(parent)! : e);
    stack.push(e);
  }
  const label = (e: Ev): string => {
    const d = e.args?.data;
    if (e.name === 'FunctionCall' && d?.functionName) return `FunctionCall ${d.functionName}`;
    if ((e.name === 'v8.compile' || e.name === 'EvaluateScript' || e.name === 'v8.compileModule') && d?.url) return `${e.name} ${d.url.split('/').pop()}`;
    return e.name;
  };
  const tasks = new Map<Ev, Map<string, number>>();
  for (const e of xs) {
    const t = top.get(e)!;
    if ((t.dur ?? 0) < 50000) continue;
    const m = tasks.get(t) ?? new Map<string, number>();
    m.set(label(e), (m.get(label(e)) ?? 0) + (self.get(e) ?? 0));
    tasks.set(t, m);
  }
  console.log(`\nmain thread tasks over 50 ms (Chrome's trace, tools/out/load-trace.json; s since navigation, self ms by event)`);
  for (const [t, m] of [...tasks].sort((a, b) => a[0].ts - b[0].ts)) {
    const parts = [...m].sort((a, b) => b[1] - a[1]).slice(0, 6).filter(([, v]) => v >= 2000).map(([k, v]) => `${k.slice(0, 44)} ${Math.round(v / 1000)}`);
    console.log(`  ${((t.ts - nav) / 1e6).toFixed(2).padStart(6)}s ${String(Math.round((t.dur ?? 0) / 1000)).padStart(5)} ms  ${parts.join(' | ')}`);
  }
}
