// --load --profile's stalls: the main thread's busy stretches over 50 ms in the CPU profile (samples other than idle with
// under 1 ms of idle between), each with the functions it spent its time in, inclusive (a function once per sample), so a
// freeze names its cause (a material's node build, a buffer upload, a worker's message). Times are from the profile's
// start (the favicon page before the navigation), so read them as an order, not as the timeline's seconds.

interface Node { id: number; callFrame: { functionName: string; url: string; lineNumber: number }; children?: number[] }
interface Profile { nodes: Node[]; samples: number[]; timeDeltas: number[] }

const SKIP = new Set(['(root)', '(idle)', '(anonymous)', '']);

export function printStalls(p: Profile): void {
  const parent = new Map<number, number>(), byId = new Map<number, Node>();
  for (const n of p.nodes) {
    byId.set(n.id, n);
    for (const c of n.children ?? []) parent.set(c, n.id);
  }
  const idle = (id: number) => byId.get(id)?.callFrame.functionName === '(idle)';
  const name = (n: Node) => {
    const f = n.callFrame, file = f.url ? f.url.split('/').pop()!.replace(/-[\w-]{8}\.js$/, '.js') : '';
    return `${f.functionName} ${file}:${f.lineNumber + 1}`;
  };
  // stretches of busy samples
  const stretches: { start: number; end: number; samples: number[] }[] = [];
  type Stretch = { start: number; end: number; samples: number[] };
  let t = 0, idleRun = 0;
  let cur = null as Stretch | null;
  p.samples.forEach((id, i) => {
    const dt = (p.timeDeltas[i] ?? 0) / 1000;
    t += dt;
    if (idle(id)) {
      idleRun += dt;
      if (cur && idleRun > 1) {
        if (cur.end - cur.start > 50) stretches.push(cur);
        cur = null;
      }
      return;
    }
    idleRun = 0;
    if (!cur) cur = { start: t, end: t, samples: [] };
    cur.end = t;
    cur.samples.push(i);
  });
  if (cur && cur.end - cur.start > 50) stretches.push(cur);
  console.log(`\nmain thread stalls over 50 ms (from the CPU profile; s from its start, the functions inclusive ms)`);
  for (const s of stretches) {
    const incl = new Map<string, number>();
    for (const i of s.samples) {
      const dt = (p.timeDeltas[i] ?? 0) / 1000, seen = new Set<string>();
      for (let id: number | undefined = p.samples[i]; id !== undefined; id = parent.get(id)) {
        const n = byId.get(id)!;
        if (SKIP.has(n.callFrame.functionName)) continue;
        const k = name(n);
        if (!seen.has(k)) seen.add(k), incl.set(k, (incl.get(k) ?? 0) + dt);
      }
    }
    // (the deepest functions that still hold most of the stretch: sorted by time, the top few, cut to app code where possible)
    const top = [...incl].sort((a, b) => b[1] - a[1]).filter(([k]) => !/^(then|step|onmessage|runMicrotasks) /.test(k)).slice(0, 7);
    console.log(`  ${(s.start / 1000).toFixed(2).padStart(6)}s ${String(Math.round(s.end - s.start)).padStart(5)} ms  ${top.map(([k, v]) => `${k.slice(0, 48)} ${Math.round(v)}`).join(' | ')}`);
  }
}
