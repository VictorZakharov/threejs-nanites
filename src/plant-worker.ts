// Plants a share of the forest's tiles (planting.ts) off the main thread, posting each tile as it's done.
import { densityFor, plantTile, tryBush, tryStatue, tryTree, type PlantConfig, type TilePlants } from './planting.ts';

export interface PlantRequest {
  cfg: PlantConfig;
  tiles: number[];
  /** How many of each to plant: the densities are worked out here, the same in every worker (a fixed seed). On the main
   * thread they were 0.1-0.2 s of it, before the workers could start */
  want: { trees: number; bushes: number; statues: number };
}
export type PlantReply = TilePlants | { done: true } | { error: string };

// (typed as a worker scope: the project's lib is the DOM's, where `self` is the window)
const scope = self as unknown as { onmessage: (e: MessageEvent<PlantRequest>) => void; postMessage(msg: PlantReply, transfer?: Transferable[]): void };
scope.onmessage = (e) => {
  try {
    const { cfg, want } = e.data;
    if (want.statues) cfg.statueStep = 1 / Math.sqrt(densityFor(cfg, want.statues, tryStatue, 5)); // (a grid: one candidate per cell)
    else {
      cfg.treeDensity = densityFor(cfg, want.trees, tryTree, 42);
      cfg.bushDensity = cfg.bushEvergreen.length + cfg.bushLeafy.length ? densityFor(cfg, want.bushes, tryBush, 7) : 0;
    }
    for (const t of e.data.tiles) {
      const r = plantTile(cfg, t);
      scope.postMessage(r, [r.trees.buffer, r.bushes.buffer, r.statues.buffer]);
    }
    scope.postMessage({ done: true });
  } catch (err) {
    scope.postMessage({ error: String(err instanceof Error ? (err.stack ?? err) : err) });
  }
};
