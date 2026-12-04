// Undervisited Radar: Rank the Next Roblox Breakout (make.fun, program/v1).
//
// Solver V-E: rank-average of two complementary views of each eligible game
// (visits < 25,000), then an adaptive pick count by detected week kind.
//   (1) Projection: Theil-Sen log-slope of post-release daily visits (robust to
//       one-day spikes), capped at 0.15/day, growth applied for 26 days then
//       flat, times an engagement multiplier (favorites share, session length).
//       Young games (<=4 days of history) get their slope capped at 0.05:
//       a 3-day launch ramp is not a growth rate.
//   (2) Breakout probability: the slope is uncertain (OLS standard error on the
//       log series, floored, wider for young games). The projected 30-day total
//       is monotone in the slope, so P(total >= 100k) = 1 - Phi((beta* - beta)/se)
//       with beta* found by bisection. No RNG: fully deterministic.
// Week kind from platform drift R = mean platform daily visits (last 3 days) /
// (first 3 days): R < 1.10 -> no-breakout week -> empty list (scores 1.0 when
// nothing broke out, 0 for any pick); < 1.28 -> quiet, up to 3 picks;
// < 1.45 -> normal, up to 6; else viral, up to 10.
// Reads /input/<id>.in, writes /output/<id>.out. No network, no randomness.

import { readdirSync, readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { join, basename } from 'node:path';

type Game = {
  id: string; name: string; creator: string; visits: number; favorites: number;
  avg_session_min: number; days_since_release: number; daily_visits: number[];
};

function median(a: number[]): number {
  const s = [...a].sort((x, y) => x - y);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function theilSenSlope(y: number[]): number {
  // y: log(daily+1) values in time order. Median of all pairwise slopes.
  const slopes: number[] = [];
  for (let i = 0; i < y.length; i++)
    for (let j = i + 1; j < y.length; j++)
      slopes.push((y[j] - y[i]) / (j - i));
  return slopes.length ? median(slopes) : 0;
}

function slopeStdErr(y: number[]): number {
  // OLS standard error of the slope of y on time (closed form).
  const n = y.length;
  if (n < 4) return 0.08;
  let sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (let i = 0; i < n; i++) { sx += i; sy += y[i]; sxx += i * i; sxy += i * y[i]; }
  const den = n * sxx - sx * sx;
  if (den <= 0) return 0.08;
  const b = (n * sxy - sx * sy) / den;
  const a = (sy - b * sx) / n;
  let rss = 0;
  for (let i = 0; i < n; i++) { const r = y[i] - (a + b * i); rss += r * r; }
  const s2 = rss / Math.max(n - 2, 1);
  const sxxC = sxx - (sx * sx) / n;
  return sxxC > 0 ? Math.sqrt(s2 / sxxC) : 0.08;
}

// Standard normal CDF via Abramowitz-Stegun erf (accurate to ~1.5e-7).
function normCdf(z: number): number {
  const t = 1 / (1 + 0.3275911 * Math.abs(z));
  const poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  const erf = 1 - poly * Math.exp(-z * z);
  return 0.5 * (1 + (z >= 0 ? erf : -erf));
}

const SLOPE_CAP = 0.15;
const HORIZON = 26;
const TARGET = 100000;

function analyze(g: Game): { proj: number; pbo: number } {
  const dv = g.daily_visits;
  const n = dv.length;
  // Note: days_since_release === 0 yields an empty post window, so a game
  // released today scores proj = visits, pbo = 0 (no post-release history).
  const post = g.days_since_release < n ? dv.slice(n - g.days_since_release) : dv;
  const nz = post.filter((x) => x > 0);
  if (nz.length === 0) return { proj: g.visits, pbo: 0 };
  const level = median(nz.slice(-3));
  const ys = nz.map((x) => Math.log(x + 1));
  let slope = theilSenSlope(ys);
  if (nz.length <= 4) slope = Math.min(slope, 0.05);
  const eff = Math.max(Math.min(slope, SLOPE_CAP), -0.05);
  const fav = g.favorites / Math.max(g.visits, 1);
  const eng = 1 + 0.5 * Math.max(fav - 0.05, 0) * 4 + 0.2 * Math.max(g.avg_session_min - 15, 0) / 20;
  // Projected 30-day total at a given slope. The point projection reuses
  // this one helper instead of duplicating the same 30-day sum.
  const totalAt = (b: number): number => {
    const bb = Math.max(Math.min(b, SLOPE_CAP), -0.05);
    let tot = g.visits;
    for (let t = 1; t <= 30; t++) tot += level * Math.exp(bb * Math.min(t, HORIZON));
    return tot * eng;
  };
  // (1) Projection with growth horizon. eff is already clamped to the same
  // range totalAt() clamps to, so totalAt(eff) is exactly the old sum.
  const proj = totalAt(eff);
  // (2) Analytic breakout probability from slope uncertainty.
  let se = slopeStdErr(ys);
  if (nz.length <= 4) se = Math.max(se, 0.10);
  se = Math.max(se, 0.03);
  let pbo: number;
  if (totalAt(SLOPE_CAP) < TARGET) pbo = 0;
  else if (totalAt(-0.05) >= TARGET) pbo = 1;
  else {
    let lo = -0.05, hi = SLOPE_CAP;
    for (let i = 0; i < 50; i++) {
      const mid = (lo + hi) / 2;
      if (totalAt(mid) < TARGET) lo = mid; else hi = mid;
    }
    pbo = 1 - normCdf(((lo + hi) / 2 - slope) / se);
  }
  return { proj, pbo };
}

function run(): string[] {
  const inDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  let inPath = process.argv[2];
  let id = 'out';
  if (!inPath) {
    const files = readdirSync(inDir).filter((f) => f.endsWith('.in')).sort();
    if (files.length === 0) throw new Error('no .in file under ' + inDir);
    inPath = join(inDir, files[0]);
    id = basename(files[0]).replace(/\.in$/, '');
  } else {
    id = basename(inPath).replace(/\.in$/, '');
  }
  const snap = JSON.parse(readFileSync(inPath, 'utf8')) as { games: Game[] };
  const games = snap.games;
  // Platform drift: mean total daily visits, last 3 days vs first 3 days.
  const days = games[0]?.daily_visits.length ?? 14;
  // tot(d) is safe for out-of-range d (negative or past the end): the lookup
  // yields undefined and `?? 0` counts it as zero visits.
  const tot = (d: number) => games.reduce((s, g) => s + (g.daily_visits[d] ?? 0), 0);
  const first3 = (tot(0) + tot(1) + tot(2)) / 3;
  const last3 = (tot(days - 3) + tot(days - 2) + tot(days - 1)) / 3;
  const R = last3 / Math.max(first3, 1);
  let ranked: string[] = [];
  if (R >= 1.10) {
    const K = R < 1.28 ? 3 : R < 1.45 ? 6 : 10;
    const scored = games
      .filter((g) => g.visits < 25000)
      .map((g) => ({ id: g.id, ...analyze(g) }));
    const byProj = [...scored].sort((a, b) => b.proj - a.proj || (a.id < b.id ? -1 : 1));
    const byPbo = [...scored].sort((a, b) => b.pbo - a.pbo || (a.id < b.id ? -1 : 1));
    const rankP = new Map(byProj.map((s, i) => [s.id, i]));
    const rankM = new Map(byPbo.map((s, i) => [s.id, i]));
    const projOf = new Map(scored.map((s) => [s.id, s.proj]));
    ranked = scored
      .sort((a, b) => {
        const ra = (rankP.get(a.id)! + rankM.get(a.id)!) / 2;
        const rb = (rankP.get(b.id)! + rankM.get(b.id)!) / 2;
        return ra - rb || projOf.get(b.id)! - projOf.get(a.id)! || (a.id < b.id ? -1 : 1);
      })
      .slice(0, K)
      .map((s) => s.id);
  }
  return ranked;
}

function main(): void {
  const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  // Any unexpected failure still writes a valid (empty) answer when the case
  // id is known, so one bad case never becomes a crash.
  let id = 'out';
  let ranked: string[] = [];
  try {
    const inDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
    const arg = process.argv[2];
    if (arg) id = basename(arg).replace(/\.in$/, '');
    else {
      const files = readdirSync(inDir).filter((f) => f.endsWith('.in')).sort();
      if (files.length > 0) id = basename(files[0]).replace(/\.in$/, '');
    }
    ranked = run();
  } catch {
    ranked = [];
  }
  mkdirSync(outDir, { recursive: true });
  writeFileSync(join(outDir, `${id}.out`), JSON.stringify({ ranked }) + '\n');
}

main();
