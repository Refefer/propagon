// Rank-aggregation ("consensus") algorithms against independently known
// answers — the wasm counterpart of the core's `tests/consensus.rs`, which
// documents where each expected number comes from:
//
// - Tennessee: 100 complete ballots over four cities. Kemeny and footrule
//   optima by enumerating all 24 orders, MC4 by solving the chain's balance
//   equations in exact rationals, Mallows by its likelihood equation.
// - A noise-free Plackett-Luce record: 60 ballots in which each order of
//   three items appears exactly as often as Plackett-Luce predicts at
//   strengths 3 : 2 : 1, so 3 : 2 : 1 is the maximum-likelihood fit.
// - F1 2024 (examples/rankings/f1-2024.rankings): 24 real, partial ballots
//   whose Kemeny optimum, 665, comes from an exhaustive search run outside
//   the library.
//
// Borda and I-LSR fit ballots through their `-rankings` functions; Kemeny
// takes the pairs that the rankings dataset's `toPairwise` lowers them to.

import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, it, expect } from "vitest";
import { datasets, pairwise, rankings } from "../dist/propagon.js";

type Ballots = string[][];
type Scored = { sortedScores(): [string, number][]; saveState(): string };

const TENNESSEE: [number, string[]][] = [
  [42, ["Memphis", "Nashville", "Chattanooga", "Knoxville"]],
  [26, ["Nashville", "Chattanooga", "Knoxville", "Memphis"]],
  [15, ["Chattanooga", "Knoxville", "Nashville", "Memphis"]],
  [17, ["Knoxville", "Chattanooga", "Nashville", "Memphis"]],
];
const TENNESSEE_CONSENSUS = ["Nashville", "Chattanooga", "Knoxville", "Memphis"];

// Each order of a, b, c with its count out of 60 at strengths 3 : 2 : 1,
// e.g. P(a, b, c) = 3/6 * 2/3 = 1/3.
const PLACKETT_LUCE_RECORD: [number, string[]][] = [
  [20, ["a", "b", "c"]],
  [10, ["a", "c", "b"]],
  [15, ["b", "a", "c"]],
  [5, ["b", "c", "a"]],
  [6, ["c", "a", "b"]],
  [4, ["c", "b", "a"]],
];

const F1_KEMENY_OPTIMUM = 665;
const F1_PATH = fileURLToPath(
  new URL("../../../examples/rankings/f1-2024.rankings", import.meta.url),
);

// One ballot per voter from (count, order) rows.
function expand(rows: [number, string[]][]): Ballots {
  return rows.flatMap(([count, order]) => Array.from({ length: count }, () => order));
}

function f1Ballots(): Ballots {
  return readFileSync(F1_PATH, "utf8")
    .split("\n")
    .filter((line) => line.trim() !== "")
    .map((line) => line.trim().split(/\s+/));
}

function rankingsOf(ballots: Ballots) {
  const d = new datasets.RankingsDataset();
  for (const ballot of ballots) d.pushRanking(ballot);
  return d;
}

// Ballots lowered to ordered pairs by the library.
function pairwiseOf(ballots: Ballots) {
  return rankingsOf(ballots).toPairwise();
}

// Ballots lowered to ordered pairs here: one win per pair a ballot ranks.
function pairwiseByHand(ballots: Ballots) {
  const d = new datasets.PairwiseDataset();
  for (const ballot of ballots) {
    for (let i = 0; i < ballot.length; i++) {
      for (let j = i + 1; j < ballot.length; j++) d.push(ballot[i], ballot[j], 1);
    }
  }
  return d;
}

function orderOf(model: Scored): string[] {
  return model.sortedScores().map(([name]) => name);
}

function scoresOf(model: Scored): Record<string, number> {
  return Object.fromEntries(model.sortedScores());
}

// Ballot pairs that `order` ranks the other way round, counted here.
function kendallDistance(order: string[], ballots: Ballots): number {
  const position = new Map(order.map((name, at) => [name, at]));
  let distance = 0;
  for (const ballot of ballots) {
    for (let i = 0; i < ballot.length; i++) {
      for (let j = i + 1; j < ballot.length; j++) {
        if (position.get(ballot[i])! > position.get(ballot[j])!) distance += 1;
      }
    }
  }
  return distance;
}

// The `params` object from the header line of a model's saved state.
function paramsOf(model: Scored): Record<string, number> {
  return JSON.parse(model.saveState().split("\n")[0]).params;
}

describe("consensus algorithms: Tennessee", () => {
  it("Borda matches the published totals", () => {
    expect(scoresOf(pairwise.fitBordaRankings(rankingsOf(expand(TENNESSEE))))).toEqual({
      Memphis: 126,
      Nashville: 194,
      Chattanooga: 173,
      Knoxville: 107,
    });
  });

  it("Borda on partial ballots scores by position", () => {
    // a: 2 + 0 + 1, b: 1 + 1 + 0, c: 0 + 2 (absent from the two-item ballot).
    const d = rankingsOf([["a", "b", "c"], ["b", "a"], ["c", "a", "b"]]);
    expect(scoresOf(pairwise.fitBordaRankings(d))).toEqual({ a: 3, b: 2, c: 2 });
  });

  it.each(["insertion", "diff-evo"])("Kemeny (%s) finds the optimum", (algo) => {
    const ballots = expand(TENNESSEE);
    const order = orderOf(pairwise.fitKemeny({ algo }, pairwiseOf(ballots)));
    expect(order).toEqual(TENNESSEE_CONSENSUS);
    expect(kendallDistance(order, ballots)).toBe(207);
  });

  it("footrule finds the optimum", () => {
    const model = rankings.fitFootrule(rankingsOf(expand(TENNESSEE)));
    expect(orderOf(model)).toEqual(TENNESSEE_CONSENSUS);
    expect(paramsOf(model).cost).toBe(380);
  });

  it("Mallows recovers the consensus and its dispersion", () => {
    const model = rankings.fitMallows({}, rankingsOf(expand(TENNESSEE)));
    expect(orderOf(model)).toEqual(TENNESSEE_CONSENSUS);

    const params = paramsOf(model);
    expect(params.mean_distance).toBeCloseTo(2.07, 12);
    // The root of n*phi/(1-phi) - sum_j j*phi^j/(1-phi^j) = 2.07 for n = 4.
    expect(Math.abs(params.phi - 0.6387947836666297)).toBeLessThan(1e-9);
  });

  it.each([
    [0.85, { Nashville: 20 / 29, Chattanooga: 120 / 667, Knoxville: 40 / 483, Memphis: 1 / 21 }],
    [0.5, { Nashville: 2 / 5, Chattanooga: 4 / 15, Knoxville: 4 / 21, Memphis: 1 / 7 }],
  ] as [number, Record<string, number>][])(
    "MC4 (damping %d) matches the exact stationary distribution",
    (damping, expected) => {
      const scores = scoresOf(rankings.fitMc4({ damping }, rankingsOf(expand(TENNESSEE))));
      for (const [city, probability] of Object.entries(expected)) {
        expect(Math.abs(scores[city] - probability)).toBeLessThan(1e-8);
      }
    },
  );
});

describe("consensus algorithms: noise-free Plackett-Luce record", () => {
  it.each([
    [{}, 1e-6],
    [{ tolerance: 1e-12 }, 1e-10],
  ] as [{ tolerance?: number }, number][])("Plackett-Luce %j recovers 3 : 2 : 1", (params, limit) => {
    const scores = scoresOf(
      rankings.fitPlackettLuce(params, rankingsOf(expand(PLACKETT_LUCE_RECORD))),
    );
    expect(Math.abs(scores.a / scores.c - 3)).toBeLessThan(limit);
    expect(Math.abs(scores.b / scores.c - 2)).toBeLessThan(limit);
  });

  it("I-LSR on ballots recovers ln 3 and ln 2", () => {
    // I-LSR maximizes the Plackett-Luce likelihood and reports log-strengths.
    const scores = scoresOf(
      pairwise.fitILsrRankings({}, rankingsOf(expand(PLACKETT_LUCE_RECORD))),
    );
    expect(Math.abs(scores.a - scores.c - Math.log(3))).toBeLessThan(1e-8);
    expect(Math.abs(scores.b - scores.c - Math.log(2))).toBeLessThan(1e-8);
  });
});

describe("consensus algorithms: F1 2024 partial ballots", () => {
  it("toPairwise matches pairs built by hand", () => {
    const ballots = f1Ballots();
    const lowered = pairwiseOf(ballots);
    const pairs = ballots.reduce((sum, b) => sum + (b.length * (b.length - 1)) / 2, 0);
    expect(lowered.len()).toBe(pairs);
    expect(lowered.nEntities()).toBe(24);
    // Win counts depend only on the pairs, so they must agree exactly.
    expect(scoresOf(pairwise.fitBorda(lowered))).toEqual(
      scoresOf(pairwise.fitBorda(pairwiseByHand(ballots))),
    );
  });

  it("Kemeny reaches the exact optimum", () => {
    const ballots = f1Ballots();
    const thorough = pairwise.fitKemeny(
      { passes: { tag: "fixed", val: 50 } },
      pairwiseOf(ballots),
    );
    expect(kendallDistance(orderOf(thorough), ballots)).toBe(F1_KEMENY_OPTIMUM);

    const byDefault = kendallDistance(
      orderOf(pairwise.fitKemeny({}, pairwiseOf(ballots))),
      ballots,
    );
    expect(byDefault).toBeGreaterThanOrEqual(F1_KEMENY_OPTIMUM);
    expect(byDefault).toBeLessThanOrEqual(F1_KEMENY_OPTIMUM + 1);
  });

  const fitters: [string, (ballots: Ballots) => Scored][] = [
    ["plackett-luce", (b) => rankings.fitPlackettLuce({}, rankingsOf(b))],
    ["mc4", (b) => rankings.fitMc4({}, rankingsOf(b))],
    ["i-lsr", (b) => pairwise.fitILsrRankings({}, rankingsOf(b))],
    ["borda", (b) => pairwise.fitBordaRankings(rankingsOf(b))],
    ["kemeny", (b) => pairwise.fitKemeny({}, pairwiseOf(b))],
  ];

  it.each(fitters)("%s ranks the champion first", (_name, fit) => {
    const ballots = f1Ballots();
    const order = orderOf(fit(ballots));
    expect(order.length).toBe(24);
    expect(order[0]).toBe("VER");
    // 665 is the exact optimum, so no order can score below it.
    expect(kendallDistance(order, ballots)).toBeGreaterThanOrEqual(F1_KEMENY_OPTIMUM);
  });

  it("Mallows refuses partial ballots", () => {
    let payload: { tag?: string; val?: string } | undefined;
    try {
      rankings.fitMallows({}, rankingsOf(f1Ballots()));
    } catch (e) {
      payload = (e as { payload?: { tag?: string; val?: string } }).payload;
    }
    expect(payload?.tag).toBe("invalid-input");
    expect(payload?.val).toContain("same item set");
  });
});
