// Runs propagon off the main thread: the component is single-threaded, so a
// long fit here leaves the page responsive.
const started = performance.now();
const { datasets, games, pairwise } = await import("./vendor/propagon.js");
const loadMs = performance.now() - started;

const pairwiseData = (rows) => {
  const d = new datasets.PairwiseDataset();
  for (const [winner, loser, count] of rows) d.push(winner, loser, count);
  return d;
};

const gamesData = (rows) => {
  const d = new datasets.GamesDataset();
  for (const [winner, loser, count] of rows) d.pushPair(winner, loser, count);
  return d;
};

const rum = (settings) => (rows) =>
  pairwise.fitEsRum({ search: "natural", ...settings }, pairwiseData(rows));

const FITTERS = {
  "bradley-terry": (rows) => pairwise.fitBradleyTerryMm({}, pairwiseData(rows)),
  "thurstone-mosteller": (rows) => pairwise.fitThurstoneMosteller({}, pairwiseData(rows)),
  colley: (rows) => pairwise.fitColley({}, pairwiseData(rows)),
  elo: (rows) => games.fitElo({}, gamesData(rows)),
  "glicko-2": (rows) => games.fitGlicko2({}, gamesData(rows)),
  "es-rum": rum({}),
  "es-rum-fixed": rum({ mode: "fixed-sigma" }),
  "es-rum-empirical": rum({ distribution: "empirical", sigmaShrinkage: 10 }),
};

// jco surfaces a WIT `result` error as a thrown object carrying `payload`.
const describe = (error) => {
  const payload = error?.payload;
  if (payload?.tag) {
    return typeof payload.val === "string" ? `${payload.tag}: ${payload.val}` : payload.tag;
  }
  return String(error?.message ?? error);
};

self.onmessage = ({ data: { id, algorithm, rows } }) => {
  const began = performance.now();
  try {
    const scores = FITTERS[algorithm](rows).sortedScores();
    self.postMessage({ id, scores, fitMs: performance.now() - began });
  } catch (error) {
    self.postMessage({ id, error: describe(error) });
  }
};

self.postMessage({ ready: true, loadMs });
