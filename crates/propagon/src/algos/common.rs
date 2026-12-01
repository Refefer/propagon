//! Shared plumbing for model types: the `{id, score}` line format, a
//! macro implementing [`RankModel`](crate::RankModel) for models whose entire
//! state is one `f64` per entity, the convergence statistic shared by
//! the MM-family fitters, and the connectivity check for single-scale fits.

use serde::{Deserialize, Serialize};

use crate::dataset::{GamesDataset, PairwiseDataset};
use crate::error::{Error, Result};
use crate::interner::Interner;

/// Largest relative change between two strength vectors, given as
/// `(old, new)` pairs: `max |new − old| / max(old, new)`.
///
/// The stopping statistic for the MM-family fitters. Strengths are
/// normalized to sum to 1, so they shrink like `1/n`; an absolute change
/// threshold therefore gets looser as the problem grows and stops large fits
/// far from the optimum. The relative change is scale-free and bounds the
/// movement of every log-strength, which is what scores are compared on.
/// A pair that is zero on both sides (an entity pinned at zero) contributes
/// no change.
pub(crate) fn max_relative_change(pairs: impl Iterator<Item = (f64, f64)>) -> f64 {
    pairs
        .map(|(old, new)| {
            let scale = old.max(new);
            if scale > 0.0 {
                (new - old).abs() / scale
            } else {
                0.0
            }
        })
        .fold(0.0, f64::max)
}

/// Fails when a fit-to-tolerance loop spent its whole budget without the
/// stopping statistic dropping under `tolerance`.
///
/// The iterate at the cap is not the fit: how far it sits from the fixed
/// point depends on the budget, so two runs that differ only in their cap
/// return different scores with nothing to tell them apart. Every such
/// loop reports the shortfall instead of returning the last iterate; the
/// message names the two parameters the caller can change.
pub(crate) fn require_converged(
    converged: bool,
    algorithm: &str,
    budget: usize,
    unit: &str,
    tolerance: f64,
) -> Result<()> {
    match converged {
        true => Ok(()),
        false => Err(Error::Numeric(format!(
            "{algorithm} did not converge to tolerance {tolerance:e} within \
             {budget} {unit}; raise the budget or loosen the tolerance"
        ))),
    }
}

/// Fails unless an online model is being updated by the algorithm
/// configuration it was built with.
///
/// An online model's state is only meaningful under the parameters that
/// produced it: ratings accumulated at one K-factor, or counts gathered
/// under one policy, silently become something else when a differently
/// configured updater folds more rows in. Every `update` checks this first.
pub(crate) fn require_same_params<P: PartialEq + std::fmt::Debug>(
    model: &P,
    updater: &P,
) -> Result<()> {
    match model == updater {
        true => Ok(()),
        false => Err(Error::ParamMismatch(format!(
            "model was built with {model:?}, updater configured with {updater:?}"
        ))),
    }
}

/// Fails unless every row weight is a usable game count: finite and
/// strictly positive.
///
/// Count-based fitters divide by per-entity totals, so a zero-weight row
/// (an entity with zero games) gives `0/0`, a negative one gives strengths
/// outside the model's range, and a NaN spreads to every entity — all
/// returned as a successful fit. The error names the first offending row.
pub(crate) fn require_positive_weights(data: &PairwiseDataset, algorithm: &str) -> Result<()> {
    match data.rows().find(|&(_, _, x)| !(x.is_finite() && x > 0.0)) {
        None => Ok(()),
        Some((w, l, x)) => Err(Error::InvalidInput(format!(
            "{algorithm}: row weights are game counts and must be finite and positive; \
             got {x} for {:?} over {:?}",
            data.interner().resolve(w),
            data.interner().resolve(l)
        ))),
    }
}

/// Fails if any row compares an entity with itself.
///
/// Laplacian-style assemblies add a row's weight to both endpoints' diagonal
/// and subtract it off-diagonal; with `winner == loser` the diagonal gains
/// weight no off-diagonal entry balances, which silently shifts everyone's
/// rating.
pub(crate) fn reject_self_pairs(data: &PairwiseDataset, algorithm: &str) -> Result<()> {
    match data.rows().find(|&(w, l, _)| w == l) {
        None => Ok(()),
        Some((w, _, _)) => Err(Error::InvalidInput(format!(
            "{algorithm}: {:?} is compared with itself; drop self-pairs",
            data.interner().resolve(w)
        ))),
    }
}

/// Groups the entities that appear in `edges` into the connected components
/// of the (undirected) comparison graph.
///
/// Union-find over the `n` entity ids. Each returned group lists its members
/// in ascending id order and groups are ordered by their smallest member, so
/// the result does not depend on edge order. Entities with no edge at all
/// belong to no group (they were interned but never compared).
pub(crate) fn connected_components(
    n: usize,
    edges: impl Iterator<Item = (u32, u32)>,
) -> Vec<Vec<u32>> {
    fn root(parent: &mut [u32], mut x: u32) -> u32 {
        while parent[x as usize] != x {
            // Path halving keeps the trees shallow without recursion.
            parent[x as usize] = parent[parent[x as usize] as usize];
            x = parent[x as usize];
        }
        x
    }

    let mut parent: Vec<u32> = (0..n as u32).collect();
    let mut seen = vec![false; n];

    for (a, b) in edges {
        seen[a as usize] = true;
        seen[b as usize] = true;
        let (ra, rb) = (root(&mut parent, a), root(&mut parent, b));
        parent[ra as usize] = rb;
    }

    let mut slot_of_root: Vec<Option<usize>> = vec![None; n];
    let mut groups: Vec<Vec<u32>> = Vec::new();

    for i in (0..n as u32).filter(|&i| seen[i as usize]) {
        let r = root(&mut parent, i) as usize;
        let slot = *slot_of_root[r].get_or_insert_with(|| {
            groups.push(Vec::new());
            groups.len() - 1
        });
        groups[slot].push(i);
    }

    groups
}

/// Fails unless every entity that appears in `edges` lies in one connected
/// component of the (undirected) comparison graph.
///
/// Fitters that place everyone on a single scale need this: two groups that
/// never met have no common scale, and solving anyway returns numbers whose
/// cross-group order is an artifact of the solver's start point. Entities
/// with no edge at all are ignored (see [`connected_components`]).
pub(crate) fn require_connected(
    n: usize,
    edges: impl Iterator<Item = (u32, u32)>,
    algorithm: &str,
) -> Result<()> {
    match connected_components(n, edges).len() {
        0 | 1 => Ok(()),
        k => Err(Error::Numeric(format!(
            "{algorithm}: the comparison graph is disconnected ({k} groups \
             that never met); they share no common scale — fit each group \
             separately or add comparisons that bridge them"
        ))),
    }
}

/// Fails unless the win digraph (`winner → loser` edges) over the entities
/// that appear in `wins` is strongly connected.
///
/// This is Ford's condition for a finite paired-comparison MLE: if the
/// entities split into two groups where one never loses to the other, the
/// likelihood keeps rising as the groups are pushed apart and no optimum
/// exists. A digraph is strongly connected exactly when one node reaches
/// every other both along the edges and against them, so two traversals
/// from the first seen entity decide it. `remedy` is appended to the error
/// so each caller can name its own way out.
pub(crate) fn require_strongly_connected(
    n: usize,
    wins: impl Iterator<Item = (u32, u32)>,
    algorithm: &str,
    remedy: &str,
) -> Result<()> {
    /// Marks everything reachable from `start` along `adj`.
    fn reach(adj: &[Vec<u32>], start: u32) -> Vec<bool> {
        let mut seen = vec![false; adj.len()];
        let mut stack = vec![start];
        seen[start as usize] = true;

        while let Some(node) = stack.pop() {
            for &next in &adj[node as usize] {
                if !seen[next as usize] {
                    seen[next as usize] = true;
                    stack.push(next);
                }
            }
        }
        seen
    }

    let mut beats: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut loses_to: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut present = vec![false; n];

    for (w, l) in wins {
        beats[w as usize].push(l);
        loses_to[l as usize].push(w);
        present[w as usize] = true;
        present[l as usize] = true;
    }

    let Some(start) = (0..n as u32).find(|&i| present[i as usize]) else {
        return Ok(());
    };
    let forward = reach(&beats, start);
    let backward = reach(&loses_to, start);
    let separated = (0..n).any(|i| present[i] && !(forward[i] && backward[i]));

    if separated {
        Err(Error::Numeric(format!(
            "{algorithm}: no finite optimum exists — the entities split into \
             groups where one never loses to the other (for example an \
             undefeated or winless entity); {remedy}"
        )))
    } else {
        Ok(())
    }
}

/// The comparison-graph edges of a games dataset for [`require_connected`]:
/// each game links its first side-1 player to every other participant, which
/// is enough to put the whole game in one component.
pub(crate) fn game_links(data: &GamesDataset) -> impl Iterator<Item = (u32, u32)> + '_ {
    data.games().flat_map(|view| {
        let anchor = view.side1.first().copied();
        view.side1
            .iter()
            .chain(view.side2)
            .filter_map(move |&p| anchor.map(|a| (a, p)))
    })
}

/// One entity line in a simple score model file.
#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct ScoreLine {
    pub id: String,
    pub s: f64,
}

pub(crate) fn score_lines(names: &Interner, scores: &[f64]) -> Vec<ScoreLine> {
    names
        .names()
        .zip(scores)
        .map(|(id, &s)| ScoreLine {
            id: id.to_string(),
            s,
        })
        .collect()
}

pub(crate) fn from_score_lines(lines: Vec<ScoreLine>) -> Result<(Interner, Vec<f64>)> {
    let scores: Vec<f64> = lines.iter().map(|l| l.s).collect();
    let names = Interner::from_names(lines.iter().map(|l| l.id.as_str()))?;
    Ok((names, scores))
}

/// One entity line for models that persist a score plus an observation
/// count (mc-value, td-value, behavior-cloning).
#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct ScoreCountLine {
    pub id: String,
    pub s: f64,
    pub n: u64,
}

pub(crate) fn score_count_lines(
    names: &Interner,
    scores: &[f64],
    counts: &[u64],
) -> Vec<ScoreCountLine> {
    names
        .names()
        .zip(scores.iter().zip(counts))
        .map(|(id, (&s, &n))| ScoreCountLine {
            id: id.to_string(),
            s,
            n,
        })
        .collect()
}

pub(crate) fn from_score_count_lines(
    lines: Vec<ScoreCountLine>,
) -> Result<(Interner, Vec<f64>, Vec<u64>)> {
    let scores: Vec<f64> = lines.iter().map(|l| l.s).collect();
    let counts: Vec<u64> = lines.iter().map(|l| l.n).collect();
    let names = Interner::from_names(lines.iter().map(|l| l.id.as_str()))?;
    Ok((names, scores, counts))
}

/// Implements [`RankModel`](crate::RankModel) for a model shaped as
/// `{ params, names: Interner, scores: Vec<f64> }`.
macro_rules! impl_simple_score_model {
    ($model:ty, $tag:literal) => {
        impl crate::RankModel for $model {
            fn algorithm(&self) -> &'static str {
                $tag
            }

            fn scores(&self) -> impl Iterator<Item = (&str, f64)> {
                self.names.names().zip(self.scores.iter().copied())
            }

            fn save_jsonl<W: std::io::Write>(&self, w: W) -> crate::Result<()> {
                let lines = crate::algos::common::score_lines(&self.names, &self.scores);
                crate::state::save_model(w, $tag, &self.params, &lines)
            }

            fn load_jsonl<R: std::io::BufRead>(r: R) -> crate::Result<Self> {
                let (params, lines) = crate::state::load_model(r, $tag)?;
                let (names, scores) = crate::algos::common::from_score_lines(lines)?;
                Ok(Self {
                    params,
                    names,
                    scores,
                })
            }
        }
    };
}

pub(crate) use impl_simple_score_model;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algos::{
        GeneralizedBt, HodgeRank, ILsr, Massey, TeamBradleyTerry, ThurstoneMosteller,
    };
    use crate::dataset::{PairwiseDataset, RankingsDataset};
    use crate::traits::Ranker;

    /// An online model only updates under the configuration that built it;
    /// a differently configured updater is refused before it reads a row.
    #[test]
    fn online_updates_reject_a_different_configuration() {
        use crate::OnlineRanker;
        use crate::algos::{Elo, LinUcb, Lmsr, MovElo, SlidingWindowUcb, TdValue};

        macro_rules! refuses {
            ($built:expr, $other:expr) => {{
                let mut model = $built.init();
                let empty = Default::default();
                assert!(
                    matches!(
                        $other.update(&mut model, &empty),
                        Err(Error::ParamMismatch(_))
                    ),
                    "{:?} accepted an update from {:?}",
                    $built,
                    $other
                );
            }};
        }

        refuses!(
            Elo::default(),
            Elo {
                k: 99.0,
                ..Default::default()
            }
        );
        refuses!(
            MovElo::default(),
            MovElo {
                k: 99.0,
                ..Default::default()
            }
        );
        refuses!(
            TdValue::default(),
            TdValue {
                alpha: 0.9,
                ..Default::default()
            }
        );
        refuses!(Lmsr::default(), Lmsr { b: 99.0 });
        refuses!(
            LinUcb::default(),
            LinUcb {
                alpha: 9.0,
                ..Default::default()
            }
        );
        refuses!(
            SlidingWindowUcb::default(),
            SlidingWindowUcb {
                window: 7,
                ..Default::default()
            }
        );
    }

    /// Count-based fitters refuse weights that are not usable counts
    /// instead of returning NaN or out-of-range scores as a fit.
    #[test]
    fn count_fitters_reject_unusable_weights() {
        use crate::Ranker;
        use crate::algos::{BradleyTerryMM, Colley, Lsr, RandomWalker};

        for bad in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
            let mut d = PairwiseDataset::new();
            d.push("a", "b", 1.0);
            d.push("b", "a", 1.0);
            d.push("c", "a", bad);

            let outcomes = [
                BradleyTerryMM::default().fit(&d).err(),
                Lsr::default().fit(&d).err(),
                RandomWalker::default().fit(&d).err(),
                Colley::default().fit(&d).err(),
            ];
            for e in outcomes {
                assert!(
                    matches!(e, Some(Error::InvalidInput(_))),
                    "weight {bad}: {e:?}"
                );
            }
        }
    }

    #[test]
    fn laplacian_fitters_reject_self_pairs() {
        use crate::Ranker;
        use crate::algos::{Colley, HodgeRank, Massey};

        let mut d = PairwiseDataset::new();
        d.push("a", "b", 1.0);
        d.push("b", "c", 1.0);
        d.push("b", "b", 5.0);

        assert!(matches!(
            Colley::default().fit(&d),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            Massey::default().fit(&d),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            HodgeRank::default().fit(&d),
            Err(Error::InvalidInput(_))
        ));
    }

    #[test]
    fn connectivity_ignores_unseen_entities_and_counts_groups() {
        assert!(require_connected(5, [(0, 1), (1, 2)].into_iter(), "t").is_ok());
        assert!(require_connected(3, std::iter::empty(), "t").is_ok());
        let err = require_connected(5, [(0, 1), (2, 3)].into_iter(), "t").unwrap_err();
        assert!(err.to_string().contains("2 groups"), "{err}");
    }

    /// Two leagues that never met: every single-scale fitter must refuse
    /// rather than return one merged ranking.
    #[test]
    fn single_scale_fitters_reject_disconnected_data() {
        let rows = [
            ("a", "b"),
            ("b", "a"),
            ("a", "b"),
            ("x", "y"),
            ("y", "x"),
            ("x", "y"),
        ];
        let mut pairs = PairwiseDataset::new();
        let mut games = GamesDataset::new();
        let mut ballots = RankingsDataset::new();

        for (w, l) in rows {
            pairs.push(w, l, 1.0);
            games.push_pair(w, l, 1.0).unwrap();
            ballots.push_ranking([w, l]).unwrap();
        }

        let disconnected = |r: Result<()>, name: &str| {
            let err = r.expect_err(name);
            assert!(matches!(err, Error::Numeric(_)), "{name}: {err}");
            assert!(err.to_string().contains("disconnected"), "{name}: {err}");
        };
        disconnected(Massey::default().fit(&pairs).map(|_| ()), "massey");
        disconnected(HodgeRank::default().fit(&pairs).map(|_| ()), "hodge");
        disconnected(ILsr::default().fit(&pairs).map(|_| ()), "i-lsr");
        disconnected(
            ILsr::default()
                .fit_rankings_opts(&ballots, &crate::FitOptions::default())
                .map(|_| ()),
            "i-lsr rankings",
        );
        disconnected(
            ThurstoneMosteller::default().fit(&pairs).map(|_| ()),
            "thurstone",
        );
        disconnected(GeneralizedBt::default().fit(&games).map(|_| ()), "gbt");
        disconnected(
            TeamBradleyTerry::default().fit(&games).map(|_| ()),
            "team-bt",
        );
    }

    /// A fit-to-tolerance loop that runs out of budget says so. One step
    /// is never enough on this uneven, incomplete five-entity schedule, so every
    /// fitter must refuse rather than return its first iterate as a fit.
    #[test]
    fn exhausted_budgets_are_errors_not_fits() {
        use crate::algos::{
            BradleyTerryMM, Colley, Hits, Katz, Keener, LeaderRank, Mc4, PlackettLuce,
            RandomWalker, Whr,
        };
        use crate::dataset::GraphDataset;

        let names = ["a", "b", "c", "d", "e"];
        let mut pairs = PairwiseDataset::new();
        let mut games = GamesDataset::new();
        let mut graph = GraphDataset::new();
        let mut ballots = RankingsDataset::new();

        for (i, hi) in names.iter().enumerate() {
            for (j, lo) in names.iter().enumerate().skip(i + 1) {
                // Two pairings never happen: a complete, even schedule
                // has a one-eigenvalue Laplacian that CG solves in a step.
                if matches!((i, j), (0, 4) | (1, 3)) {
                    continue;
                }

                // The stronger side wins more, by an amount that varies
                // with the pairing, and every pair has an upset.
                let wins = (2 + i + 2 * j) as f32;
                pairs.push(hi, lo, wins);
                pairs.push(lo, hi, 1.0);
                games.push_pair(hi, lo, wins).unwrap();
                games.push_pair(lo, hi, 1.0).unwrap();
                graph.push(lo, hi, 1.0);
                graph.push(hi, lo, 1.0);
            }
        }

        // Varied partial ballots: an asymmetric chain, far from uniform.
        for ballot in [
            vec!["a", "b", "c", "d", "e"],
            vec!["a", "c", "b", "e", "d"],
            vec!["b", "a", "d", "c", "e"],
            vec!["a", "b", "d"],
            vec!["e", "c", "a", "b"],
            vec!["d", "e", "a"],
        ] {
            ballots.push_ranking(ballot).unwrap();
        }

        let spent = |r: Result<()>, name: &str| {
            let err = r.expect_err(name);
            assert!(matches!(err, Error::Numeric(_)), "{name}: {err}");
            assert!(
                err.to_string().contains("did not converge"),
                "{name}: {err}"
            );
        };

        macro_rules! one_step {
            ($algo:ident, $budget:ident, $data:expr, $name:literal) => {
                spent(
                    $algo {
                        $budget: 1,
                        ..Default::default()
                    }
                    .fit($data)
                    .map(|_| ()),
                    $name,
                )
            };
        }

        one_step!(BradleyTerryMM, iterations, &pairs, "btm-mm");
        one_step!(ThurstoneMosteller, iterations, &pairs, "thurstone");
        one_step!(ILsr, outer, &pairs, "i-lsr");
        one_step!(Whr, iterations, &pairs, "whr");
        one_step!(Keener, iterations, &pairs, "keener");
        one_step!(RandomWalker, iterations, &pairs, "random-walker");
        one_step!(Colley, iterations, &pairs, "colley");
        one_step!(Massey, iterations, &pairs, "massey");
        one_step!(HodgeRank, iterations, &pairs, "hodge");
        one_step!(GeneralizedBt, iterations, &games, "generalized-bt");
        one_step!(TeamBradleyTerry, iterations, &games, "team-bt");
        one_step!(Hits, iterations, &graph, "hits");
        one_step!(Katz, iterations, &graph, "katz");
        one_step!(LeaderRank, iterations, &graph, "leader-rank");
        one_step!(PlackettLuce, iterations, &ballots, "plackett-luce");
        one_step!(Mc4, iterations, &ballots, "mc4");
    }
}
