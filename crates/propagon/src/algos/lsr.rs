//! Luce Spectral Ranking (`docs/algorithms.md` §3.2).
//!
//! Builds the LSR Markov chain from pairwise outcomes (mass flows loser →
//! winner) and estimates its stationary distribution, whose log/degree-
//! adjusted form is a consistent Plackett-Luce estimate (Maystre &
//! Grossglauser 2015). Two estimators:
//!
//! - [`Estimator::PowerMethod`] — deterministic power iteration. v2 rebuilds
//!   it on a *transposed* adjacency so every output entry accumulates
//!   independently: no atomics, bit-stable results at any thread count.
//! - [`Estimator::MonteCarlo`] — seeded random walks per start node; cheaper
//!   per step on huge graphs, noisier scores.

use rand::Rng;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use serde::{Deserialize, Serialize};

use crate::algos::common::{impl_simple_score_model, require_converged, require_positive_weights};
use crate::dataset::PairwiseDataset;
use crate::error::{Error, Result};
use crate::interner::Interner;
use crate::parallel;
use crate::traits::{FitOptions, RankModel as _, Ranker};

const EPS: f64 = 1e-8;

/// Stationary-distribution estimator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Estimator {
    /// Deterministic power iteration on the transposed chain.
    #[default]
    PowerMethod,
    /// Seeded random walks per start node.
    MonteCarlo,
}

impl Estimator {
    /// The canonical step count per estimator: a budget of 10,000 power
    /// passes (the fit stops as soon as it meets the tolerance), or
    /// exactly 1000 walk steps per node. The single source of truth for
    /// "auto" step selection (the CLI defers here).
    pub fn default_steps(self) -> usize {
        match self {
            Estimator::PowerMethod => 10_000,
            Estimator::MonteCarlo => 1000,
        }
    }
}

/// LSR parameters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Lsr {
    /// Power method: the pass budget — spending it all without meeting
    /// `tolerance` is an `Error::Numeric`. Monte Carlo: the exact number
    /// of random-walk steps per node. Defaults: 10,000 and 1000.
    pub steps: usize,
    /// Power method only: stop once the L1 change of the stationary
    /// estimate in one pass drops below this. Monte Carlo walks are
    /// samples with no fixed point to settle on, so they ignore it.
    pub tolerance: f64,
    /// Which stationary-distribution estimator to run.
    pub estimator: Estimator,
    /// Seed for the Monte Carlo walks.
    pub seed: u64,
}

impl Default for Lsr {
    fn default() -> Self {
        Self {
            steps: Estimator::PowerMethod.default_steps(),
            tolerance: 1e-10,
            estimator: Estimator::PowerMethod,
            seed: 2020,
        }
    }
}

impl Lsr {
    /// Rejects a zero step budget: no iterations would return the uniform
    /// start (power method) or an empty walk as if it were a fit.
    fn validate(&self) -> Result<()> {
        match self.steps {
            0 => Err(Error::InvalidInput("lsr steps must be at least 1".into())),
            _ => Ok(()),
        }
    }

    fn power_method(
        &self,
        chain: &Chain,
        init: Option<Vec<f64>>,
        progress: &dyn crate::Progress,
    ) -> Result<(f64, Vec<f64>)> {
        let n = chain.incoming.len();
        let mut pi = init.unwrap_or_else(|| vec![1.0 / n as f64; n]);
        let mut converged = false;

        progress.start("power iterations", Some(self.steps as u64));

        for pass in 0..self.steps {
            // π' = π(M + I)/2, one independent accumulation per target node.
            // The lazy half-step keeps M's stationary distribution but makes
            // the chain aperiodic: on a bipartite schedule (or any pure
            // cycle) plain πM oscillates forever and the answer would depend
            // on the parity of the step count.
            let frozen = &pi;
            let mut next = parallel::par_map_indexed(n, |j| {
                let flowed = chain.incoming[j]
                    .iter()
                    .map(|&(i, p)| frozen[i as usize] * p)
                    .sum::<f64>();
                0.5 * (frozen[j] + flowed)
            });
            // v1: add EPS per entry, then L1-normalize.
            let denom: f64 = next.iter().map(|v| v + EPS).sum();
            for v in &mut next {
                *v = (*v + EPS) / denom;
            }
            let change: f64 = pi.iter().zip(&next).map(|(a, b)| (a - b).abs()).sum();
            pi = next;
            progress.update(pass as u64 + 1);

            if pass % 5 == 0 {
                progress.message(&format!("residual {:0.3e}", chain.residual(&pi)));
            }

            if change < self.tolerance {
                converged = true;
                break;
            }
        }
        progress.finish();
        require_converged(converged, "lsr", self.steps, "power passes", self.tolerance)?;

        let err = chain.residual(&pi);
        Ok((err, chain.finalize(pi)))
    }

    fn monte_carlo(&self, chain: &Chain, progress: &dyn crate::Progress) -> (f64, Vec<f64>) {
        let n = chain.outgoing_cum.len();
        progress.start("random walks", Some(n as u64));

        // One independent seeded walk per start node (v1 semantics), counted
        // locally and summed — deterministic for a fixed seed.
        let counts = parallel::par_map_indexed(n, |start| {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(self.seed.wrapping_add(start as u64));
            let mut local = vec![0u64; n];
            let mut cur = start;
            for _ in 0..self.steps {
                local[cur] += 1;
                let adj = &chain.outgoing_cum[cur];
                if adj.is_empty() {
                    cur = rng.random_range(0..n);
                } else {
                    let p: f64 = rng.random();
                    let idx = adj.partition_point(|&(_, w)| w < p).min(adj.len() - 1);
                    cur = adj[idx].0 as usize;
                }
            }
            local
        });

        let mut pi = vec![0.0f64; n];
        for local in counts {
            for (i, c) in local.into_iter().enumerate() {
                pi[i] += c as f64;
            }
        }
        let total: f64 = pi.iter().sum();
        pi.iter_mut().for_each(|v| *v /= total);
        progress.finish();

        let err = chain.residual(&pi);
        (err, chain.finalize(pi))
    }
}

impl Ranker for Lsr {
    type Data = PairwiseDataset;
    type Model = LsrModel;

    fn fit_opts(&self, data: &PairwiseDataset, opts: &FitOptions<'_>) -> Result<LsrModel> {
        self.validate()?;
        if data.is_empty() {
            return Err(Error::EmptyDataset);
        }
        require_positive_weights(data, "lsr")?;
        let chain = Chain::build(data);
        let (err, scores) = parallel::run_scoped(opts, || match self.estimator {
            Estimator::PowerMethod => self.power_method(&chain, None, opts.progress),
            Estimator::MonteCarlo => Ok(self.monte_carlo(&chain, opts.progress)),
        })?;
        log::debug!("lsr residual: {err:0.3e}");
        Ok(LsrModel {
            params: *self,
            names: data.interner().clone(),
            scores,
        })
    }

    fn fit_warm_opts(
        &self,
        data: &PairwiseDataset,
        init: &LsrModel,
        opts: &FitOptions<'_>,
    ) -> Result<LsrModel> {
        self.validate()?;
        if data.is_empty() {
            return Err(Error::EmptyDataset);
        }
        require_positive_weights(data, "lsr")?;
        let chain = Chain::build(data);

        let (err, scores) = match self.estimator {
            Estimator::PowerMethod => {
                // Invert the log/degree transform to recover a starting
                // distribution.
                let n = data.n_entities();
                let mut pi = vec![1.0 / n as f64; n];
                for (name, s) in init.scores() {
                    if let Some(id) = data.interner().get(name) {
                        pi[id as usize] = s.exp() * chain.degree[id as usize].max(EPS);
                    }
                }
                let total: f64 = pi.iter().sum();
                pi.iter_mut().for_each(|v| *v /= total);

                parallel::run_scoped(opts, || self.power_method(&chain, Some(pi), opts.progress))?
            }
            // One walk starts from every node whatever the prior fit said,
            // so there is nothing for `init` to seed: the configured
            // estimator runs as in a cold fit rather than being swapped for
            // the power method behind the caller's back.
            Estimator::MonteCarlo => {
                parallel::run_scoped(opts, || self.monte_carlo(&chain, opts.progress))
            }
        };
        log::debug!("lsr warm residual: {err:0.3e}");
        Ok(LsrModel {
            params: *self,
            names: data.interner().clone(),
            scores,
        })
    }
}

/// Fitted LSR scores (log-scale, mean-centered; higher is better).
#[derive(Debug, Clone)]
pub struct LsrModel {
    params: Lsr,
    names: Interner,
    scores: Vec<f64>,
}

impl_simple_score_model!(LsrModel, "lsr");

/// The chain in both orientations: `outgoing_cum[i]` carries cumulative
/// transition weights for sampling; `incoming[j]` carries plain transition
/// probabilities for deterministic accumulation.
struct Chain {
    degree: Vec<f64>,
    outgoing_cum: Vec<Vec<(u32, f64)>>,
    incoming: Vec<Vec<(u32, f64)>>,
}

impl Chain {
    fn build(data: &PairwiseDataset) -> Self {
        let n = data.n_entities();
        let mut weights: Vec<std::collections::HashMap<u32, f64>> = vec![Default::default(); n];

        for (w, l, x) in data.rows() {
            // v1: mass flows loser -> winner with weight amt/2.
            *weights[l as usize].entry(w).or_default() += f64::from(x) / 2.0;
        }

        let mut degree = vec![0.0; n];
        let mut outgoing_cum: Vec<Vec<(u32, f64)>> = vec![Vec::new(); n];
        let mut incoming: Vec<Vec<(u32, f64)>> = vec![Vec::new(); n];

        for i in 0..n {
            let mut entries: Vec<(u32, f64)> = weights[i].iter().map(|(&k, &v)| (k, v)).collect();
            entries.sort_unstable_by_key(|e| e.0); // deterministic order
            let d: f64 = entries.iter().map(|e| e.1).sum();
            degree[i] = d;

            let mut cum = 0.0;
            for (k, v) in entries {
                let p = v / d;
                incoming[k as usize].push((i as u32, p));
                cum += v;
                outgoing_cum[i].push((k, cum / d));
            }
        }

        Chain {
            degree,
            outgoing_cum,
            incoming,
        }
    }

    /// L2 residual ‖π − πM‖ (v1 `compute_error`).
    fn residual(&self, pi: &[f64]) -> f64 {
        let mut est = vec![0.0; pi.len()];

        for (j, inc) in self.incoming.iter().enumerate() {
            for &(i, p) in inc {
                est[j] += pi[i as usize] * p;
            }
        }

        pi.iter()
            .zip(&est)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt()
    }

    /// Turns the stationary distribution into log-strengths: discount degree,
    /// move to log scale, center.
    ///
    /// Rows are normalized by `degree` at build time, so the chain is the
    /// *jump* chain of the LSR rate matrix and its stationary mass is
    /// `πᵢ ∝ strengthᵢ · degreeᵢ`; dividing by the full degree recovers the
    /// strengths. v1 divided by `sqrt(degree)`, which halves the correction
    /// (a 3:1 record came out as √3:1) — a deliberate break from v1 parity.
    fn finalize(&self, mut pi: Vec<f64>) -> Vec<f64> {
        for (i, x) in pi.iter_mut().enumerate() {
            *x = (*x / self.degree[i].max(EPS)).ln();
        }

        let avg = pi.iter().sum::<f64>() / pi.len() as f64;
        pi.iter_mut().for_each(|v| *v -= avg);
        pi
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// v1 `test_creating_tournament_graph`: 3-cycle chain structure.
    #[test]
    fn warm_fit_keeps_the_configured_estimator() {
        let mut d = PairwiseDataset::new();
        for (w, l, x) in [
            ("a", "b", 3.0),
            ("b", "a", 1.0),
            ("b", "c", 2.0),
            ("c", "b", 1.0),
        ] {
            d.push(w, l, x);
        }
        let algo = Lsr {
            estimator: Estimator::MonteCarlo,
            steps: 1000,
            ..Default::default()
        };
        let cold = algo.fit(&d).unwrap();
        let warm = algo.fit_warm(&d, &cold).unwrap();
        assert_eq!(warm.sorted_scores(), cold.sorted_scores());
    }

    #[test]
    fn extreme_seed_does_not_overflow() {
        let mut d = PairwiseDataset::new();
        d.push("a", "b", 2.0);
        d.push("b", "a", 1.0);
        let algo = Lsr {
            estimator: Estimator::MonteCarlo,
            seed: u64::MAX,
            ..Default::default()
        };
        assert!(algo.fit(&d).is_ok());
    }

    #[test]
    fn chain_construction_matches_v1() {
        let mut d = PairwiseDataset::new();
        d.push("1", "2", 1.0);
        d.push("2", "3", 2.0);
        d.push("3", "1", 1.0);
        let chain = Chain::build(&d);
        // ids: 1->0, 2->1, 3->2
        assert_eq!(chain.degree, vec![0.5, 0.5, 1.0]);
        assert_eq!(chain.outgoing_cum[0], vec![(2, 1.0)]); // 1 lost to 3
        assert_eq!(chain.outgoing_cum[1], vec![(0, 1.0)]); // 2 lost to 1
        assert_eq!(chain.outgoing_cum[2], vec![(1, 1.0)]); // 3 lost to 2
    }

    /// v1 `test_error` (completed: the original ended in `panic!()`).
    #[test]
    fn power_method_converges() {
        let mut d = PairwiseDataset::new();
        for (w, l, x) in [
            ("1", "2", 1.0),
            ("1", "3", 10.0),
            ("2", "3", 3.0),
            ("2", "1", 1.0),
            ("3", "1", 1.0),
            ("3", "2", 2.0),
            ("4", "1", 1.0),
            ("4", "3", 2.0),
            ("2", "4", 2.0),
        ] {
            d.push(w, l, x);
        }
        let chain = Chain::build(&d);
        let lsr = Lsr::default();
        let (err, _) = lsr.power_method(&chain, None, &crate::NoProgress).unwrap();
        assert!(err < 1e-3, "residual {err}");
    }

    #[test]
    fn dominant_player_ranks_first_with_both_estimators() {
        let mut d = PairwiseDataset::new();
        for _ in 0..10 {
            d.push("best", "mid", 1.0);
            d.push("mid", "worst", 1.0);
        }
        d.push("mid", "best", 1.0);
        d.push("worst", "mid", 1.0);
        d.push("best", "worst", 1.0);
        d.push("worst", "best", 1.0);

        for estimator in [Estimator::PowerMethod, Estimator::MonteCarlo] {
            let m = Lsr {
                estimator,
                steps: estimator.default_steps().max(5000),
                seed: 7,
                ..Default::default()
            }
            .fit(&d)
            .unwrap();
            let order: Vec<&str> = m.sorted_scores().iter().map(|e| e.0).collect();
            assert_eq!(order, vec!["best", "mid", "worst"], "{estimator:?}");
        }
    }

    #[test]
    fn power_method_is_deterministic() {
        let mut d = PairwiseDataset::new();
        for i in 0..50u32 {
            for j in 0..50u32 {
                if i != j && (i + j) % 3 != 0 {
                    d.push(&i.to_string(), &j.to_string(), 1.0 + (i % 4) as f32);
                }
            }
        }
        let a = Lsr::default().fit(&d).unwrap();
        let b = Lsr::default().fit(&d).unwrap();
        let sa: Vec<f64> = a.scores().map(|(_, s)| s).collect();
        let sb: Vec<f64> = b.scores().map(|(_, s)| s).collect();
        assert_eq!(sa, sb, "bitwise deterministic across runs");
    }

    /// A 3:1 head-to-head record is a 3:1 strength ratio, so the log-scores
    /// must sit `ln 3` apart (a `sqrt(degree)` discount gives `ln √3`), and a
    /// warm start from the answer must stay on it.
    #[test]
    fn head_to_head_record_recovers_the_strength_ratio() {
        let mut d = PairwiseDataset::new();
        d.push("a", "b", 3.0);
        d.push("b", "a", 1.0);

        let lsr = Lsr::default();
        let cold = lsr.fit(&d).unwrap();
        let warm = lsr.fit_warm(&d, &cold).unwrap();

        for m in [cold, warm] {
            let s: Vec<f64> = m.scores().map(|(_, s)| s).collect();
            let gap = s[0] - s[1];
            assert!((gap - 3.0_f64.ln()).abs() < 1e-9, "gap {gap}");
        }
    }

    #[test]
    fn zero_steps_is_invalid_input() {
        let mut d = PairwiseDataset::new();
        d.push("a", "b", 1.0);
        let r = Lsr {
            steps: 0,
            ..Default::default()
        }
        .fit(&d);
        assert!(matches!(r, Err(Error::InvalidInput(_))));
    }

    /// A bipartite schedule (every game crosses two groups) makes the plain
    /// chain periodic: the power method must still settle, so the answer
    /// cannot depend on whether the step count is odd or even.
    #[test]
    fn bipartite_schedule_does_not_oscillate() {
        let mut d = PairwiseDataset::new();
        for (w, l, x) in [
            ("a1", "b1", 3.0),
            ("b1", "a1", 1.0),
            ("a1", "b2", 2.0),
            ("b2", "a1", 2.0),
            ("a2", "b1", 1.0),
            ("b1", "a2", 3.0),
            ("a2", "b2", 1.0),
            ("b2", "a2", 1.0),
        ] {
            d.push(w, l, x);
        }

        let fit = |steps| -> Vec<f64> {
            let m = Lsr {
                steps,
                ..Default::default()
            }
            .fit(&d)
            .unwrap();
            m.scores().map(|(_, s)| s).collect()
        };
        let (odd, even) = (fit(301), fit(302));
        for (a, b) in odd.iter().zip(&even) {
            assert!((a - b).abs() < 1e-9, "odd {odd:?} vs even {even:?}");
        }
    }
}
