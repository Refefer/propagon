//! Thurstone-Mosteller Case V ratings (`docs/algorithms.md` §1.3;
//! Thurstone 1927, Mosteller 1951).
//!
//! The original latent-score model: each entity's perceived quality is a
//! Gaussian draw around its scale value μ, and `P(i ≻ j) = Φ(μ_i − μ_j)`
//! (Case V: equal variances, zero correlation; the σ√2 is absorbed into the
//! μ scale). Fits the MLE by cyclic coordinate ascent: each entity in turn
//! takes a Fisher-scoring step `g_i / h_i` against the latest μ, halved
//! until its own (concave) log-likelihood does not drop. The fit is
//! initialized from inverse-Φ of smoothed empirical win rates and
//! mean-centered every sweep (the likelihood only identifies differences
//! of μ).
//!
//! Assumes weights are win counts: a row `(a, b, x)` is `x` wins of `a`
//! over `b`.
//!
//! Gotcha: under separation (an undefeated or winless entity, or more
//! generally a group that never loses to the rest) the MLE does not exist —
//! μ would run away to ±∞. That is detected up front from the win graph and
//! returned as a numeric error. `pseudo_count` adds that many virtual wins
//! in **both** directions of every observed pair, which restores a finite
//! optimum.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::algos::common::require_converged;
use crate::algos::common::{
    impl_simple_score_model, require_connected, require_strongly_connected,
};
use crate::dataset::PairwiseDataset;
use crate::error::{Error, Result};
use crate::interner::Interner;
use crate::mathx::{norm_cdf, norm_pdf, norm_ppf};
use crate::traits::{FitOptions, Ranker};

/// Thurstone-Mosteller parameters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ThurstoneMosteller {
    /// Maximum Newton sweeps.
    /// Spending the whole budget without meeting `tolerance` is an
    /// `Error::Numeric`, never a silent return of the last iterate.
    pub iterations: usize,
    /// Early exit when the mean |Δμ| per sweep drops below this.
    pub tolerance: f64,
    /// Virtual wins added in both directions of every observed pair
    /// (separation mitigation; 0 = pure MLE).
    pub pseudo_count: f64,
}

impl Default for ThurstoneMosteller {
    fn default() -> Self {
        Self {
            iterations: 1000,
            tolerance: 1e-10,
            pseudo_count: 0.0,
        }
    }
}

/// Fitted latent scale values μ (mean zero; higher is better).
#[derive(Debug, Clone)]
pub struct ThurstoneModel {
    params: ThurstoneMosteller,
    names: Interner,
    scores: Vec<f64>,
}

impl_simple_score_model!(ThurstoneModel, "thurstone-mosteller");

/// Floor applied to Φ terms before dividing: Φ(−d) underflows past d ≈ 7,
/// and the divergence guard — not a 0/0 — should report that regime.
const PHI_FLOOR: f64 = 1e-12;

/// Divergence sentinel: Φ saturates within ~1e-12 by d ≈ 7, so no
/// non-separated dataset pushes any centered μ anywhere near this.
const MU_LIMIT: f64 = 30.0;

/// Most halvings tried on one coordinate step before holding still. A raw
/// Fisher step can overshoot by orders of magnitude on a lopsided record
/// (the curvature collapses with φ² in the tail), so the search has to be
/// able to shrink it a long way.
const MAX_HALVINGS: usize = 60;

/// One entity's opponents as `(j, wins over j, losses to j)`.
type Neighbors = [(u32, f64, f64)];

/// Entity `i`'s share of the log-likelihood with its own score set to `m`:
/// `Σ_j w_ij ln Φ(m − μ_j) + w_ji ln Φ(μ_j − m)`. Concave in `m`.
fn coordinate_loglik(m: f64, adj: &Neighbors, mu: &[f64]) -> f64 {
    adj.iter()
        .map(|&(j, w_ij, w_ji)| {
            let d = m - mu[j as usize];
            w_ij * norm_cdf(d).max(PHI_FLOOR).ln() + w_ji * norm_cdf(-d).max(PHI_FLOOR).ln()
        })
        .sum()
}

/// One safeguarded Fisher-scoring step for entity `i`, returning its new
/// score.
///
/// The raw step is `g/h` with the always-positive Fisher curvature `h`. It
/// is exact near the optimum but can overshoot wildly from a poor start, so
/// it is halved until the entity's own log-likelihood does not decrease;
/// concavity guarantees a short enough step qualifies. An entity with no
/// usable curvature (no comparisons) holds still.
fn coordinate_step(i: usize, adj: &Neighbors, mu: &[f64]) -> f64 {
    let mut g = 0.0;
    let mut h = 0.0;

    for &(j, w_ij, w_ji) in adj {
        let d = mu[i] - mu[j as usize];
        let p = norm_cdf(d).max(PHI_FLOOR);
        let q = norm_cdf(-d).max(PHI_FLOOR);
        let pdf = norm_pdf(d);
        g += w_ij * pdf / p - w_ji * pdf / q;
        h += (w_ij + w_ji) * pdf * pdf / (p * q);
    }

    if h <= 0.0 || h.is_nan() || g == 0.0 {
        return mu[i];
    }

    let base = coordinate_loglik(mu[i], adj, mu);
    let mut step = g / h;

    for _ in 0..MAX_HALVINGS {
        let candidate = mu[i] + step;

        if coordinate_loglik(candidate, adj, mu) >= base {
            return candidate;
        }
        step *= 0.5;
    }

    mu[i]
}

/// Shifts μ to mean zero (the likelihood is translation-invariant, so this
/// pins the one free degree of freedom).
fn center(mu: &mut [f64]) {
    let mean = mu.iter().sum::<f64>() / mu.len() as f64;
    mu.iter_mut().for_each(|m| *m -= mean);
}

impl Ranker for ThurstoneMosteller {
    type Data = PairwiseDataset;
    type Model = ThurstoneModel;

    fn fit_opts(&self, data: &PairwiseDataset, opts: &FitOptions<'_>) -> Result<ThurstoneModel> {
        if data.is_empty() {
            return Err(Error::EmptyDataset);
        }
        require_connected(
            data.n_entities(),
            data.rows().map(|(w, l, _)| (w, l)),
            "thurstone",
        )?;
        if !(self.pseudo_count >= 0.0 && self.pseudo_count.is_finite()) {
            return Err(Error::InvalidInput(format!(
                "pseudo_count must be finite and >= 0, got {}",
                self.pseudo_count
            )));
        }
        let n = data.n_entities();

        // Aggregate win weight per ordered pair, then regularize both
        // directions of every observed (unordered) pair.
        let mut wins: HashMap<(u32, u32), f64> = HashMap::new();
        for (w, l, x) in data.rows() {
            *wins.entry((w, l)).or_default() += f64::from(x);
        }

        let mut unordered: Vec<(u32, u32)> =
            wins.keys().map(|&(a, b)| (a.min(b), a.max(b))).collect();
        unordered.sort_unstable();
        unordered.dedup();

        if self.pseudo_count > 0.0 {
            for &(a, b) in &unordered {
                *wins.entry((a, b)).or_default() += self.pseudo_count;
                *wins.entry((b, a)).or_default() += self.pseudo_count;
            }
        }

        // Separation is decided on the regularized counts, structurally:
        // the iteration cannot be trusted to reveal it, since Φ saturates
        // and the ascent then stalls at a large but finite μ.
        require_strongly_connected(
            n,
            wins.iter()
                .filter(|&(&(a, b), &w)| a != b && w > 0.0)
                .map(|(&pair, _)| pair),
            "thurstone",
            "set pseudo_count > 0 to regularize",
        )?;

        // Per-entity opponents as (j, w_ij, w_ji), in deterministic order.
        let mut neighbors: Vec<Vec<(u32, f64, f64)>> = vec![Vec::new(); n];
        for &(a, b) in &unordered {
            // A self-comparison carries no preference information.
            if a == b {
                continue;
            }
            let w_ab = wins.get(&(a, b)).copied().unwrap_or(0.0);
            let w_ba = wins.get(&(b, a)).copied().unwrap_or(0.0);
            neighbors[a as usize].push((b, w_ab, w_ba));
            neighbors[b as usize].push((a, w_ba, w_ab));
        }

        // Classical initialization: mean inverse-Φ of smoothed win rates.
        // Each probit estimates a *gap* μ_i − μ_j, so the mean runs over the
        // opponents plus the entity itself (gap 0) — averaging over the
        // opponents alone would hand each endpoint the whole gap and start a
        // pair at twice its distance. The clamp keeps norm_ppf strictly
        // inside its (0, 1) domain.
        let mut mu: Vec<f64> = neighbors
            .iter()
            .map(|adj| {
                if adj.is_empty() {
                    return 0.0;
                }
                let sum: f64 = adj
                    .iter()
                    .map(|&(_, w_ij, w_ji)| {
                        let p = ((w_ij + 0.5) / (w_ij + w_ji + 1.0)).clamp(1e-6, 1.0 - 1e-6);
                        norm_ppf(p)
                    })
                    .sum();
                sum / (adj.len() + 1) as f64
            })
            .collect();
        center(&mut mu);

        let progress = opts.progress;
        progress.start("thurstone sweeps", Some(self.iterations as u64));

        let mut converged = false;

        for it in 0..self.iterations {
            let mut next = mu.clone();

            for (i, adj) in neighbors.iter().enumerate() {
                next[i] = coordinate_step(i, adj, &next);
            }
            center(&mut next);

            let runaway: Vec<&str> = next
                .iter()
                .enumerate()
                .filter(|&(_, &m)| !m.is_finite() || m.abs() > MU_LIMIT)
                .map(|(i, _)| data.interner().resolve(i as u32))
                .take(3)
                .collect();

            if !runaway.is_empty() {
                progress.finish();
                return Err(Error::Numeric(format!(
                    "thurstone MLE diverged at {:?}: the dataset is separable \
                     (some entity is undefeated or winless), so no finite \
                     optimum exists; set pseudo_count > 0 to regularize",
                    runaway.join(", ")
                )));
            }

            let delta: f64 = mu
                .iter()
                .zip(&next)
                .map(|(a, b)| (a - b).abs())
                .sum::<f64>()
                / n as f64;
            mu = next;
            progress.update(it as u64 + 1);

            if delta < self.tolerance {
                converged = true;
                break;
            }
        }

        progress.finish();
        require_converged(
            converged,
            "thurstone",
            self.iterations,
            "sweeps",
            self.tolerance,
        )?;
        center(&mut mu);

        Ok(ThurstoneModel {
            params: *self,
            names: data.interner().clone(),
            scores: mu,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RankModel;

    /// Two entities, a beats b 3:1. The MLE's stationarity condition
    /// `3·φ(δ)/Φ(δ) = 1·φ(δ)/Φ(−δ)` reduces to `Φ(δ) = 3/4`, so the fitted
    /// gap must be the probit of 3/4.
    #[test]
    fn two_entity_gap_is_probit_of_win_rate() {
        let mut d = PairwiseDataset::new();
        d.push("a", "b", 3.0);
        d.push("b", "a", 1.0);
        let m = ThurstoneMosteller::default().fit(&d).unwrap();
        let s: std::collections::HashMap<_, _> = m.scores().collect();
        let gap = s["a"] - s["b"];
        assert!(
            (gap - norm_ppf(0.75)).abs() < 1e-6,
            "gap {gap} vs {}",
            norm_ppf(0.75)
        );
    }

    #[test]
    fn transitive_data_recovers_order() {
        let mut d = PairwiseDataset::new();
        d.push("a", "b", 4.0);
        d.push("b", "a", 2.0);
        d.push("a", "c", 4.0);
        d.push("c", "a", 1.0);
        d.push("b", "c", 2.0);
        d.push("c", "b", 1.0);
        let m = ThurstoneMosteller::default().fit(&d).unwrap();
        let order: Vec<&str> = m.sorted_scores().into_iter().map(|(n, _)| n).collect();
        assert_eq!(order, vec!["a", "b", "c"]);
    }

    /// An undefeated entity has no finite MLE; pseudo-counts restore one
    /// (and the undefeated entity still wins).
    #[test]
    fn separation_diverges_unless_regularized() {
        let mut d = PairwiseDataset::new();
        d.push("a", "b", 3.0);
        d.push("a", "c", 2.0);
        d.push("b", "c", 2.0);
        d.push("c", "b", 1.0);
        assert!(matches!(
            ThurstoneMosteller::default().fit(&d),
            Err(Error::Numeric(_))
        ));

        let algo = ThurstoneMosteller {
            pseudo_count: 0.5,
            ..Default::default()
        };
        let m = algo.fit(&d).unwrap();
        assert_eq!(m.sorted_scores()[0].0, "a");
    }

    #[test]
    fn rejects_negative_pseudo_count() {
        let mut d = PairwiseDataset::new();
        d.push("a", "b", 1.0);
        let algo = ThurstoneMosteller {
            pseudo_count: -0.5,
            ..Default::default()
        };
        assert!(matches!(algo.fit(&d), Err(Error::InvalidInput(_))));
    }

    #[test]
    fn empty_dataset_is_an_error() {
        let d = PairwiseDataset::new();
        assert!(matches!(
            ThurstoneMosteller::default().fit(&d),
            Err(Error::EmptyDataset)
        ));
    }

    #[test]
    fn scores_are_mean_centered() {
        let mut d = PairwiseDataset::new();
        d.push("a", "b", 4.0);
        d.push("b", "a", 2.0);
        d.push("a", "c", 4.0);
        d.push("c", "a", 1.0);
        d.push("b", "c", 2.0);
        d.push("c", "b", 1.0);
        let m = ThurstoneMosteller::default().fit(&d).unwrap();
        let mean = m.scores().map(|(_, s)| s).sum::<f64>() / 3.0;
        assert!(mean.abs() < 1e-12, "mean {mean}");
    }

    #[test]
    fn round_trip_is_byte_identical() {
        let mut d = PairwiseDataset::new();
        d.push("a", "b", 3.0);
        d.push("b", "a", 1.0);
        d.push("b", "c", 2.0);
        d.push("c", "b", 1.0);
        let m = ThurstoneMosteller::default().fit(&d).unwrap();

        let mut first = Vec::new();
        m.save_jsonl(&mut first).unwrap();
        let loaded = ThurstoneModel::load_jsonl(first.as_slice()).unwrap();
        let mut second = Vec::new();
        loaded.save_jsonl(&mut second).unwrap();
        assert_eq!(first, second);
    }

    /// Lopsided records are ordinary data, not separation: the fitted gap
    /// must be the probit of the win rate, with the winner on top.
    #[test]
    fn lopsided_records_fit_the_probit_gap() {
        for (wins, losses) in [(19.0, 1.0), (39.0, 1.0), (99.0, 1.0), (999.0, 1.0)] {
            let mut d = PairwiseDataset::new();
            d.push("a", "b", wins);
            d.push("b", "a", losses);
            let m = ThurstoneMosteller::default().fit(&d).unwrap();
            let s: std::collections::HashMap<_, _> = m.scores().collect();
            let want = norm_ppf(f64::from(wins) / f64::from(wins + losses));
            let gap = s["a"] - s["b"];
            assert!(
                (gap - want).abs() < 1e-4,
                "{wins}:{losses} gap {gap} vs {want}"
            );
        }
    }

    /// Separation is not only "someone is undefeated": here everyone has a
    /// win and a loss, but {a, b} never lose to {c, d}.
    #[test]
    fn group_separation_is_detected() {
        let mut d = PairwiseDataset::new();
        for (w, l) in [
            ("a", "b"),
            ("b", "a"),
            ("c", "d"),
            ("d", "c"),
            ("a", "c"),
            ("b", "d"),
        ] {
            d.push(w, l, 1.0);
        }
        let err = ThurstoneMosteller::default().fit(&d).unwrap_err();
        assert!(matches!(err, Error::Numeric(_)), "{err}");
    }
}
