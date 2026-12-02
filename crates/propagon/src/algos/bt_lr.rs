//! Bradley-Terry via logistic SGD (`docs/algorithms.md` §1.1, estimation
//! variant). Bradley-Terry is exactly logistic regression on outcome
//! indicators, so plain gradient descent fits it — this is the
//! streaming-friendly, warm-startable estimator (and the offline version of
//! what Elo tracks online).
//!
//! Each period's rows are descended until the largest score change in a
//! pass drops below `tolerance`; `passes` is the budget for that, and
//! spending it is an error rather than a return of the half-fitted scores.
//! Both update orders are deterministic maps (no sampling, fixed row
//! order), so "the change per pass" is well defined.
//!
//! Gotcha: the step is the gradient of the *mean* loss, so it shrinks as
//! the dataset grows and large problems need many passes or a larger
//! `alpha`. Periods are fitted one after another from the previous
//! period's scores.

use serde::{Deserialize, Serialize};

use crate::algos::common::{impl_simple_score_model, require_converged};
use crate::dataset::PairwiseDataset;
use crate::error::{Error, Result};
use crate::interner::Interner;
use crate::parallel;
use crate::traits::{FitOptions, RankModel as _, Ranker};

/// Bradley-Terry SGD parameters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BradleyTerryLR {
    /// Budget of full passes over each period. Spending it all without
    /// meeting `tolerance` is an `Error::Numeric`, never a silent return
    /// of the last iterate.
    pub passes: usize,
    /// Stop a period once the largest absolute score change in one pass
    /// drops below this (scores are log-strengths).
    pub tolerance: f64,
    /// Learning rate.
    pub alpha: f64,
    /// L2 shrinkage applied after each pass.
    pub decay: f64,
    /// Sequential in-place updates (v1's `--thrifty`): lower memory, slightly
    /// different trajectories than the batched default.
    pub thrifty: bool,
}

impl Default for BradleyTerryLR {
    fn default() -> Self {
        Self {
            passes: 100_000,
            tolerance: 1e-8,
            alpha: 1.0,
            decay: 1e-5,
            thrifty: false,
        }
    }
}

/// Fitted Bradley-Terry SGD scores (log-strengths, zero-ish centered).
#[derive(Debug, Clone)]
pub struct BtmLrModel {
    params: BradleyTerryLR,
    names: Interner,
    scores: Vec<f64>,
}

impl_simple_score_model!(BtmLrModel, "btm-lr");

#[inline]
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

impl Ranker for BradleyTerryLR {
    type Data = PairwiseDataset;
    type Model = BtmLrModel;

    fn fit_opts(&self, data: &PairwiseDataset, opts: &FitOptions<'_>) -> Result<BtmLrModel> {
        if data.is_empty() {
            return Err(Error::EmptyDataset);
        }
        let mut scores = vec![0.0f64; data.n_entities()];
        self.run(data, &mut scores, opts)?;
        Ok(BtmLrModel {
            params: *self,
            names: data.interner().clone(),
            scores,
        })
    }

    fn fit_warm_opts(
        &self,
        data: &PairwiseDataset,
        init: &BtmLrModel,
        opts: &FitOptions<'_>,
    ) -> Result<BtmLrModel> {
        if data.is_empty() {
            return Err(Error::EmptyDataset);
        }
        let mut scores = vec![0.0f64; data.n_entities()];
        for (name, s) in init.scores() {
            if let Some(id) = data.interner().get(name) {
                scores[id as usize] = s;
            }
        }
        self.run(data, &mut scores, opts)?;
        Ok(BtmLrModel {
            params: *self,
            names: data.interner().clone(),
            scores,
        })
    }
}

impl BradleyTerryLR {
    /// Descends each period in turn, in place on `scores`, until a pass
    /// moves no score by `tolerance` or more; a period that spends the
    /// whole pass budget first fails the fit.
    fn run(&self, data: &PairwiseDataset, scores: &mut [f64], opts: &FitOptions<'_>) -> Result<()> {
        let progress = opts.progress;
        let total = (self.passes * data.n_periods()) as u64;
        progress.start("sgd passes", Some(total));
        let mut done = 0;

        // v1 processed each blank-line batch as its own training set.
        for period in data.periods() {
            let rows: Vec<(u32, u32, f64)> = data
                .period_rows(period)
                .map(|(w, l, x)| (w, l, f64::from(x)))
                .collect();
            let weight_sum: f64 = rows.iter().map(|r| r.2).sum();
            if weight_sum == 0.0 {
                continue;
            }

            let mut converged = false;
            let mut before = scores.to_vec();

            for _ in 0..self.passes {
                before.copy_from_slice(scores);

                if self.thrifty {
                    // Immediate sequential updates.
                    for &(w, l, x) in &rows {
                        let y_hat = sigmoid(scores[w as usize] - scores[l as usize]);
                        let g = self.alpha * x * (y_hat - 1.0) / weight_sum;
                        scores[w as usize] -= g;
                        scores[l as usize] += g;
                    }
                } else {
                    // Batched: gradients computed against the pass-start
                    // scores (parallel), then accumulated deterministically.
                    let frozen: &[f64] = scores;
                    let grads = parallel::par_map_indexed(rows.len(), |i| {
                        let (w, l, x) = rows[i];
                        let y_hat = sigmoid(frozen[w as usize] - frozen[l as usize]);
                        let g = self.alpha * x * (y_hat - 1.0) / weight_sum;
                        (w, l, g)
                    });
                    for (w, l, g) in grads {
                        scores[w as usize] -= g;
                        scores[l as usize] += g;
                    }
                }

                // L2 shrinkage (v1 `norm`).
                let norm = scores.iter().map(|s| s * s).sum::<f64>().sqrt();
                if norm > 0.0 {
                    let decay = self.decay;
                    parallel::par_for_each_mut(scores, |_, s| *s -= decay * *s / norm);
                }
                done += 1;
                progress.update(done);

                let change = before
                    .iter()
                    .zip(scores.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f64, f64::max);

                if change < self.tolerance {
                    converged = true;
                    break;
                }
            }

            if let Err(spent) =
                require_converged(converged, "btm-lr", self.passes, "passes", self.tolerance)
            {
                progress.finish();
                return Err(spent);
            }
        }
        progress.finish();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RankModel;

    fn data() -> PairwiseDataset {
        let mut d = PairwiseDataset::new();
        for _ in 0..5 {
            d.push("a", "b", 1.0);
            d.push("b", "c", 1.0);
        }
        d.push("c", "a", 1.0); // one upset
        d
    }

    #[test]
    fn recovers_order_and_batch_matches_thrifty_direction() {
        let batch = BradleyTerryLR::default().fit(&data()).unwrap();
        let order: Vec<&str> = batch.sorted_scores().iter().map(|e| e.0).collect();
        assert_eq!(order, vec!["a", "b", "c"]);

        let thrifty = BradleyTerryLR {
            thrifty: true,
            ..Default::default()
        }
        .fit(&data())
        .unwrap();
        let order: Vec<&str> = thrifty.sorted_scores().iter().map(|e| e.0).collect();
        assert_eq!(order, vec!["a", "b", "c"]);
    }

    /// A warm start from a converged fit is already at the fixed point, so
    /// a budget that is hopeless from cold is enough; from cold the same
    /// budget is an error rather than a barely-moved estimate.
    #[test]
    fn warm_start_continues_from_previous_scores() {
        let algo = BradleyTerryLR::default();
        let first = algo.fit(&data()).unwrap();

        let two_passes = BradleyTerryLR {
            passes: 2,
            ..Default::default()
        };
        let warm = two_passes.fit_warm(&data(), &first).unwrap();

        for ((name, a), (_, b)) in first.scores().zip(warm.scores()) {
            assert!((a - b).abs() < 1e-6, "{name}: {a} vs {b}");
        }

        let cold = two_passes.fit(&data()).unwrap_err();
        assert!(matches!(cold, Error::Numeric(_)), "{cold}");
        assert!(cold.to_string().contains("did not converge"), "{cold}");
    }

    /// A tighter tolerance only refines the answer: both stops sit on the
    /// same fixed point, to within the looser tolerance's reach.
    #[test]
    fn tolerance_controls_how_far_the_descent_runs() {
        let fit = |tolerance: f64| {
            BradleyTerryLR {
                tolerance,
                ..Default::default()
            }
            .fit(&data())
            .unwrap()
        };
        let (loose, tight) = (fit(1e-4), fit(1e-10));
        let gap = loose
            .scores()
            .zip(tight.scores())
            .map(|((_, a), (_, b))| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(gap > 0.0, "the tighter fit ran further");
        assert!(gap < 0.5, "both are near the same optimum: {gap}");
    }

    #[test]
    fn round_trip() {
        let m = BradleyTerryLR::default().fit(&data()).unwrap();
        let mut buf = Vec::new();
        m.save_jsonl(&mut buf).unwrap();
        let m2 = BtmLrModel::load_jsonl(buf.as_slice()).unwrap();
        let mut buf2 = Vec::new();
        m2.save_jsonl(&mut buf2).unwrap();
        assert_eq!(buf, buf2);
    }
}
