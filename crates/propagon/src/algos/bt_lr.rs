//! Bradley-Terry as logistic regression, fitted by L-BFGS
//! (`docs/algorithms.md` §1.1, estimation variant). Bradley-Terry is
//! exactly logistic regression on outcome indicators, so a quasi-Newton
//! solver fits it: each iteration builds a search direction from the last
//! few gradient changes (Nocedal 1980; Liu & Nocedal 1989) and backtracks
//! along it. There is no learning rate, and the iteration count barely
//! depends on the dataset size or on how well the comparison graph mixes.
//!
//! The objective is the negative log-likelihood summed over games, plus
//! `l2 / 2 · Σ sᵢ²`. Its gradient for entity `i` is "expected wins minus
//! actual wins" (plus `l2 · sᵢ`), so `tolerance` is in games: the fit stops
//! once no entity's expected win total is further than that from its
//! record. All periods are pooled into one likelihood; this is a static
//! model.
//!
//! Assumes row weights are positive game counts and no row compares an
//! entity with itself; both are checked.
//!
//! Gotchas:
//! - With `l2 = 0` the optimum exists only when the win graph is strongly
//!   connected (Ford 1957). That is checked structurally and reported up
//!   front, because the solver would otherwise "converge" to scores tens
//!   of units apart for an unbeaten or winless entity.
//! - With `l2 > 0` the objective is strictly convex on any data, including
//!   disconnected graphs: every group is then centred near zero by the
//!   penalty, so cross-group order reflects the penalty, not evidence.
//! - Near the optimum the loss changes by less than its own rounding
//!   error while the gradient is still above `tolerance`, so the line
//!   search cannot rely on the loss alone; see [`Descent::search`].

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::algos::common::{
    impl_simple_score_model, reject_self_pairs, require_connected, require_converged,
    require_positive_weights, require_strongly_connected,
};
use crate::dataset::PairwiseDataset;
use crate::error::{Error, Result};
use crate::interner::Interner;
use crate::parallel;
use crate::traits::{FitOptions, RankModel as _, Ranker};

/// Bradley-Terry by L-BFGS parameters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BradleyTerryLR {
    /// Budget of L-BFGS iterations. Spending it all without meeting
    /// `tolerance` is an `Error::Numeric`, never a silent return of the
    /// last iterate.
    pub iterations: usize,
    /// Stop once every entity's expected wins are within this many games
    /// of its actual wins (the largest gradient component).
    pub tolerance: f64,
    /// Ridge penalty `l2 / 2 · Σ sᵢ²` on the log-strengths: a Gaussian
    /// prior of variance `1 / l2` on each. Zero is the maximum-likelihood
    /// fit, which needs a strongly connected win graph.
    pub l2: f64,
    /// How many recent gradient changes shape the search direction.
    pub memory: usize,
}

impl Default for BradleyTerryLR {
    fn default() -> Self {
        Self {
            iterations: 10_000,
            tolerance: 1e-8,
            l2: 0.0,
            memory: 10,
        }
    }
}

impl BradleyTerryLR {
    /// Rejects settings and data the fit is undefined for: a penalty that
    /// is not a finite non-negative number, an empty memory, non-positive
    /// weights, self-pairs, and (without a penalty) data with no finite
    /// optimum.
    fn validate(&self, data: &PairwiseDataset) -> Result<()> {
        if data.is_empty() {
            return Err(Error::EmptyDataset);
        }

        if !(self.l2.is_finite() && self.l2 >= 0.0) {
            return Err(Error::InvalidInput(format!(
                "l2 must be finite and >= 0, got {}",
                self.l2
            )));
        }

        if self.memory == 0 {
            return Err(Error::InvalidInput("memory must be at least 1".to_string()));
        }

        require_positive_weights(data, "btm-lr")?;
        reject_self_pairs(data, "btm-lr")?;

        if self.l2 == 0.0 {
            let pairs = || data.rows().map(|(w, l, _)| (w, l));
            require_connected(data.n_entities(), pairs(), "btm-lr")?;
            require_strongly_connected(
                data.n_entities(),
                pairs(),
                "btm-lr",
                "set l2 > 0 to regularize",
            )?;
        }

        Ok(())
    }

    /// Minimises the penalised negative log-likelihood from `scores`, in
    /// place. Each iteration takes the L-BFGS direction, backtracks to an
    /// acceptable step, and records the gradient change; the fit ends when
    /// the largest gradient component drops under `tolerance`, and fails
    /// if the budget runs out or no step along steepest descent helps.
    fn run(&self, data: &PairwiseDataset, scores: &mut [f64], opts: &FitOptions<'_>) -> Result<()> {
        let objective = Objective {
            rows: data.rows().map(|(w, l, x)| (w, l, f64::from(x))).collect(),
            l2: self.l2,
        };
        let progress = opts.progress;
        progress.start("l-bfgs iterations", Some(self.iterations as u64));

        let mut descent = Descent {
            history: History::new(self.memory),
            at: objective.evaluate(scores),
        };
        let mut converged = descent.at.steepest() < self.tolerance;

        for done in 1..=self.iterations {
            if converged {
                break;
            }

            if let Err(stalled) = descent.advance(&objective, scores) {
                progress.finish();
                return Err(stalled);
            }

            progress.update(done as u64);
            converged = descent.at.steepest() < self.tolerance;
        }

        progress.finish();
        require_converged(
            converged,
            "btm-lr",
            self.iterations,
            "iterations",
            self.tolerance,
        )?;

        // Without a penalty the likelihood ignores the mean score; pin it.
        if self.l2 == 0.0 {
            let mean = scores.iter().sum::<f64>() / scores.len() as f64;
            scores.iter_mut().for_each(|s| *s -= mean);
        }

        Ok(())
    }
}

/// The penalised negative log-likelihood over the pooled rows.
struct Objective {
    /// `(winner, loser, games)`.
    rows: Vec<(u32, u32, f64)>,
    l2: f64,
}

impl Objective {
    /// The loss and its gradient at `scores`. Each row contributes
    /// `games · ln(1 + e^{-(s_w - s_l)})` and pulls its winner by
    /// `games · (σ(s_w - s_l) - 1)` (the loser by the opposite); the rows
    /// are evaluated in parallel and accumulated in row order, so the
    /// result does not depend on the thread count.
    fn evaluate(&self, scores: &[f64]) -> Point {
        let terms = parallel::par_map_indexed(self.rows.len(), |i| {
            let (w, l, x) = self.rows[i];
            let gap = scores[w as usize] - scores[l as usize];
            (x * softplus(-gap), x * (sigmoid(gap) - 1.0))
        });

        let mut loss = 0.0;
        let mut gradient = vec![0.0f64; scores.len()];

        for (&(w, l, _), (cost, pull)) in self.rows.iter().zip(terms) {
            loss += cost;
            gradient[w as usize] += pull;
            gradient[l as usize] -= pull;
        }

        for (g, s) in gradient.iter_mut().zip(scores) {
            loss += 0.5 * self.l2 * s * s;
            *g += self.l2 * s;
        }

        Point { loss, gradient }
    }
}

/// The objective's value and gradient at one score vector.
struct Point {
    loss: f64,
    gradient: Vec<f64>,
}

impl Point {
    /// The largest gradient component: how far, in games, the worst-fit
    /// entity's expected wins are from its record.
    fn steepest(&self) -> f64 {
        self.gradient.iter().fold(0.0f64, |m, g| m.max(g.abs()))
    }
}

/// The last few `(step, gradient change)` pairs, newest last, from which
/// L-BFGS builds its approximation to the inverse Hessian.
struct History {
    pairs: VecDeque<Pair>,
    capacity: usize,
}

impl History {
    fn new(capacity: usize) -> Self {
        Self {
            pairs: VecDeque::with_capacity(capacity),
            capacity,
        }
    }

    /// Records a move, dropping the oldest once full. A move with no
    /// positive curvature along it (`stepᵀ change` at rounding level) would
    /// make the approximation indefinite, so it is not recorded.
    fn record(&mut self, step: Vec<f64>, change: Vec<f64>) {
        let curvature = dot(&step, &change);

        if curvature <= 1e-12 * dot(&step, &step).sqrt() * dot(&change, &change).sqrt() {
            return;
        }

        if self.pairs.len() == self.capacity {
            self.pairs.pop_front();
        }

        self.pairs.push_back(Pair {
            step,
            change,
            rho: 1.0 / curvature,
        });
    }

    /// The descent direction `-H · gradient`, by the two-loop recursion:
    /// peel the gradient back through the recorded pairs, scale by the
    /// newest pair's curvature estimate `stepᵀchange / changeᵀchange`, and
    /// rebuild forwards. With no history this is steepest descent, scaled
    /// so the first trial step moves the scores by about one unit.
    fn direction(&self, gradient: &[f64]) -> Vec<f64> {
        let mut q = gradient.to_vec();
        let mut alphas = Vec::with_capacity(self.pairs.len());

        for pair in self.pairs.iter().rev() {
            let alpha = pair.rho * dot(&pair.step, &q);
            axpy(&mut q, -alpha, &pair.change);
            alphas.push(alpha);
        }

        let scale = match self.pairs.back() {
            Some(newest) => 1.0 / (newest.rho * dot(&newest.change, &newest.change)),
            None => 1.0 / dot(gradient, gradient).sqrt().max(1.0),
        };
        q.iter_mut().for_each(|v| *v *= scale);

        for (pair, alpha) in self.pairs.iter().zip(alphas.into_iter().rev()) {
            let beta = pair.rho * dot(&pair.change, &q);
            axpy(&mut q, alpha - beta, &pair.step);
        }

        q.iter_mut().for_each(|v| *v = -*v);
        q
    }
}

/// One accepted move: the change in scores, the change in gradient, and
/// `1 / (stepᵀ change)`.
struct Pair {
    step: Vec<f64>,
    change: Vec<f64>,
    rho: f64,
}

/// An L-BFGS run in progress: the curvature history and the objective at
/// the current scores.
struct Descent {
    history: History,
    at: Point,
}

impl Descent {
    /// Sufficient-decrease constant of the Armijo test.
    const ARMIJO: f64 = 1e-4;
    /// How much of the starting slope may remain for a step to be accepted
    /// on the slope alone.
    const SLOPE_KEPT: f64 = 0.9;
    /// Relative loss change treated as rounding noise.
    const LOSS_NOISE: f64 = 1e-13;
    /// Halvings before a direction is abandoned.
    const HALVINGS: usize = 60;

    /// Takes one step from `scores`. The L-BFGS direction is tried first;
    /// if no step along it is acceptable the history is dropped and
    /// steepest descent is tried instead. Failing that too means the fit
    /// cannot improve at working precision, which is an error.
    fn advance(&mut self, objective: &Objective, scores: &mut [f64]) -> Result<()> {
        let direction = self.history.direction(&self.at.gradient);

        if let Some(next) = self.search(objective, scores, &direction) {
            self.accept(scores, next);
            return Ok(());
        }

        self.history.pairs.clear();
        let downhill = self.history.direction(&self.at.gradient);

        match self.search(objective, scores, &downhill) {
            Some(next) => {
                self.accept(scores, next);
                Ok(())
            }
            None => Err(Error::Numeric(format!(
                "btm-lr stalled with the worst-fit entity still {:e} games from its \
                 record; loosen the tolerance",
                self.at.steepest()
            ))),
        }
    }

    /// Backtracks along `direction` from a unit step, halving until a
    /// trial point is acceptable, and returns it with its scores.
    ///
    /// A trial is accepted on the Armijo sufficient-decrease test. Close
    /// to the optimum the true decrease is smaller than the loss's own
    /// rounding error, so a trial whose loss is unchanged to rounding is
    /// also accepted when the slope along `direction` has shrunk; the
    /// objective is convex, so a smaller slope means a point nearer the
    /// line's minimum.
    fn search(
        &self,
        objective: &Objective,
        scores: &[f64],
        direction: &[f64],
    ) -> Option<(Vec<f64>, Point)> {
        let slope = dot(direction, &self.at.gradient);

        if slope.is_nan() || slope >= 0.0 {
            return None;
        }

        let noise = Self::LOSS_NOISE * self.at.loss.abs().max(1.0);
        let mut length = 1.0;

        for _ in 0..Self::HALVINGS {
            let trial: Vec<f64> = scores
                .iter()
                .zip(direction)
                .map(|(s, d)| s + length * d)
                .collect();
            let point = objective.evaluate(&trial);
            let decreased = point.loss <= self.at.loss + Self::ARMIJO * length * slope;
            let flattened = point.loss <= self.at.loss + noise
                && dot(direction, &point.gradient).abs() <= Self::SLOPE_KEPT * slope.abs();

            if decreased || flattened {
                return Some((trial, point));
            }

            length *= 0.5;
        }

        None
    }

    /// Moves to an accepted trial point and records the move's curvature.
    fn accept(&mut self, scores: &mut [f64], (trial, point): (Vec<f64>, Point)) {
        let step: Vec<f64> = trial
            .iter()
            .zip(scores.iter())
            .map(|(t, s)| t - s)
            .collect();
        let change: Vec<f64> = point
            .gradient
            .iter()
            .zip(&self.at.gradient)
            .map(|(new, old)| new - old)
            .collect();

        self.history.record(step, change);
        scores.copy_from_slice(&trial);
        self.at = point;
    }
}

/// Fitted Bradley-Terry scores (log-strengths, centred on zero).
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

/// `ln(1 + eˣ)` without overflow for large `x`.
#[inline]
fn softplus(x: f64) -> f64 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `target += factor · source`.
fn axpy(target: &mut [f64], factor: f64, source: &[f64]) {
    target
        .iter_mut()
        .zip(source)
        .for_each(|(t, s)| *t += factor * s);
}

impl Ranker for BradleyTerryLR {
    type Data = PairwiseDataset;
    type Model = BtmLrModel;

    fn fit_opts(&self, data: &PairwiseDataset, opts: &FitOptions<'_>) -> Result<BtmLrModel> {
        self.validate(data)?;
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
        self.validate(data)?;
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

    fn score(m: &BtmLrModel, name: &str) -> f64 {
        m.scores().find(|(n, _)| *n == name).unwrap().1
    }

    #[test]
    fn recovers_order() {
        let m = BradleyTerryLR::default().fit(&data()).unwrap();
        let order: Vec<&str> = m.sorted_scores().iter().map(|e| e.0).collect();
        assert_eq!(order, vec!["a", "b", "c"]);
    }

    /// One pair with a 3:1 record has the closed-form optimum
    /// `s_a - s_b = ln 3`, reported centred.
    #[test]
    fn reaches_the_closed_form_optimum() {
        let mut d = PairwiseDataset::new();
        d.push("a", "b", 3.0);
        d.push("b", "a", 1.0);

        let m = BradleyTerryLR::default().fit(&d).unwrap();
        let (a, b) = (score(&m, "a"), score(&m, "b"));
        assert!((a - b - 3.0f64.ln()).abs() < 1e-8, "gap {}", a - b);
        assert!((a + b).abs() < 1e-12, "mean {}", (a + b) / 2.0);
    }

    /// At the fit, every entity's expected wins match its record to the
    /// tolerance: that is what the stopping rule promises.
    #[test]
    fn expected_wins_match_the_record() {
        let m = BradleyTerryLR::default().fit(&data()).unwrap();
        let wins = |name: &str| match name {
            "a" | "b" => 5.0,
            _ => 1.0,
        };
        let games = [("a", "b", 5.0), ("b", "c", 5.0), ("a", "c", 1.0)];

        for name in ["a", "b", "c"] {
            let expected: f64 = games
                .iter()
                .filter(|(x, y, _)| *x == name || *y == name)
                .map(|&(x, y, n)| {
                    let other = if x == name { y } else { x };
                    n * sigmoid(score(&m, name) - score(&m, other))
                })
                .sum();
            assert!((expected - wins(name)).abs() < 1e-7, "{name}: {expected}");
        }
    }

    /// A warm start from a converged fit is already at the optimum, so it
    /// needs no iterations; from cold a one-iteration budget is an error
    /// rather than a barely-moved estimate.
    #[test]
    fn warm_start_continues_from_previous_scores() {
        let first = BradleyTerryLR::default().fit(&data()).unwrap();
        let one = BradleyTerryLR {
            iterations: 1,
            ..Default::default()
        };
        let warm = one.fit_warm(&data(), &first).unwrap();

        for ((name, a), (_, b)) in first.scores().zip(warm.scores()) {
            assert!((a - b).abs() < 1e-8, "{name}: {a} vs {b}");
        }

        let cold = one.fit(&data()).unwrap_err();
        assert!(matches!(cold, Error::Numeric(_)), "{cold}");
        assert!(cold.to_string().contains("did not converge"), "{cold}");
    }

    /// An unbeaten entity has no finite optimum: without a penalty that is
    /// reported before any iteration, and with one the fit is finite.
    #[test]
    fn penalty_bounds_an_unbeaten_entity() {
        let mut d = PairwiseDataset::new();
        d.push("a", "b", 5.0);

        let unbounded = BradleyTerryLR::default().fit(&d).unwrap_err();
        assert!(unbounded.to_string().contains("set l2 > 0"), "{unbounded}");

        let m = BradleyTerryLR {
            l2: 1e-2,
            ..Default::default()
        }
        .fit(&d)
        .unwrap();
        let (a, b) = (score(&m, "a"), score(&m, "b"));
        assert!(a - b > 1.0 && (a - b).is_finite(), "gap {}", a - b);

        // The penalised optimum balances the unmet win against the pull
        // to zero: 5·(1 - σ(a - b)) = l2·a, with b = -a.
        assert!((5.0 * (1.0 - sigmoid(a - b)) - 1e-2 * a).abs() < 1e-7);
        assert!((a + b).abs() < 1e-7);
    }

    /// A stronger penalty pulls the scores together.
    #[test]
    fn penalty_shrinks_the_scores() {
        let spread = |l2: f64| {
            let m = BradleyTerryLR {
                l2,
                ..Default::default()
            }
            .fit(&data())
            .unwrap();
            score(&m, "a") - score(&m, "c")
        };
        let (free, light, heavy) = (spread(0.0), spread(0.1), spread(10.0));
        assert!(free > light && light > heavy && heavy > 0.0);
    }

    #[test]
    fn disconnected_data_needs_a_penalty() {
        let mut d = PairwiseDataset::new();
        for (w, l) in [("a", "b"), ("b", "a"), ("c", "d"), ("d", "c")] {
            d.push(w, l, 1.0);
        }

        let err = BradleyTerryLR::default().fit(&d).unwrap_err();
        assert!(err.to_string().contains("disconnected"), "{err}");

        let m = BradleyTerryLR {
            l2: 1e-3,
            ..Default::default()
        }
        .fit(&d)
        .unwrap();
        assert!(m.scores().all(|(_, s)| s.abs() < 1e-8));
    }

    #[test]
    fn rejects_unusable_settings() {
        for bad in [
            BradleyTerryLR {
                l2: -1.0,
                ..Default::default()
            },
            BradleyTerryLR {
                l2: f64::NAN,
                ..Default::default()
            },
            BradleyTerryLR {
                memory: 0,
                ..Default::default()
            },
        ] {
            let err = bad.fit(&data()).unwrap_err();
            assert!(matches!(err, Error::InvalidInput(_)), "{err}");
        }
    }

    /// The history keeps only pairs with positive curvature and never more
    /// than its capacity.
    #[test]
    fn history_drops_flat_moves_and_old_pairs() {
        let mut h = History::new(2);
        h.record(vec![1.0, 0.0], vec![0.0, 1.0]);
        assert_eq!(h.pairs.len(), 0, "orthogonal move has no curvature");

        for k in 1..=3 {
            h.record(vec![f64::from(k), 0.0], vec![f64::from(k), 0.0]);
        }
        assert_eq!(h.pairs.len(), 2);
        assert_eq!(h.pairs[0].step[0], 2.0, "oldest pair was dropped");
    }

    /// On a quadratic with Hessian `diag(2, 8)`, two exact pairs along the
    /// axes make the two-loop recursion return the Newton step.
    #[test]
    fn direction_is_the_newton_step_once_curvature_is_known() {
        let mut h = History::new(4);
        h.record(vec![1.0, 0.0], vec![2.0, 0.0]);
        h.record(vec![0.0, 1.0], vec![0.0, 8.0]);

        let d = h.direction(&[2.0, 8.0]);
        assert!(
            (d[0] + 1.0).abs() < 1e-12 && (d[1] + 1.0).abs() < 1e-12,
            "{d:?}"
        );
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
