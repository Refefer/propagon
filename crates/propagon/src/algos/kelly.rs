//! Kelly-criterion stake sizing (`docs/algorithms.md` §14.4).
//!
//! The *act-on-value* layer: given a calibrated win probability and the odds on
//! offer, return the fraction of bankroll that maximizes long-run growth. These
//! are free functions over plain numbers (a probability from any ranker, the
//! market's net decimal odds), not a [`RankModel`](crate::RankModel) — Kelly is
//! a decision rule, not a ranker.
//!
//! Conventions: `b` is the **net** decimal odds (profit per unit staked on a
//! win, i.e. `decimal_odds − 1`); a winning unit stake returns `1 + b`, a losing
//! one returns `0`. `p` is the win probability and `q = 1 − p`.
//!
//! References: [Kelly 1956]; [Breiman 1961]; Thorp, *The Kelly Criterion in
//! Blackjack, Sports Betting, and the Stock Market*. Worked values are pinned in
//! `tests/reference.rs`.

use crate::error::{Error, Result};
use crate::mathx::cholesky_solve;

/// The growth-optimal stake fraction for a single bet.
///
/// `f* = (b·p − q) / b = (p(b + 1) − 1) / b`, where `b` is the net decimal odds
/// and `q = 1 − p`. A non-positive edge yields `0.0` (do not bet) rather than a
/// negative stake. Errors on `p ∉ [0, 1]` or `b ≤ 0` (or non-finite inputs).
pub fn kelly_fraction(p: f64, b: f64) -> Result<f64> {
    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
        return Err(Error::InvalidInput(format!(
            "kelly: probability must be in [0, 1], got {p}"
        )));
    }
    if !b.is_finite() || b <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "kelly: net decimal odds must be positive, got {b}"
        )));
    }
    let f = (p * (b + 1.0) - 1.0) / b;
    Ok(f.max(0.0))
}

/// `λ · f*` — fractional Kelly, the standard hedge against an *estimated* `p`.
///
/// `λ ∈ {½, ¼}` are common; `λ` outside `[0, 1]` is allowed (the caller owns the
/// risk) but `λ < 0` is rejected as nonsensical. Same input validation as
/// [`kelly_fraction`].
pub fn fractional_kelly(p: f64, b: f64, lambda: f64) -> Result<f64> {
    if !lambda.is_finite() || lambda < 0.0 {
        return Err(Error::InvalidInput(format!(
            "kelly: fraction must be non-negative, got {lambda}"
        )));
    }
    Ok(lambda * kelly_fraction(p, b)?)
}

/// One simultaneous betting opportunity: win probability `p` at net decimal
/// odds `b` (win returns `1 + b` per unit, loss returns `0`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Opportunity {
    /// Win probability, in `[0, 1]`.
    pub p: f64,
    /// Net decimal odds (profit per unit on a win), `> 0`.
    pub b: f64,
}

/// Largest portfolio the joint-outcome enumeration will handle (`2^K` terms).
pub const MAX_PORTFOLIO_BETS: usize = 12;

/// Growth-optimal stakes for several **independent**, simultaneous bets sharing
/// one bankroll.
///
/// Maximizes `E[log(1 + Σₖ fₖ Xₖ)]` over `fₖ ≥ 0, Σ fₖ ≤ 1`, where `Xₖ` is bet
/// `k`'s net return (`+bₖ` on a win, `−1` on a loss), with the expectation
/// taken over the `2^K` joint win/lose outcomes (independence).
///
/// The constraints are removed before any iteration, so the solve itself is
/// an unconstrained concave maximization:
///
/// - A **sure bet** (`p = 1`) dominates idle cash, so the best one takes
///   whatever the risky bets leave and every other bet is re-priced against
///   it: net odds become `(1 + b) / (1 + b*) − 1`. Lesser sure bets get `0`.
/// - A bet with **no positive edge** (after that re-pricing) gets `0`: by
///   independence its marginal growth at zero stake is `E[X]·E[1/W] ≤ 0`.
/// - What remains has `0 < p < 1` and a positive edge, so every stake is
///   strictly positive and the all-lose outcome keeps `Σ f < 1`: the optimum
///   is interior, and damped Newton finds it.
///
/// For bets whose individual Kelly stakes are small the result is close to the
/// per-bet [`kelly_fraction`], always a little below it.
///
/// Errors on more than [`MAX_PORTFOLIO_BETS`] opportunities (the `2^K` blow-up;
/// decouple eventwise instead), an empty slice, any invalid `(p, b)`, or a
/// solve that fails to converge.
pub fn portfolio_kelly(opps: &[Opportunity]) -> Result<Vec<f64>> {
    if opps.is_empty() {
        return Err(Error::InvalidInput("kelly: no opportunities".into()));
    }

    if opps.len() > MAX_PORTFOLIO_BETS {
        return Err(Error::InvalidInput(format!(
            "kelly: {} opportunities exceeds the {MAX_PORTFOLIO_BETS}-bet enumeration cap; \
             decouple independent events and size them separately",
            opps.len()
        )));
    }

    for o in opps {
        // Reuse the single-bet validation (ignore the value, keep the checks).
        kelly_fraction(o.p, o.b)?;
    }

    let sure = best_sure_bet(opps);
    let riskless_return = sure.map_or(1.0, |i| 1.0 + opps[i].b);

    let mut slots = Vec::new();
    let mut risky = Vec::new();
    for (i, o) in opps.iter().enumerate() {
        let b = (1.0 + o.b) / riskless_return - 1.0;
        if o.p < 1.0 && o.p * (b + 1.0) > 1.0 {
            slots.push(i);
            risky.push(Opportunity { p: o.p, b });
        }
    }

    let stakes = solve_interior(&risky)?;
    let mut f = vec![0.0; opps.len()];
    for (&i, &stake) in slots.iter().zip(&stakes) {
        f[i] = stake;
    }

    if let Some(i) = sure {
        f[i] = (1.0 - stakes.iter().sum::<f64>()).max(0.0);
    }
    Ok(f)
}

/// Index of the sure bet (`p = 1`) with the largest net odds, if any; ties go
/// to the first, since any split between equal sure bets grows the same.
fn best_sure_bet(opps: &[Opportunity]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for (i, o) in opps.iter().enumerate() {
        if o.p < 1.0 {
            continue;
        }

        best = match best {
            Some(j) if opps[j].b >= o.b => Some(j),
            _ => Some(i),
        };
    }
    best
}

/// Maximizes the joint log-growth for bets that all have `0 < p < 1` and a
/// positive edge, where the optimum is known to be strictly interior.
///
/// Damped Newton from `f = 0`: each iteration solves `(−H) d = ∇J` by Cholesky
/// (the Hessian is negative definite because every joint outcome has positive
/// probability) and backtracks along `d` until the point keeps every outcome's
/// wealth positive and satisfies the Armijo condition ([`backtrack`]). Stops
/// when the Newton step — itself the estimate of the remaining error in the
/// stakes — falls below `STEP_TOL`. Running out of iterations or failing the
/// line search is reported as [`Error::Numeric`] rather than returning a
/// stake vector that is not optimal.
fn solve_interior(opps: &[Opportunity]) -> Result<Vec<f64>> {
    const MAX_ITER: usize = 200;
    const STEP_TOL: f64 = 1e-12;
    const TRUST_FULL_STEP: f64 = 1e-6;

    let k = opps.len();
    let mut f = vec![0.0; k];
    if k == 0 {
        return Ok(f);
    }

    for _ in 0..MAX_ITER {
        let Some(at) = Growth::eval(opps, &f) else {
            return Err(Error::Numeric(
                "kelly: portfolio objective left the feasible region".into(),
            ));
        };
        let mut neg_hess = at.neg_hess.clone();
        let mut dir = at.grad.clone();
        cholesky_solve(&mut neg_hess, &mut dir, k).map_err(|e| {
            Error::Numeric(format!(
                "kelly: portfolio Hessian is singular (pivot {:e} at bet {})",
                e.pivot, e.row
            ))
        })?;

        let size = dir.iter().fold(0.0f64, |m, d| m.max(d.abs()));
        if size < STEP_TOL {
            return Ok(clamp_stakes(f));
        }

        // Close to the optimum the objective changes by less than its own
        // rounding error, so an Armijo test on `J` can no longer tell a good
        // step from none. Newton is in its quadratic regime there: take the
        // full step.
        f = match size < TRUST_FULL_STEP {
            true => f.iter().zip(&dir).map(|(fi, d)| fi + d).collect(),
            false => backtrack(opps, &f, &dir, &at)?,
        };
    }

    Err(Error::Numeric(format!(
        "kelly: portfolio solve did not converge in {MAX_ITER} Newton steps"
    )))
}

/// Backtracking line search along the Newton direction `dir` from `f`.
///
/// Halves the step until every outcome's wealth stays positive and the
/// objective rises by the Armijo fraction of what the gradient predicts.
/// Errors if no such step exists within `MAX_HALVINGS` halvings, which for
/// an ascent direction on a concave objective means the numbers have broken
/// down rather than that the search needs longer.
fn backtrack(opps: &[Opportunity], f: &[f64], dir: &[f64], at: &Growth) -> Result<Vec<f64>> {
    const MAX_HALVINGS: usize = 60;
    const ARMIJO: f64 = 1e-4;

    let slope: f64 = at.grad.iter().zip(dir).map(|(g, d)| g * d).sum();
    let mut t = 1.0;
    for _ in 0..MAX_HALVINGS {
        let trial: Vec<f64> = f.iter().zip(dir).map(|(fi, d)| fi + t * d).collect();
        if let Some(j) = Growth::value(opps, &trial)
            && j >= at.value + ARMIJO * t * slope
        {
            return Ok(trial);
        }
        t *= 0.5;
    }

    Err(Error::Numeric(
        "kelly: portfolio line search stalled before reaching the optimum".into(),
    ))
}

/// Removes the rounding-level negatives a converged interior solve can leave
/// on a stake whose optimum is a hair above zero.
fn clamp_stakes(f: Vec<f64>) -> Vec<f64> {
    f.into_iter().map(|x| x.max(0.0)).collect()
}

/// The joint log-growth objective `J(f) = Σ_ω P(ω) ln W(ω)` at one stake
/// vector, with its gradient and the negated Hessian (row-major, `K × K`).
struct Growth {
    value: f64,
    grad: Vec<f64>,
    neg_hess: Vec<f64>,
}

impl Growth {
    /// Evaluates `J`, `∇J` and `−∇²J` over the `2^K` joint outcomes.
    ///
    /// With `xᵢ(ω)` the net return of bet `i` in outcome `ω`,
    /// `∇J = Σ P·x/W` and `−∇²J = Σ P·x·xᵀ/W²`. Returns `None` if any
    /// outcome's wealth is non-positive (`ln` undefined): the caller treats
    /// that as infeasible and backs off.
    fn eval(opps: &[Opportunity], f: &[f64]) -> Option<Self> {
        let k = opps.len();
        let mut value = 0.0;
        let mut grad = vec![0.0; k];
        let mut neg_hess = vec![0.0; k * k];
        let mut returns = vec![0.0; k];

        for mask in 0u32..(1u32 << k) {
            let (prob, w) = outcome(opps, f, mask, &mut returns);
            if w <= 0.0 {
                return None;
            }
            value += prob * w.ln();

            for i in 0..k {
                grad[i] += prob * returns[i] / w;
                for j in 0..=i {
                    neg_hess[i * k + j] += prob * returns[i] * returns[j] / (w * w);
                }
            }
        }

        Some(Self {
            value,
            grad,
            neg_hess,
        })
    }

    /// `J` alone, for line-search trials; `None` when infeasible.
    fn value(opps: &[Opportunity], f: &[f64]) -> Option<f64> {
        let mut returns = vec![0.0; opps.len()];
        let mut value = 0.0;
        for mask in 0u32..(1u32 << opps.len()) {
            let (prob, w) = outcome(opps, f, mask, &mut returns);
            if w <= 0.0 {
                return None;
            }
            value += prob * w.ln();
        }
        Some(value)
    }
}

/// Probability and wealth multiplier of the joint outcome `mask` (bit `i` set
/// means bet `i` wins), writing each bet's net return into `returns`.
fn outcome(opps: &[Opportunity], f: &[f64], mask: u32, returns: &mut [f64]) -> (f64, f64) {
    let mut prob = 1.0;
    let mut w = 1.0;
    for (i, o) in opps.iter().enumerate() {
        let won = (mask >> i) & 1 == 1;
        prob *= if won { o.p } else { 1.0 - o.p };
        returns[i] = if won { o.b } else { -1.0 };
        w += f[i] * returns[i];
    }
    (prob, w)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_bet_closed_forms() {
        // Even money, 60% edge: f* = 0.2 (the canonical Kelly example).
        assert!((kelly_fraction(0.6, 1.0).unwrap() - 0.2).abs() < 1e-12);
        // No edge or negative edge ⇒ no bet.
        assert_eq!(kelly_fraction(0.5, 1.0).unwrap(), 0.0);
        assert_eq!(kelly_fraction(0.4, 1.0).unwrap(), 0.0);
        // Longer odds.
        assert!((kelly_fraction(0.6, 2.0).unwrap() - 0.4).abs() < 1e-12);
    }

    #[test]
    fn fractional_halves_the_stake() {
        assert!((fractional_kelly(0.6, 1.0, 0.5).unwrap() - 0.1).abs() < 1e-12);
    }

    #[test]
    fn rejects_bad_inputs() {
        assert!(kelly_fraction(1.5, 1.0).is_err());
        assert!(kelly_fraction(0.6, 0.0).is_err());
        assert!(fractional_kelly(0.6, 1.0, -0.1).is_err());
        assert!(portfolio_kelly(&[]).is_err());
    }

    #[test]
    fn portfolio_reduces_to_single_bet() {
        for (p, b) in [(0.6, 1.0), (0.55, 2.0), (0.7, 0.5)] {
            let one = portfolio_kelly(&[Opportunity { p, b }]).unwrap();
            assert!(
                (one[0] - kelly_fraction(p, b).unwrap()).abs() < 1e-7,
                "{p},{b}"
            );
        }
    }

    #[test]
    fn portfolio_is_optimal_and_shrinks_stakes() {
        // Two independent small-edge bets. Settled simultaneously, the joint
        // log-objective couples them, so each optimal stake is no larger than
        // its standalone Kelly fraction (diversification shrinks stakes).
        let opps = [
            Opportunity { p: 0.55, b: 1.0 },
            Opportunity { p: 0.50, b: 3.0 },
        ];
        let f = portfolio_kelly(&opps).unwrap();
        for (fi, o) in f.iter().zip(&opps) {
            let solo = kelly_fraction(o.p, o.b).unwrap();
            assert!(*fi >= 0.0 && *fi <= solo + 1e-9, "fi={fi}, solo={solo}");
        }
        // It beats the naive eventwise allocation in expected log-growth, and
        // the interior optimum has a (near-)zero gradient.
        let eventwise: Vec<f64> = opps
            .iter()
            .map(|o| kelly_fraction(o.p, o.b).unwrap())
            .collect();
        let at = Growth::eval(&opps, &f).unwrap();
        let j_event = Growth::value(&opps, &eventwise).unwrap();
        assert!(
            at.value + 1e-12 >= j_event,
            "opt {} vs eventwise {j_event}",
            at.value
        );
        let gnorm = at.grad.iter().map(|g| g * g).sum::<f64>().sqrt();
        assert!(gnorm < 1e-9, "gradient norm {gnorm}");
    }

    /// Largest gradient entry at `f`: zero at an interior optimum.
    fn max_grad(opps: &[Opportunity], f: &[f64]) -> f64 {
        let at = Growth::eval(opps, f).unwrap();
        at.grad.iter().fold(0.0f64, |m, g| m.max(g.abs()))
    }

    #[test]
    fn strong_bets_reach_the_optimum_near_the_cap() {
        // Three 90% bets at 2:1 want almost the whole bankroll; the optimum
        // sits just inside the cap at 0.33279 each.
        let opps = [Opportunity { p: 0.9, b: 2.0 }; 3];
        let f = portfolio_kelly(&opps).unwrap();
        for fi in &f {
            assert!((fi - 0.33279).abs() < 1e-5, "{f:?}");
        }
        assert!(f.iter().sum::<f64>() < 1.0);
        assert!(max_grad(&opps, &f) < 1e-6, "grad {}", max_grad(&opps, &f));
    }

    #[test]
    fn full_size_portfolio_converges() {
        let opps: Vec<Opportunity> = (0..MAX_PORTFOLIO_BETS)
            .map(|i| Opportunity {
                p: 0.52 + 0.03 * i as f64,
                b: 1.0 + 0.25 * i as f64,
            })
            .collect();
        let f = portfolio_kelly(&opps).unwrap();
        assert!(f.iter().all(|x| *x > 0.0) && f.iter().sum::<f64>() < 1.0);
        assert!(max_grad(&opps, &f) < 1e-6, "grad {}", max_grad(&opps, &f));
    }

    #[test]
    fn varied_portfolios_all_reach_a_stationary_point() {
        // A fixed LCG sweep over sizes, odds and probabilities up to 0.9999,
        // where the optimum crowds the bankroll cap.
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut unit = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };

        for case in 0..300 {
            let k = 1 + case % 6;
            let opps: Vec<Opportunity> = (0..k)
                .map(|_| {
                    let b = 0.05 + 6.0 * unit();
                    let fair = 1.0 / (b + 1.0);
                    let p = fair + (0.9999 - fair) * unit().powi(2);
                    Opportunity { p, b }
                })
                .collect();
            let f = portfolio_kelly(&opps).unwrap();
            assert!(f.iter().all(|x| *x >= 0.0) && f.iter().sum::<f64>() < 1.0);
            // Scale-free stationarity: the Newton step back from `f` is nil.
            let at = Growth::eval(&opps, &f).unwrap();
            let (mut h, mut d) = (at.neg_hess.clone(), at.grad.clone());
            cholesky_solve(&mut h, &mut d, k).unwrap();
            assert!(d.iter().all(|x| x.abs() < 1e-9), "case {case}: {opps:?}");
        }
    }

    #[test]
    fn edgeless_bets_get_nothing() {
        let opps = [
            Opportunity { p: 0.6, b: 1.0 },
            Opportunity { p: 0.4, b: 1.0 },
            Opportunity { p: 0.0, b: 5.0 },
            Opportunity { p: 0.5, b: 1.0 },
        ];
        let f = portfolio_kelly(&opps).unwrap();
        assert!((f[0] - 0.2).abs() < 1e-9, "{f:?}");
        assert_eq!(&f[1..], &[0.0, 0.0, 0.0]);
    }

    #[test]
    fn sure_bet_takes_the_remaining_bankroll() {
        // The better sure bet (b = 0.5) is the riskless asset: the lesser one
        // gets nothing and the risky bet is sized against a 1.5x cash return,
        // i.e. at net odds 4/1.5 − 1 = 5/3 ⇒ f = (0.6·8/3 − 1)/(5/3) = 0.36.
        let opps = [
            Opportunity { p: 1.0, b: 0.2 },
            Opportunity { p: 0.6, b: 3.0 },
            Opportunity { p: 1.0, b: 0.5 },
        ];
        let f = portfolio_kelly(&opps).unwrap();
        assert_eq!(f[0], 0.0);
        assert!((f[1] - 0.36).abs() < 1e-9, "{f:?}");
        assert!((f[2] - 0.64).abs() < 1e-9, "{f:?}");

        // A risky bet that pays less than the sure one is not worth taking.
        let opps = [
            Opportunity { p: 1.0, b: 1.0 },
            Opportunity { p: 0.9, b: 1.1 },
        ];
        assert_eq!(portfolio_kelly(&opps).unwrap(), vec![1.0, 0.0]);
    }
}
