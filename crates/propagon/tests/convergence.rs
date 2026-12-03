//! Convergence tests: datasets whose correct answer is known exactly, so a
//! fitter that stops early, stalls, or settles on the wrong point is caught.
//!
//! Two kinds of dataset, each with an answer that does not come from this
//! codebase:
//!
//! - **Noise-free records.** If every compared pair's win fraction equals
//!   the model's probability at some strengths θ, the likelihood's score
//!   equations hold at θ, and on a connected graph the maximum is unique
//!   (Zermelo 1929; Ford 1957) — so θ *is* the maximum-likelihood fit, on
//!   any topology. The topologies are chosen to be hard: a ring (long
//!   diameter, information travels one hop per sweep), a star (everything
//!   passes through one entity), and a chain with 2:1 records per link (a
//!   tree, where each link's fitted odds must equal its observed odds, and a
//!   strength range of 2^29).
//! - **Records with no finite optimum** (Ford's condition fails): a fitter
//!   must say so, not return a number.
//!
//! Assumes row weights may be fractional, which is what makes exact
//! noise-free records expressible. Weights are stored as `f32`, so the
//! records match the model to about 1e-7 and the tolerances allow for it.
//!
//! Gotcha: tests marked `#[ignore]` are, with one slow exception labelled as
//! such, **known failures** kept as executable bug reports — each names the
//! defect it exposes. Run them with
//! `cargo test --test convergence -- --ignored`; one that starts passing
//! should lose its `#[ignore]`.
//!
//! Per AGENTS.md rule 7, integration tests are not exempt from the
//! unwrap/expect denies: every test propagates errors via `Result`.

use std::collections::HashMap;

use propagon::algos::{
    BradleyTerryLR, BradleyTerryMM, EsRum, ILsr, Lsr, RankCentrality, RumMode, RumSearch,
    ThurstoneMosteller,
};
use propagon::{PairwiseDataset, RankModel, Ranker};

type TestResult = Result<(), Box<dyn std::error::Error>>;

/// How a fitter reports a strength, relative to the model's natural
/// parameter θ (log-strength for Bradley-Terry, the μ scale for Thurstone).
#[derive(Clone, Copy)]
enum Scale {
    /// The score is θ itself, up to an additive constant.
    Natural,
    /// The score is `exp(θ)`, up to a multiplicative constant.
    Strength,
    /// The score is `2θ`, up to an additive constant (ES-RUM with every σ
    /// pinned to 1: a matchup's spread is σ_i + σ_j = 2).
    Doubled,
}

/// A comparison graph with a true parameter per entity.
struct Design {
    theta: Vec<f64>,
    /// Compared pairs, as indices into `theta`.
    edges: Vec<(usize, usize)>,
}

impl Design {
    /// Every pair of 8 entities, unevenly spaced.
    fn complete() -> Self {
        let theta = vec![-1.2, -0.5, -0.1, 0.0, 0.3, 0.9, 1.4, 2.0];
        let edges = (0..theta.len())
            .flat_map(|i| (0..i).map(move |j| (i, j)))
            .collect();
        Self { theta, edges }
    }

    /// A hub compared with 20 others that never meet each other.
    fn star() -> Self {
        let mut theta = vec![0.0];
        theta.extend((1..=20).map(|k| 0.2 * f64::from(k) - 2.0));
        let edges = (1..=20).map(|k| (0, k)).collect();
        Self { theta, edges }
    }

    /// 40 entities, each compared only with its two neighbours.
    fn ring() -> Self {
        let n = 40;
        let theta = (0..n)
            .map(|k| 1.5 * (std::f64::consts::TAU * k as f64 / n as f64).sin())
            .collect();
        let edges = (0..n).map(|k| (k, (k + 1) % n)).collect();
        Self { theta, edges }
    }

    /// 30 entities in a line; each beats the one below it at odds of 2:1,
    /// so strengths span a factor of 2^29.
    fn chain() -> Self {
        let theta = (0..30).map(|k| f64::from(k) * 2f64.ln()).collect();
        let edges = (0..29).map(|k| (k + 1, k)).collect();
        Self { theta, edges }
    }

    fn name(idx: usize) -> String {
        format!("p{idx:03}")
    }

    /// Ten games per compared pair, split exactly as `link(θ_i, θ_j)` says.
    fn records(&self, link: fn(f64, f64) -> f64) -> PairwiseDataset {
        let mut d = PairwiseDataset::new();

        for &(i, j) in &self.edges {
            let p = link(self.theta[i], self.theta[j]);
            d.push(&Self::name(i), &Self::name(j), (10.0 * p) as f32);
            d.push(&Self::name(j), &Self::name(i), (10.0 * (1.0 - p)) as f32);
        }

        d
    }

    /// Largest gap between a fitted and a true parameter, once both are
    /// centred (the models fix location only by convention).
    fn max_error<M: RankModel>(&self, model: &M, scale: Scale) -> Result<f64, String> {
        let scores: HashMap<&str, f64> = model.scores().collect();
        let fitted = (0..self.theta.len())
            .map(|idx| {
                let name = Self::name(idx);
                let raw = *scores
                    .get(name.as_str())
                    .ok_or(format!("{name} missing from the fit"))?;
                Ok(match scale {
                    Scale::Natural => raw,
                    Scale::Strength => raw.ln(),
                    Scale::Doubled => raw / 2.0,
                })
            })
            .collect::<Result<Vec<f64>, String>>()?;

        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let (fit_mean, true_mean) = (mean(&fitted), mean(&self.theta));

        Ok(fitted
            .iter()
            .zip(&self.theta)
            .map(|(f, t)| ((f - fit_mean) - (t - true_mean)).abs())
            .fold(0.0, f64::max))
    }
}

/// The four hard topologies, with a label for failure messages.
fn designs() -> [(&'static str, Design); 4] {
    [
        ("complete", Design::complete()),
        ("star", Design::star()),
        ("ring", Design::ring()),
        ("chain", Design::chain()),
    ]
}

/// Bradley-Terry: `P(i beats j) = 1 / (1 + exp(θ_j − θ_i))`.
fn logistic(a: f64, b: f64) -> f64 {
    1.0 / (1.0 + (b - a).exp())
}

/// Thurstone-Mosteller: `P(i beats j) = Φ(θ_i − θ_j)`. Φ comes from the
/// Maclaurin series of erf, which is exact to rounding for the gaps used
/// here (|θ_i − θ_j| < 2) and shares no code with the library.
fn probit(a: f64, b: f64) -> f64 {
    let x = (a - b) / std::f64::consts::SQRT_2;
    let mut term = x;
    let mut sum = x;

    for n in 1..80 {
        term *= -x * x / f64::from(n);
        sum += term / f64::from(2 * n + 1);
    }

    0.5 * (1.0 + 2.0 / std::f64::consts::PI.sqrt() * sum)
}

/// Asserts that `fit` recovers every design's parameters to `tolerance`.
fn assert_recovers<M: RankModel>(
    label: &str,
    link: fn(f64, f64) -> f64,
    scale: Scale,
    tolerance: f64,
    fit: impl Fn(&PairwiseDataset) -> propagon::Result<M>,
) -> TestResult {
    for (name, design) in designs() {
        let model = fit(&design.records(link)).map_err(|e| format!("{label} on {name}: {e}"))?;
        let err = design.max_error(&model, scale)?;
        assert!(
            err < tolerance,
            "{label} on {name}: off by {err:.3e} (limit {tolerance:.0e})"
        );
    }

    Ok(())
}

/// ES-RUM with no regularization and every σ pinned: the pure
/// Thurstone-Mosteller likelihood, so noise-free probit records pin its
/// answer.
fn pure_es_rum(search: RumSearch, passes: usize) -> EsRum {
    EsRum {
        mode: RumMode::FixedSigma,
        search,
        passes,
        gamma: 0.0,
        sigma_shrinkage: 0.0,
        virtual_games: 0.0,
        ..Default::default()
    }
}

#[test]
fn bradley_terry_mm_reaches_the_optimum() -> TestResult {
    let algo = BradleyTerryMM {
        iterations: 200_000,
        tolerance: 1e-12,
        ..Default::default()
    };
    assert_recovers("bt-mm", logistic, Scale::Strength, 1e-5, |d| algo.fit(d))
}

/// At its default budget the MM fit is already close on every topology.
#[test]
fn bradley_terry_mm_defaults_are_close() -> TestResult {
    let algo = BradleyTerryMM::default();
    assert_recovers("bt-mm defaults", logistic, Scale::Strength, 2e-3, |d| {
        algo.fit(d)
    })
}

#[test]
fn rank_centrality_reaches_the_optimum() -> TestResult {
    let algo = RankCentrality {
        iterations: 400_000,
        ..Default::default()
    };
    assert_recovers("rank-centrality", logistic, Scale::Strength, 1e-3, |d| {
        algo.fit(d)
    })
}

#[test]
fn thurstone_reaches_the_optimum() -> TestResult {
    let algo = ThurstoneMosteller {
        iterations: 50_000,
        ..Default::default()
    };
    assert_recovers("thurstone", probit, Scale::Natural, 1e-4, |d| algo.fit(d))
}

#[test]
fn es_rum_natural_search_reaches_the_optimum() -> TestResult {
    let algo = pure_es_rum(RumSearch::Natural, 1500);
    assert_recovers("es-rum natural", probit, Scale::Doubled, 2e-2, |d| {
        algo.fit(d)
    })
}

/// Logistic SGD reaches the maximum only with its shrinkage off: the
/// default `decay` pulls every score toward zero, so the default fit is a
/// (lightly) penalized one, not the maximum-likelihood one.
#[test]
fn bradley_terry_sgd_reaches_the_optimum_without_decay() -> TestResult {
    let algo = BradleyTerryLR {
        decay: 0.0,
        ..Default::default()
    };

    for (name, design) in [("complete", Design::complete()), ("star", Design::star())] {
        let model = algo.fit(&design.records(logistic))?;
        let err = design.max_error(&model, Scale::Natural)?;
        assert!(err < 1e-4, "bt-sgd on {name}: off by {err:.3e}");
    }

    Ok(())
}

/// The same on all four designs. It passes, but the ring and the chain
/// need hundreds of thousands of passes — the default budget of 100,000
/// errors out on both.
#[test]
#[ignore = "slow (about a minute): bt-sgd needs 400,000 passes on a ring or chain"]
fn bradley_terry_sgd_reaches_the_optimum_on_slow_graphs() -> TestResult {
    let algo = BradleyTerryLR {
        passes: 400_000,
        decay: 0.0,
        ..Default::default()
    };
    assert_recovers("bt-sgd", logistic, Scale::Natural, 1e-3, |d| algo.fit(d))
}

/// Iterated LSR converges to the Bradley-Terry maximum (Maystre &
/// Grossglauser 2015) on the well-mixed designs.
#[test]
fn iterated_lsr_reaches_the_optimum_where_it_mixes() -> TestResult {
    let algo = ILsr::default();

    for (name, design) in [("complete", Design::complete()), ("star", Design::star())] {
        let model = algo.fit(&design.records(logistic))?;
        let err = design.max_error(&model, Scale::Natural)?;
        assert!(err < 1e-5, "i-lsr on {name}: off by {err:.3e}");
    }

    Ok(())
}

/// One-shot LSR is exact on noise-free records: its chain is reversible
/// with the true strengths as stationary distribution.
#[test]
fn lsr_is_exact_where_strengths_are_comparable() -> TestResult {
    let algo = Lsr::default();

    for (name, design) in [("complete", Design::complete()), ("star", Design::star())] {
        let model = algo.fit(&design.records(logistic))?;
        let err = design.max_error(&model, Scale::Natural)?;
        assert!(err < 1e-5, "lsr on {name}: off by {err:.3e}");
    }

    Ok(())
}

/// Records where one entity never loses: Ford's condition fails and the
/// likelihood has no finite maximum.
fn undefeated() -> PairwiseDataset {
    let mut d = PairwiseDataset::new();

    for (winner, loser, count) in [
        ("champ", "a", 3.0),
        ("champ", "b", 2.0),
        ("a", "b", 2.0),
        ("b", "a", 1.0),
        ("a", "c", 2.0),
        ("c", "a", 2.0),
        ("b", "c", 1.0),
        ("c", "b", 3.0),
    ] {
        d.push(winner, loser, count);
    }

    d
}

/// Maximum-likelihood fitters with nothing to bound an undefeated entity
/// must report that no optimum exists.
#[test]
fn likelihood_fitters_refuse_an_undefeated_entity() {
    let d = undefeated();

    assert!(ThurstoneMosteller::default().fit(&d).is_err(), "thurstone");
    assert!(ILsr::default().fit(&d).is_err(), "i-lsr");
    assert!(BradleyTerryLR::default().fit(&d).is_err(), "bt-sgd");
}

// ---------------------------------------------------------------------------
// Known failures. Each is a defect these datasets expose.
// ---------------------------------------------------------------------------

/// The power method adds 1e-8 to every stationary probability each pass.
/// On the chain the weakest entity's true share is about 2e-9, so the floor
/// swamps it and the low end of the ranking is compressed (off by ~3.6 in
/// log-strength), with no error raised.
#[test]
#[ignore = "defect: lsr's 1e-8 probability floor distorts strengths spanning more than ~1e6"]
fn lsr_is_exact_on_a_wide_chain() -> TestResult {
    let design = Design::chain();
    let algo = Lsr {
        steps: 2_000_000,
        ..Default::default()
    };
    let model = algo.fit(&design.records(logistic))?;
    let err = design.max_error(&model, Scale::Natural)?;
    assert!(err < 1e-3, "lsr on chain: off by {err:.3e}");

    Ok(())
}

/// The same floor biases a slowly mixing ring (off by ~3e-3 however many
/// passes are allowed).
#[test]
#[ignore = "defect: lsr's 1e-8 probability floor biases the fit on a ring"]
fn lsr_is_exact_on_a_ring() -> TestResult {
    let design = Design::ring();
    let algo = Lsr {
        steps: 2_000_000,
        ..Default::default()
    };
    let model = algo.fit(&design.records(logistic))?;
    let err = design.max_error(&model, Scale::Natural)?;
    assert!(err < 1e-4, "lsr on ring: off by {err:.3e}");

    Ok(())
}

/// The elitist search rejects any pass that does not lower the total, and
/// on a ring it stalls far from the optimum (off by ~0.2 after 3000
/// passes) where the natural search arrives.
#[test]
#[ignore = "defect: es-rum's elitist search stalls on slow-mixing graphs"]
fn es_rum_elitist_search_reaches_the_optimum() -> TestResult {
    let algo = pure_es_rum(RumSearch::Elitist, 1500);
    assert_recovers("es-rum elitist", probit, Scale::Doubled, 2e-2, |d| {
        algo.fit(d)
    })
}

/// 200 sweeps are not enough for a 21-entity star: the default fit errors
/// out on a small, ordinary design.
#[test]
#[ignore = "defect: rank-centrality's default budget fails on a 21-entity star"]
fn rank_centrality_defaults_handle_a_star() -> TestResult {
    let design = Design::star();
    let model = RankCentrality::default().fit(&design.records(logistic))?;
    let err = design.max_error(&model, Scale::Strength)?;
    assert!(err < 1e-3, "rank-centrality on star: off by {err:.3e}");

    Ok(())
}

/// LSR and Rank Centrality return finite scores for an undefeated entity
/// (LSR about 19 log-units clear; Rank Centrality all the mass on it)
/// instead of reporting that no optimum exists.
#[test]
#[ignore = "defect: lsr and rank-centrality return scores when no finite optimum exists"]
fn spectral_fitters_refuse_an_undefeated_entity() {
    let d = undefeated();

    assert!(Lsr::default().fit(&d).is_err(), "lsr");
    assert!(
        RankCentrality::default().fit(&d).is_err(),
        "rank-centrality"
    );
}
