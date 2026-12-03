//! ES-RUM: random-utility model fit by evolution strategies
//! (`docs/algorithms.md` §1.5).
//!
//! Each entity gets a `(μ, σ)` pair — the mean and spread of its utility
//! distribution — so an entity can be "good but erratic". Fitting is
//! gradient-free: perturbed parameter sets are scored against the observed
//! pairwise records and blended back. [`RumSearch`] picks the strategy:
//! v1's elitist two-level ES (per-entity fine tuning plus population-level
//! steps), or a natural evolution strategy that keeps a search distribution
//! per entity and adapts its step sizes from the samples.
//!
//! The search only ever asks two things of the model, and both are
//! pluggable: [`RumDistribution`] answers "how likely is `i` to beat `j`",
//! and [`RumObjective`] answers "how badly does that prediction miss the
//! record". Neither needs a derivative, which is the point of using an
//! evolution strategy here — a family with no closed-form win probability
//! is integrated numerically and fitted the same way.
//!
//! Assumes weights are win counts: a row `(a, b, x)` is `x` wins of `a` over
//! `b`. The Gaussian family keeps v1's link — a matchup's spread is
//! `σ_i + σ_j`, not the `sqrt(σ_i² + σ_j²)` of independent Gaussians; the
//! other families use the exact probability for independent utilities.
//!
//! Identifiability caveat (v1-documented): the model is identified only up to
//! location/scale; outputs are normalized and meaningful **relatively**.
//!
//! Two regularizers keep sparse data from being overfit, and both fade as
//! an entity accumulates games: `virtual_games` gives every entity a few
//! results against an average opponent (so an undefeated entity's μ stays
//! finite), and `sigma_shrinkage` pulls each σ toward the common spread (so
//! a σ is only learned where the record supports it). Together they also
//! pin the scale the likelihood leaves free, at a typical σ of 1.
//!
//! Gotchas: the search is stochastic and runs exactly `passes` passes per
//! stage — there is no fixed point to stop on, and for the elitist search
//! the pass count also sets how fast the perturbation scale cools. Both
//! searches update every entity against the previous pass's neighbours, so
//! a pass can make the total worse; the elitist search rejects such a pass,
//! the natural one keeps going and reports the best centre it visited. With `virtual_games = 0` an
//! undefeated or winless entity has no finite likelihood optimum and only
//! the weak `gamma` penalty bounds its μ; with `sigma_shrinkage = 0` too,
//! `gamma` drives the common scale toward the σ floor.

use std::collections::HashMap;

use rand::SeedableRng;
use rand_distr::{Distribution as _, Normal};
use rand_xoshiro::Xoshiro256PlusPlus;
use serde::{Deserialize, Serialize};

use crate::dataset::PairwiseDataset;
use crate::error::{Error, Result};
use crate::interner::Interner;
use crate::mathx;
use crate::parallel;
use crate::progress::Progress;
use crate::state;
use crate::traits::{FitOptions, RankModel, Ranker};

/// Whether each entity's spread σ is learned or shared.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RumMode {
    /// Every entity gets its own learned σ (σ ≥ 1e-5).
    #[default]
    LearnedSigma,
    /// Every σ is pinned to 1 (the Thurstone-Mosteller model).
    FixedSigma,
}

/// Number of quadrature nodes for a family with no closed-form win
/// probability: enough for win probabilities good to a few thousandths.
/// The cost of such a fit grows in proportion.
const QUADRATURE_NODES: usize = 32;

/// The shape of each entity's utility noise. Every family is standardized
/// to mean 0 and standard deviation 1, so `μ` is always the mean utility
/// and `σ` its standard deviation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RumDistribution {
    /// Normal noise, with v1's closed-form link `Φ((μ_i − μ_j)/(σ_i + σ_j))`.
    #[default]
    Gaussian,
    /// Logistic noise: symmetric with heavier tails than the Gaussian.
    Logistic,
    /// Laplace (double-exponential) noise: sharply peaked with heavy tails,
    /// so results well away from an entity's mean are less surprising.
    Laplace,
    /// Gumbel noise: right-skewed, for entities whose best days are further
    /// above their mean than their worst days are below it.
    Gumbel,
}

impl RumDistribution {
    /// Scale that gives the standard logistic unit variance.
    const LOGISTIC_SCALE: f64 = 0.551_328_895_421_792_1;
    /// Scale that gives the standard Laplace unit variance.
    const LAPLACE_SCALE: f64 = std::f64::consts::FRAC_1_SQRT_2;
    /// Scale that gives the standard Gumbel unit variance.
    const GUMBEL_SCALE: f64 = 0.779_696_801_233_675_7;
    /// Euler–Mascheroni constant: the standard Gumbel's mean, subtracted so
    /// the family is centred on its mean.
    const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;

    /// CDF of the standardized family at `x`.
    fn cdf(self, x: f64) -> f64 {
        match self {
            RumDistribution::Gaussian => mathx::norm_cdf(x),
            RumDistribution::Logistic => 1.0 / (1.0 + (-x / Self::LOGISTIC_SCALE).exp()),
            RumDistribution::Laplace => {
                let tail = 0.5 * (-x.abs() / Self::LAPLACE_SCALE).exp();
                if x < 0.0 { tail } else { 1.0 - tail }
            }
            RumDistribution::Gumbel => {
                (-(-(x / Self::GUMBEL_SCALE + Self::EULER_GAMMA)).exp()).exp()
            }
        }
    }

    /// Quantile of the standardized family at probability `p ∈ (0, 1)`.
    fn quantile(self, p: f64) -> f64 {
        match self {
            RumDistribution::Gaussian => mathx::norm_ppf(p),
            RumDistribution::Logistic => Self::LOGISTIC_SCALE * (p / (1.0 - p)).ln(),
            RumDistribution::Laplace => {
                if p < 0.5 {
                    Self::LAPLACE_SCALE * (2.0 * p).ln()
                } else {
                    -Self::LAPLACE_SCALE * (2.0 * (1.0 - p)).ln()
                }
            }
            RumDistribution::Gumbel => Self::GUMBEL_SCALE * (-(-p.ln()).ln() - Self::EULER_GAMMA),
        }
    }

    /// Equal-probability quadrature nodes of the standardized family (the
    /// midpoints of `QUADRATURE_NODES` equal slices of probability), or
    /// none for a family whose win probability is closed-form.
    fn nodes(self) -> Vec<f64> {
        match self {
            RumDistribution::Gaussian => Vec::new(),
            RumDistribution::Logistic | RumDistribution::Laplace | RumDistribution::Gumbel => (0
                ..QUADRATURE_NODES)
                .map(|k| self.quantile((k as f64 + 0.5) / QUADRATURE_NODES as f64))
                .collect(),
        }
    }

    /// `P(U_a > U_b)` for independent utilities `U = μ + σ·Z`, averaging
    /// `b`'s CDF over `a`'s quadrature nodes.
    fn one_sided(self, nodes: &[f64], a: (f64, f64), b: (f64, f64)) -> f64 {
        let sum: f64 = nodes
            .iter()
            .map(|z| self.cdf((a.0 + a.1 * z - b.0) / b.1))
            .sum();
        sum / nodes.len() as f64
    }

    /// Probability that an entity at `(μ, σ) = a` beats one at `b`.
    ///
    /// Closed-form for the Gaussian. Otherwise integrated numerically from
    /// both sides and averaged, so that `P(a beats b) + P(b beats a)` is
    /// exactly 1 despite the quadrature error — each pair is scored from
    /// both entities' records and the two must agree.
    fn win_probability(self, nodes: &[f64], a: (f64, f64), b: (f64, f64)) -> f64 {
        match self {
            RumDistribution::Gaussian => mathx::norm_cdf((a.0 - b.0) / (a.1 + b.1)),
            RumDistribution::Logistic | RumDistribution::Laplace | RumDistribution::Gumbel => {
                0.5 * (self.one_sided(nodes, a, b) + 1.0 - self.one_sided(nodes, b, a))
            }
        }
    }
}

/// How a predicted win rate is scored against an observed record (lower is
/// better). The search needs no derivative, so any function of the
/// prediction and the record can stand here.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RumObjective {
    /// Negative binomial log-likelihood: the maximum-likelihood fit. An
    /// upset against a confident prediction is punished without bound.
    #[default]
    LogLikelihood,
    /// Brier score, `(outcome − rate)²` per game: also a proper scoring
    /// rule, but bounded, so a few freak results move the fit less.
    Brier,
}

impl RumObjective {
    /// Cost of predicting `rate` for a record of `wins` out of `games`.
    fn loss(self, rate: f64, wins: f64, games: f64) -> f64 {
        match self {
            RumObjective::LogLikelihood => {
                let rate = rate.clamp(RATE_FLOOR, 1.0 - RATE_FLOOR);
                -(wins * rate.ln() + (games - wins) * (1.0 - rate).ln())
            }
            RumObjective::Brier => {
                wins * (1.0 - rate) * (1.0 - rate) + (games - wins) * rate * rate
            }
        }
    }
}

/// The evolution strategy that searches for each entity's `(μ, σ)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RumSearch {
    /// v1's elitist strategy: each entity blends the best few of its
    /// perturbations and keeps the result only if its own fitness improves.
    /// One perturbation scale is shared by all entities and cools on a
    /// schedule set by `passes`.
    #[default]
    Elitist,
    /// Separable natural evolution strategy, run per entity: each keeps a
    /// Gaussian search distribution over its parameters, and every pass
    /// moves that distribution's centre and step sizes along the natural
    /// gradient estimated from rank-weighted samples. Step sizes adapt per
    /// entity and per parameter, so `alpha` is only the starting step;
    /// `individual_blend` and `population` are not used.
    Natural,
    /// The natural search with Adam on the centre: the same samples and
    /// step-size adaptation, but each entity's centre follows a running,
    /// variance-normalized average of its gradient estimates instead of
    /// the latest estimate alone. Averaging over passes damps the sampling
    /// noise of a small candidate count.
    NaturalAdam,
}

/// How many whole-policy candidates the population step tries per pass, and
/// how many of the best it blends.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RumPopulation {
    /// Scale with the data: `max(100, n^0.7)` candidates for `n` entities,
    /// blending the best tenth (at least 3).
    #[default]
    Auto,
    /// Exactly `candidates` per pass, blending the best `blend`.
    Fixed {
        /// Whole-policy perturbations scored per pass.
        candidates: usize,
        /// How many of the best are blended into the next policy.
        blend: usize,
    },
}

impl RumPopulation {
    /// `(candidates, blend)` for a problem of `n_entities`.
    fn sizes(self, n_entities: usize) -> (usize, usize) {
        match self {
            RumPopulation::Auto => {
                let candidates = ((n_entities as f64).powf(0.7).max(100.0)) as usize;
                (candidates, (candidates / 10).max(3))
            }
            RumPopulation::Fixed { candidates, blend } => (candidates, blend),
        }
    }
}

/// ES-RUM parameters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct EsRum {
    /// Whether per-entity σ is learned or pinned to 1.
    pub mode: RumMode,
    /// Shape of the utility noise.
    pub distribution: RumDistribution,
    /// How predictions are scored against the record. The regularizer
    /// defaults were tuned for the log-likelihood; the Brier score is on a
    /// smaller scale, so the same settings regularize it more strongly.
    pub objective: RumObjective,
    /// Which evolution strategy runs the search.
    pub search: RumSearch,
    /// ES passes per search stage. A fixed-sigma fit is one stage; a
    /// learned-sigma fit runs two (means with σ pinned, then means and σ
    /// together), so it costs `2 · passes`.
    pub passes: usize,
    /// Initial perturbation scale. The elitist search cools it on
    /// stagnation; the natural search adapts it per entity.
    pub alpha: f64,
    /// Perturbations of its own `(μ, σ)` each entity tries per pass.
    pub individual_candidates: usize,
    /// How many of an entity's best perturbations are blended into its
    /// next `(μ, σ)` (elitist search only).
    pub individual_blend: usize,
    /// Size of the population step that runs when per-entity tuning stalls
    /// (elitist search only).
    pub population: RumPopulation,
    /// Penalty weight on each entity's `sqrt(μ² + σ²)`, added to its
    /// negative log-likelihood.
    pub gamma: f64,
    /// Pull of each entity's σ toward the common spread: adds
    /// `sigma_shrinkage · (ln σ)²` per entity. Entities with many games
    /// overcome it, sparse ones stay near σ = 1; 0 leaves σ free.
    pub sigma_shrinkage: f64,
    /// Virtual wins — and as many losses — each entity is given against an
    /// average opponent (μ = 0, σ = 1). Keeps an undefeated or winless
    /// entity's μ finite, and fades as real games accumulate; 0 turns it
    /// off.
    pub virtual_games: f64,
    /// Entities with fewer comparisons than this are dropped from output.
    pub min_obs: usize,
    /// Pseudo-count smoothing added to every pairwise record.
    pub prior: usize,
    /// Seed for the perturbation generators (makes fits reproducible).
    pub seed: u64,
}

impl Default for EsRum {
    fn default() -> Self {
        Self {
            mode: RumMode::default(),
            distribution: RumDistribution::default(),
            objective: RumObjective::default(),
            search: RumSearch::default(),
            passes: 100,
            alpha: 1.0,
            individual_candidates: 20,
            individual_blend: 3,
            population: RumPopulation::default(),
            gamma: 1e-3,
            sigma_shrinkage: SIGMA_SHRINKAGE_DEFAULT,
            virtual_games: VIRTUAL_GAMES_DEFAULT,
            min_obs: 1,
            prior: 0,
            seed: 2019,
        }
    }
}

/// Aggregated comparison graph: `comps[i]` lists `(opponent, wins_of_i, games)`
/// as summed row weights. Kept fractional: a half-win tie is a weight of 0.5,
/// which an integer count would truncate to nothing.
type CompGraph = Vec<Vec<(usize, (f64, f64))>>;

impl EsRum {
    /// Rejects parameter values outside their documented domains (NaN
    /// included — the comparisons are written to fail on it).
    fn validate(&self) -> Result<()> {
        if !(self.alpha > 0.0 && self.alpha.is_finite()) {
            return Err(Error::InvalidInput(format!(
                "es-rum alpha must be positive, got {}",
                self.alpha
            )));
        }

        for (name, value) in [
            ("gamma", self.gamma),
            ("sigma_shrinkage", self.sigma_shrinkage),
            ("virtual_games", self.virtual_games),
        ] {
            if !(value >= 0.0 && value.is_finite()) {
                return Err(Error::InvalidInput(format!(
                    "es-rum {name} must be non-negative, got {value}"
                )));
            }
        }

        let (candidates, blend) = match self.population {
            // Auto sizes are valid by construction.
            RumPopulation::Auto => (1, 1),
            RumPopulation::Fixed { candidates, blend } => (candidates, blend),
        };
        for (name, candidates, blend) in [
            (
                "individual",
                self.individual_candidates,
                self.individual_blend,
            ),
            ("population", candidates, blend),
        ] {
            if blend == 0 || blend > candidates {
                return Err(Error::InvalidInput(format!(
                    "es-rum {name} step must blend between 1 and all of its candidates, \
                     got {blend} of {candidates}"
                )));
            }
        }

        match self.search {
            RumSearch::Elitist => {}
            // One sample cannot be ranked against anything.
            RumSearch::Natural | RumSearch::NaturalAdam => {
                if self.individual_candidates < 2 {
                    return Err(Error::InvalidInput(format!(
                        "es-rum natural search needs at least 2 individual candidates, got {}",
                        self.individual_candidates
                    )));
                }
            }
        }

        Ok(())
    }

    /// Aggregates rows into per-entity opponent records, each seeded with
    /// the `prior` pseudo-count (`prior` wins out of `2 · prior` games).
    fn build_graph(&self, data: &PairwiseDataset) -> CompGraph {
        let n = data.n_entities();
        let seed = (self.prior as f64, 2.0 * self.prior as f64);
        let mut maps: Vec<HashMap<usize, (f64, f64)>> = vec![HashMap::new(); n];

        for (w, l, x) in data.rows() {
            let margin = f64::from(x);
            let e = maps[w as usize].entry(l as usize).or_insert(seed);
            e.0 += margin;
            e.1 += margin;
            let e = maps[l as usize].entry(w as usize).or_insert(seed);
            e.1 += margin;
        }

        maps.into_iter()
            .map(|m| {
                let mut v: Vec<_> = m.into_iter().collect();
                v.sort_unstable_by_key(|e| e.0); // deterministic
                v
            })
            .collect()
    }

    /// Starting point: rank by mean win rate and place μ at normal
    /// quantiles, with every σ at the common spread of 1.
    fn initial_policy(&self, graph: &CompGraph) -> Vec<[f64; 2]> {
        let mut rates: Vec<(usize, f64)> = graph
            .iter()
            .enumerate()
            .map(|(idx, comps)| {
                let r = comps.iter().map(|(_, (w, n))| *w / n.max(1.0)).sum::<f64>()
                    / comps.len().max(1) as f64;
                (idx, r)
            })
            .collect();
        rates.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

        let mut policy = vec![[0.0, 1.0]; graph.len()];
        for (rank, (idx, _)) in rates.into_iter().enumerate() {
            policy[idx][0] = mathx::norm_ppf((rank + 1) as f64 / (policy.len() + 2) as f64);
        }
        policy
    }
}

/// Default `sigma_shrinkage`.
const SIGMA_SHRINKAGE_DEFAULT: f64 = 3.0;

/// Default `virtual_games`.
const VIRTUAL_GAMES_DEFAULT: f64 = 1.0;

/// Predicted win rates are kept this far from 0 and 1 so that an upset
/// against a near-deterministic prediction costs a large but finite
/// log-likelihood.
const RATE_FLOOR: f64 = 1e-12;

/// Which search stage a fit is in.
#[derive(Clone, Copy)]
enum Stage {
    /// Variances pinned to 1; only the means move.
    Means,
    /// Means and variances move together.
    Variances,
}

/// Which of a pass's two perturbation phases a random stream feeds.
#[derive(Clone, Copy)]
enum Phase {
    Individual,
    Group,
}

/// Derives an independent RNG seed for one `(stage, phase, pass, slot)` so
/// that no two perturbation draws in a fit share a stream.
///
/// Folds the coordinates into the base seed through the SplitMix64
/// finalizer; adding them to the seed directly would hand neighbouring
/// entities and consecutive passes the same draws.
fn stream_seed(base: u64, stage: Stage, phase: Phase, pass: usize, slot: usize) -> u64 {
    let stage = match stage {
        Stage::Means => 1,
        Stage::Variances => 2,
    };
    let phase = match phase {
        Phase::Individual => 1,
        Phase::Group => 2,
    };

    [stage, phase, pass as u64, slot as u64]
        .into_iter()
        .fold(base, |h, part| {
            let mut z = h.wrapping_add(0x9E37_79B9_7F4A_7C15).wrapping_add(part);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        })
}

fn decay_weights(k: usize) -> Vec<f64> {
    let mut w: Vec<f64> = (0..k).map(|i| 1.0 / ((i + 2) as f64).ln()).collect();
    let s: f64 = w.iter().sum();
    w.iter_mut().for_each(|x| *x /= s);
    w
}

/// Rank-based fitness shaping for a natural evolution strategy: the weight
/// of the sample ranked `k`-th best of `n` (best first).
///
/// The better half gets `ln(n/2 + 1) − ln(k)`, normalized to sum to 1, and
/// the rest nothing; `1/n` is then subtracted from all so the weights sum
/// to 0. Using ranks instead of raw fitness makes the update indifferent to
/// the objective's scale and to a single enormous loss.
fn natural_utilities(n: usize) -> Vec<f64> {
    let top = (n as f64 / 2.0 + 1.0).ln();
    let raw: Vec<f64> = (1..=n)
        .map(|rank| (top - (rank as f64).ln()).max(0.0))
        .collect();
    let total: f64 = raw.iter().sum();

    raw.into_iter()
        .map(|u| u / total - 1.0 / n as f64)
        .collect()
}

/// How a natural-search centre turns its gradient estimates into moves.
#[derive(Clone, Copy)]
enum CentreRule {
    /// Move by the latest estimate (plain separable NES, rate 1).
    Latest,
    /// Adam: move by the bias-corrected running mean of the estimates over
    /// the root of their running mean square, per parameter.
    Adam { first: [f64; 2], second: [f64; 2] },
}

impl CentreRule {
    /// Adam's decay for the running mean of the gradient.
    const BETA_FIRST: f64 = 0.9;
    /// Adam's decay for the running mean of the squared gradient.
    const BETA_SECOND: f64 = 0.999;
    /// Adam's learning rate, in units of the entity's current step size.
    const ADAM_RATE: f64 = 1.0;
    /// Keeps Adam's ratio finite when no gradient has been seen.
    const EPSILON: f64 = 1e-8;

    /// Folds the gradient estimate `gradient` for parameter `d` on pass
    /// `pass` (from 0) into the rule and returns how far the centre should
    /// move, in units of its step size.
    fn advance(&mut self, d: usize, gradient: f64, pass: usize) -> f64 {
        match self {
            CentreRule::Latest => gradient,
            CentreRule::Adam { first, second } => {
                first[d] = Self::BETA_FIRST * first[d] + (1.0 - Self::BETA_FIRST) * gradient;
                second[d] =
                    Self::BETA_SECOND * second[d] + (1.0 - Self::BETA_SECOND) * gradient * gradient;

                let seen = (pass + 1) as i32;
                let mean = first[d] / (1.0 - Self::BETA_FIRST.powi(seen));
                let mean_square = second[d] / (1.0 - Self::BETA_SECOND.powi(seen));
                Self::ADAM_RATE * mean / (mean_square.sqrt() + Self::EPSILON)
            }
        }
    }
}

/// One entity's Gaussian search distribution in the natural search: where
/// it is centred in `(μ, σ)`, how far it samples along each, and how its
/// centre follows the gradient.
#[derive(Clone, Copy)]
struct SearchDistribution {
    centre: [f64; 2],
    step: [f64; 2],
    rule: CentreRule,
}

/// One stage of the evolution-strategy search over a comparison graph.
struct Search<'a> {
    params: &'a EsRum,
    stage: Stage,
    graph: &'a CompGraph,
    /// Quadrature nodes of `params.distribution` (empty when closed-form).
    nodes: &'a [f64],
}

impl Search<'_> {
    /// The spread an entity's stored σ stands for in this stage.
    fn sigma(&self, raw: f64) -> f64 {
        match (self.stage, self.params.mode) {
            (Stage::Means, _) | (_, RumMode::FixedSigma) => 1.0,
            (Stage::Variances, RumMode::LearnedSigma) => raw.max(1e-5),
        }
    }

    /// Predicted rate at which an entity at `a` beats one at `b`.
    fn rate(&self, a: (f64, f64), b: (f64, f64)) -> f64 {
        self.params.distribution.win_probability(self.nodes, a, b)
    }

    /// Data misfit of one entity: the objective's loss on its record against
    /// each of its opponents, given everyone else's `(μ, σ)` in `all`.
    fn misfit(&self, dist: &[f64; 2], comps: &[(usize, (f64, f64))], all: &[[f64; 2]]) -> f64 {
        let own = (dist[0], self.sigma(dist[1]));

        comps
            .iter()
            .map(|(o_idx, (wins, n))| {
                let [e_mu, e_sigma] = all[*o_idx];
                let rate = self.rate(own, (e_mu, self.sigma(e_sigma)));
                self.params.objective.loss(rate, *wins, *n)
            })
            .sum()
    }

    /// Everything in an entity's fitness that is not data: the `gamma`
    /// penalty on the size of `(μ, σ)`, the pull of `ln σ` toward the
    /// common spread, and the virtual games against an average opponent.
    ///
    /// The last two are what pin the model's free scale: the data misfit is
    /// unchanged when every μ and σ is multiplied by a constant, and both
    /// terms are smallest when the typical σ is 1. The virtual games are
    /// scored like real ones, by the same distribution and objective.
    fn penalty(&self, dist: &[f64; 2]) -> f64 {
        let p = self.params;
        let (mu, sigma) = (dist[0], self.sigma(dist[1]));
        let log_sigma = sigma.ln();
        let vs_average = self.rate((mu, sigma), (0.0, 1.0));

        p.gamma * (mu * mu + sigma * sigma).sqrt()
            + p.sigma_shrinkage * log_sigma * log_sigma
            + p.objective
                .loss(vs_average, p.virtual_games, 2.0 * p.virtual_games)
    }

    /// Fitness of one entity's `(μ, σ)` with the rest held at `all` (lower
    /// is better): its data misfit plus its penalties.
    fn score(&self, dist: &[f64; 2], comps: &[(usize, (f64, f64))], all: &[[f64; 2]]) -> f64 {
        self.misfit(dist, comps, all) + self.penalty(dist)
    }

    /// The penalized misfit of a whole policy. Each pair appears in both
    /// entities' records, so the data terms are halved.
    fn score_all(&self, policy: &[[f64; 2]]) -> f64 {
        parallel::par_map_indexed(policy.len(), |idx| {
            0.5 * self.misfit(&policy[idx], &self.graph[idx], policy) + self.penalty(&policy[idx])
        })
        .into_iter()
        .sum()
    }

    /// Per-entity fine tuning (v1 `tune_indivs`): `individual_candidates`
    /// local perturbations, blend the best `individual_blend`, keep only if
    /// the entity's own fitness improves.
    fn tune_individuals(
        &self,
        policy: &[[f64; 2]],
        out: &mut [[f64; 2]],
        normal: &Normal<f64>,
        it: usize,
    ) {
        let p = self.params;
        let weights = decay_weights(p.individual_blend);
        parallel::par_for_each_mut(out, |c_idx, candidate| {
            let comps = &self.graph[c_idx];
            let seed = stream_seed(self.params.seed, self.stage, Phase::Individual, it, c_idx);
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);

            let mut grads: Vec<(f64, [f64; 2])> = (0..p.individual_candidates)
                .map(|_| {
                    let g = [
                        candidate[0] + normal.sample(&mut rng),
                        candidate[1] + normal.sample(&mut rng),
                    ];
                    (self.score(&g, comps, policy), g)
                })
                .collect();
            grads.sort_by(|a, b| a.0.total_cmp(&b.0));

            let mut next = *candidate;
            for (w, (_, g)) in weights.iter().zip(grads.iter()) {
                next[0] += w * (g[0] - candidate[0]);
                next[1] += w * (g[1] - candidate[1]);
            }

            let old = self.score(&policy[c_idx], comps, policy);
            let new = self.score(&next, comps, policy);
            *candidate = if new > old { policy[c_idx] } else { next };
        });
    }

    /// Population-level step: perturbs the whole policy `n_gradients` times
    /// and writes the blend of the best `weights.len()` into `out`.
    fn blend_population(
        &self,
        policy: &[[f64; 2]],
        out: &mut [[f64; 2]],
        normal: &Normal<f64>,
        weights: &[f64],
        n_gradients: usize,
        it: usize,
    ) {
        let mut gradients: Vec<(f64, Vec<[f64; 2]>)> =
            parallel::par_map_indexed(n_gradients, |idx| {
                let seed = stream_seed(self.params.seed, self.stage, Phase::Group, it, idx);
                let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
                let grad: Vec<[f64; 2]> = policy
                    .iter()
                    .map(|p| {
                        [
                            p[0] + normal.sample(&mut rng),
                            p[1] + normal.sample(&mut rng),
                        ]
                    })
                    .collect();
                (self.score_all(&grad), grad)
            });
        gradients.sort_by(|a, b| a.0.total_cmp(&b.0));

        for (p_idx, arr) in out.iter_mut().enumerate() {
            let base = policy[p_idx];
            let mut next = base;
            for (w, (_, g)) in weights.iter().zip(gradients.iter()) {
                next[0] += w * (g[p_idx][0] - base[0]);
                next[1] += w * (g[p_idx][1] - base[1]);
            }
            *arr = next;
        }
    }

    /// How many of `(μ, σ)` this stage searches: σ is only a free parameter
    /// once the variances are released.
    fn dimensions(&self) -> usize {
        match (self.stage, self.params.mode) {
            (Stage::Means, _) | (_, RumMode::FixedSigma) => 1,
            (Stage::Variances, RumMode::LearnedSigma) => 2,
        }
    }

    /// One natural-search pass: every entity samples its search
    /// distribution, ranks the samples by its own fitness against the
    /// previous centres in `policy`, and moves its centre and step sizes
    /// along the rank-weighted natural gradient (separable NES).
    ///
    /// With samples `x = centre + step·z`, the gradient estimate is
    /// `Σ u·z`; the centre moves by `step` times what its [`CentreRule`]
    /// makes of that, and each step size is multiplied by
    /// `exp(rate/2 · Σ u·(z² − 1))`: it grows when the good samples lie
    /// further out than chance, and shrinks when they crowd the centre.
    fn natural_pass(
        &self,
        policy: &[[f64; 2]],
        search: &mut [SearchDistribution],
        utilities: &[f64],
        it: usize,
    ) {
        let dims = self.dimensions();
        // The canonical separable-NES step-size rate for `dims` parameters.
        let step_rate = (3.0 + (dims as f64).ln()) / (5.0 * (dims as f64).sqrt());

        parallel::par_for_each_mut(search, |idx, dist| {
            let comps = &self.graph[idx];
            let seed = stream_seed(self.params.seed, self.stage, Phase::Individual, it, idx);
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);

            let mut samples: Vec<(f64, [f64; 2])> = (0..utilities.len())
                .map(|_| {
                    let mut z = [0.0; 2];
                    let mut point = dist.centre;
                    for d in 0..dims {
                        z[d] = rand_distr::StandardNormal.sample(&mut rng);
                        point[d] += dist.step[d] * z[d];
                    }
                    (self.score(&point, comps, policy), z)
                })
                .collect();
            samples.sort_by(|a, b| a.0.total_cmp(&b.0));

            for d in 0..dims {
                let (mut shift, mut spread) = (0.0, 0.0);
                for (u, (_, z)) in utilities.iter().zip(samples.iter()) {
                    shift += u * z[d];
                    spread += u * (z[d] * z[d] - 1.0);
                }
                dist.centre[d] += dist.step[d] * dist.rule.advance(d, shift, it);
                dist.step[d] *= (0.5 * step_rate * spread).exp();
            }
        });
    }

    /// Runs `passes` natural-search passes from `policy` and returns the
    /// best set of centres visited. Nothing is rejected along the way — the
    /// centres follow the estimated gradient even when a pass makes the
    /// total worse — so the best is tracked separately.
    fn run_natural(
        &self,
        policy: Vec<[f64; 2]>,
        progress: &dyn Progress,
        done: u64,
    ) -> Vec<[f64; 2]> {
        let p = self.params;
        let utilities = natural_utilities(p.individual_candidates);
        let rule = match p.search {
            RumSearch::Elitist | RumSearch::Natural => CentreRule::Latest,
            RumSearch::NaturalAdam => CentreRule::Adam {
                first: [0.0; 2],
                second: [0.0; 2],
            },
        };
        let mut search: Vec<SearchDistribution> = policy
            .iter()
            .map(|centre| SearchDistribution {
                centre: *centre,
                step: [p.alpha; 2],
                rule,
            })
            .collect();

        let mut best_loss = self.score_all(&policy);
        let mut best = policy.clone();
        let mut current = policy;

        for it in 0..p.passes {
            self.natural_pass(&current, &mut search, &utilities, it);
            for (slot, dist) in current.iter_mut().zip(search.iter()) {
                *slot = dist.centre;
            }

            let loss = self.score_all(&current);
            if loss < best_loss {
                best_loss = loss;
                best.clone_from(&current);
            }

            let mean_step =
                search.iter().map(|d| d.step[0]).sum::<f64>() / search.len().max(1) as f64;
            progress.update(done + it as u64 + 1);
            progress.message(&format!(
                "best {best_loss:0.5}, now {loss:0.5}, mean μ step {mean_step:0.3}"
            ));
        }

        best
    }

    /// Runs one stage from `policy` with the configured search and returns
    /// the best policy found, with every σ resolved to the spread it stands
    /// for.
    fn run(&self, policy: Vec<[f64; 2]>, progress: &dyn Progress, done: u64) -> Vec<[f64; 2]> {
        let mut policy = match self.params.search {
            RumSearch::Elitist => self.run_elitist(policy, progress, done),
            RumSearch::Natural | RumSearch::NaturalAdam => self.run_natural(policy, progress, done),
        };

        // The stored σ only means something through `sigma`: a pinned stage
        // lets it drift unobserved, and the next stage must not start from
        // that drift.
        for entry in &mut policy {
            entry[1] = self.sigma(entry[1]);
        }

        policy
    }

    /// Runs `passes` elitist passes from `policy` and returns the best
    /// policy found. Each pass tunes entities one by one and, when that
    /// fails to improve the total, tries a population-level step (v1's
    /// gating); a phase that fails cools its own perturbation scale.
    fn run_elitist(
        &self,
        mut policy: Vec<[f64; 2]>,
        progress: &dyn Progress,
        done: u64,
    ) -> Vec<[f64; 2]> {
        let p = self.params;
        let (n_gradients, n_children) = p.population.sizes(self.graph.len());
        let weights = decay_weights(n_children);

        let decay_rate = ((p.alpha / 100.0).ln() / p.passes as f64).exp();
        let mut last_loss = self.score_all(&policy);
        let mut sigma_group = p.alpha;
        let mut sigma_indiv = p.alpha;
        let mut new_policy = policy.clone();

        for it in 0..p.passes {
            // Sigmas stay positive (alpha > 0 was validated, decay > 0), so
            // these constructions cannot fail; the breaks degrade to "stop
            // optimizing" rather than panic if they somehow did.
            let Ok(indiv_normal) = Normal::new(0.0, sigma_indiv) else {
                break;
            };

            self.tune_individuals(&policy, &mut new_policy, &indiv_normal, it);
            let mut new_score = self.score_all(&new_policy);

            if new_score < last_loss {
                std::mem::swap(&mut policy, &mut new_policy);
                last_loss = new_score;
            } else {
                sigma_indiv *= decay_rate;
            }

            if last_loss != new_score {
                let Ok(normal) = Normal::new(0.0, sigma_group) else {
                    break;
                };
                self.blend_population(&policy, &mut new_policy, &normal, &weights, n_gradients, it);

                new_score = self.score_all(&new_policy);
                if new_score < last_loss {
                    std::mem::swap(&mut policy, &mut new_policy);
                    last_loss = new_score;
                } else {
                    sigma_group *= decay_rate;
                }
            }

            progress.update(done + it as u64 + 1);
            progress.message(&format!(
                "best {last_loss:0.5}, σ_ind {sigma_indiv:0.3}, σ_grp {sigma_group:0.3}"
            ));
        }

        policy
    }
}

impl Ranker for EsRum {
    type Data = PairwiseDataset;
    type Model = EsRumModel;

    /// Fits the means with every σ pinned to 1, then — in learned-sigma mode —
    /// frees σ and continues from there, so the variance search starts from
    /// a sensible ranking instead of from win-rate quantiles.
    fn fit_opts(&self, data: &PairwiseDataset, opts: &FitOptions<'_>) -> Result<EsRumModel> {
        if data.is_empty() {
            return Err(Error::EmptyDataset);
        }
        self.validate()?;

        let progress = opts.progress;
        let graph = self.build_graph(data);
        let stages: &[Stage] = match self.mode {
            RumMode::FixedSigma => &[Stage::Means],
            RumMode::LearnedSigma => &[Stage::Means, Stage::Variances],
        };
        progress.start("es-rum passes", Some((stages.len() * self.passes) as u64));

        let nodes = self.distribution.nodes();

        let policy = parallel::run_scoped(opts, || {
            let mut policy = self.initial_policy(&graph);
            for (idx, stage) in stages.iter().enumerate() {
                let search = Search {
                    params: self,
                    stage: *stage,
                    graph: &graph,
                    nodes: &nodes,
                };
                policy = search.run(policy, progress, (idx * self.passes) as u64);
            }
            policy
        });
        progress.finish();

        // Filter by min_obs and normalize (location/scale free).
        let keep: Vec<bool> = graph
            .iter()
            .map(|comps| comps.iter().map(|(_, (_, n))| n).sum::<f64>() >= self.min_obs as f64)
            .collect();

        let mut names = Interner::new();
        let mut entries: Vec<[f64; 2]> = Vec::new();
        for (idx, kept) in keep.iter().enumerate() {
            if !kept {
                continue;
            }
            names.intern(data.interner().resolve(idx as u32));
            entries.push(policy[idx]);
        }
        if entries.is_empty() {
            return Err(Error::InvalidInput(
                "min_obs filtered out every entity".into(),
            ));
        }

        let min_mu = entries.iter().map(|e| e[0]).fold(f64::INFINITY, f64::min);
        let max_sigma = entries
            .iter()
            .map(|e| e[1])
            .fold(f64::NEG_INFINITY, f64::max);
        for e in &mut entries {
            e[0] = (e[0] - min_mu) / max_sigma;
            e[1] /= max_sigma;
        }

        Ok(EsRumModel {
            params: *self,
            names,
            entries,
        })
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct RumLine {
    id: String,
    mu: f64,
    sigma: f64,
}

/// Fitted `(μ, σ)` per entity (normalized; relative scale only).
#[derive(Debug, Clone)]
pub struct EsRumModel {
    params: EsRum,
    names: Interner,
    entries: Vec<[f64; 2]>,
}

impl EsRumModel {
    /// `(name, μ, σ)` rows.
    pub fn distributions(&self) -> impl Iterator<Item = (&str, f64, f64)> {
        self.names
            .names()
            .zip(self.entries.iter())
            .map(|(n, e)| (n, e[0], e[1]))
    }
}

impl RankModel for EsRumModel {
    fn algorithm(&self) -> &'static str {
        "es-rum"
    }

    /// Primary score is μ.
    fn scores(&self) -> impl Iterator<Item = (&str, f64)> {
        self.names.names().zip(self.entries.iter().map(|e| e[0]))
    }

    fn save_jsonl<W: std::io::Write>(&self, w: W) -> Result<()> {
        let lines: Vec<RumLine> = self
            .distributions()
            .map(|(id, mu, sigma)| RumLine {
                id: id.to_string(),
                mu,
                sigma,
            })
            .collect();
        state::save_model(w, "es-rum", &self.params, &lines)
    }

    fn load_jsonl<R: std::io::BufRead>(r: R) -> Result<Self> {
        let (params, lines): (EsRum, Vec<RumLine>) = state::load_model(r, "es-rum")?;
        let names = Interner::from_names(lines.iter().map(|l| l.id.as_str()))?;
        let entries = lines.iter().map(|l| [l.mu, l.sigma]).collect();
        Ok(Self {
            params,
            names,
            entries,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RankModel;

    fn data() -> PairwiseDataset {
        let mut d = PairwiseDataset::new();
        for _ in 0..8 {
            d.push("a", "b", 1.0);
            d.push("b", "c", 1.0);
            d.push("a", "c", 1.0);
        }
        d.push("b", "a", 1.0);
        d.push("c", "b", 1.0);
        d.push("c", "a", 1.0);
        d
    }

    #[test]
    fn extreme_seed_does_not_overflow() {
        let mut d = PairwiseDataset::new();
        d.push("a", "b", 2.0);
        d.push("b", "a", 1.0);
        let algo = EsRum {
            seed: u64::MAX,
            min_obs: 0,
            ..Default::default()
        };
        assert!(algo.fit(&d).is_ok());
    }

    #[test]
    fn recovers_order_and_is_seed_deterministic() {
        let algo = EsRum {
            passes: 30,
            ..Default::default()
        };
        let m1 = algo.fit(&data()).unwrap();
        let order: Vec<&str> = m1.sorted_scores().iter().map(|e| e.0).collect();
        assert_eq!(order, vec!["a", "b", "c"]);

        let m2 = algo.fit(&data()).unwrap();
        let s1: Vec<f64> = m1.scores().map(|(_, s)| s).collect();
        let s2: Vec<f64> = m2.scores().map(|(_, s)| s).collect();
        assert_eq!(s1, s2, "same seed, same result");
    }

    #[test]
    fn normalization_pins_scale() {
        let m = EsRum {
            passes: 20,
            ..Default::default()
        }
        .fit(&data())
        .unwrap();
        let min_mu = m
            .distributions()
            .map(|(_, mu, _)| mu)
            .fold(f64::INFINITY, f64::min);
        let max_sigma = m
            .distributions()
            .map(|(_, _, s)| s)
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(min_mu.abs() < 1e-12, "min μ normalized to 0, got {min_mu}");
        assert!(
            (max_sigma - 1.0).abs() < 1e-12,
            "max σ normalized to 1, got {max_sigma}"
        );
    }

    #[test]
    fn round_trip() {
        let m = EsRum {
            passes: 5,
            ..Default::default()
        }
        .fit(&data())
        .unwrap();
        let mut buf = Vec::new();
        m.save_jsonl(&mut buf).unwrap();
        let m2 = EsRumModel::load_jsonl(buf.as_slice()).unwrap();
        let mut buf2 = Vec::new();
        m2.save_jsonl(&mut buf2).unwrap();
        assert_eq!(buf, buf2);
    }

    fn search<'a>(params: &'a EsRum, graph: &'a CompGraph) -> Search<'a> {
        Search {
            params,
            stage: Stage::Variances,
            graph,
            nodes: &[],
        }
    }

    const FAMILIES: [RumDistribution; 4] = [
        RumDistribution::Gaussian,
        RumDistribution::Logistic,
        RumDistribution::Laplace,
        RumDistribution::Gumbel,
    ];

    /// Every family is standardized: its quantile inverts its CDF, and its
    /// quadrature nodes have mean 0 and variance 1 (to quadrature accuracy;
    /// the heavy-tailed families lose a little variance in the end slices).
    #[test]
    fn families_are_standardized() {
        for family in FAMILIES {
            for p in [0.01, 0.2, 0.5, 0.8, 0.99] {
                let back = family.cdf(family.quantile(p));
                assert!((back - p).abs() < 1e-6, "{family:?} at {p}: {back}");
            }

            let nodes: Vec<f64> = (0..20_000)
                .map(|k| family.quantile((k as f64 + 0.5) / 20_000.0))
                .collect();
            let mean = nodes.iter().sum::<f64>() / nodes.len() as f64;
            let var = nodes.iter().map(|z| (z - mean).powi(2)).sum::<f64>() / nodes.len() as f64;
            assert!(mean.abs() < 1e-3, "{family:?} mean {mean}");
            assert!((var - 1.0).abs() < 1e-2, "{family:?} variance {var}");
        }
    }

    /// The quadrature reproduces, to within its accuracy of a few
    /// thousandths, the two closed forms that exist at equal spreads: a difference of Gumbels is logistic (the Bradley-Terry
    /// link), and a difference of Laplaces at gap `d` (in units of the
    /// scale) wins with probability `1 − ½·e^(−d)·(1 + d/2)`.
    #[test]
    fn quadrature_matches_closed_forms() {
        for gap in [0.0, 0.3, 1.0, 2.5] {
            for sigma in [0.5, 1.0, 2.0] {
                let gumbel = RumDistribution::Gumbel;
                let got = gumbel.win_probability(&gumbel.nodes(), (gap, sigma), (0.0, sigma));
                let want = 1.0 / (1.0 + (-gap / (RumDistribution::GUMBEL_SCALE * sigma)).exp());
                assert!(
                    (got - want).abs() < 4e-3,
                    "gumbel {gap}/{sigma}: {got} vs {want}"
                );

                let laplace = RumDistribution::Laplace;
                let got = laplace.win_probability(&laplace.nodes(), (gap, sigma), (0.0, sigma));
                let d = gap / (RumDistribution::LAPLACE_SCALE * sigma);
                let want = 1.0 - 0.5 * (-d).exp() * (1.0 + d / 2.0);
                assert!(
                    (got - want).abs() < 4e-3,
                    "laplace {gap}/{sigma}: {got} vs {want}"
                );
            }
        }
    }

    /// Both entities score the same pair, so the two views must agree
    /// exactly — including for a skewed family at unequal spreads.
    #[test]
    fn win_probabilities_are_complementary() {
        for family in FAMILIES {
            let nodes = family.nodes();
            let (a, b) = ((0.7, 0.4), (-0.2, 1.9));
            let sum = family.win_probability(&nodes, a, b) + family.win_probability(&nodes, b, a);
            assert!((sum - 1.0).abs() < 1e-12, "{family:?}: {sum}");
        }
    }

    /// Gumbel noise is right-skewed, which the Gaussian cannot express: an
    /// erratic entity with the same mean as a steady one is the underdog,
    /// because most of its draws sit below its mean.
    #[test]
    fn gumbel_skew_makes_the_erratic_entity_the_underdog() {
        let gumbel = RumDistribution::Gumbel;
        let p = gumbel.win_probability(&gumbel.nodes(), (0.0, 3.0), (0.0, 0.1));
        assert!(p < 0.45, "{p}");

        let gaussian = RumDistribution::Gaussian;
        let even = gaussian.win_probability(&[], (0.0, 3.0), (0.0, 0.1));
        assert!((even - 0.5).abs() < 1e-6, "{even}");
    }

    /// Brier hand values: predicting 0.8 for 3 wins in 4 costs
    /// 3·0.2² + 1·0.8² = 0.76, and stays bounded where the log-likelihood
    /// blows up.
    #[test]
    fn brier_loss_matches_hand_values_and_is_bounded() {
        let got = RumObjective::Brier.loss(0.8, 3.0, 4.0);
        assert!((got - 0.76).abs() < 1e-12, "{got}");
        assert_eq!(RumObjective::Brier.loss(0.0, 1.0, 1.0), 1.0);
        assert!(RumObjective::LogLikelihood.loss(0.0, 1.0, 1.0) > 20.0);
    }

    /// Every family and objective recovers the obvious order.
    #[test]
    fn every_family_and_objective_recovers_the_order() {
        for distribution in FAMILIES {
            for objective in [RumObjective::LogLikelihood, RumObjective::Brier] {
                let m = EsRum {
                    distribution,
                    objective,
                    passes: 30,
                    ..Default::default()
                }
                .fit(&data())
                .unwrap();
                let order: Vec<&str> = m.sorted_scores().iter().map(|e| e.0).collect();
                assert_eq!(order, vec!["a", "b", "c"], "{distribution:?} {objective:?}");
            }
        }
    }

    /// No regularization at all: the pure likelihood search.
    fn unregularized() -> EsRum {
        EsRum {
            gamma: 0.0,
            sigma_shrinkage: 0.0,
            virtual_games: 0.0,
            ..Default::default()
        }
    }

    /// The fitness is the negative log-likelihood, not a win-rate gap: an
    /// even matchup split 1–1 costs `2·ln 2`, plus the `gamma` penalty on
    /// `sqrt(μ² + σ²) = 1` for (μ, σ) = (0, 1).
    #[test]
    fn score_is_the_penalized_negative_log_likelihood() {
        let algo = EsRum {
            gamma: 0.5,
            ..unregularized()
        };
        let graph = CompGraph::new();
        let policy = [[0.0, 1.0], [0.0, 1.0]];
        let got = search(&algo, &graph).score(&policy[0], &[(1, (1.0, 2.0))], &policy);
        assert!((got - (2.0 * 2f64.ln() + 0.5)).abs() < 1e-12, "{got}");
    }

    /// A lone upset against a certain prediction is a large finite cost, so
    /// the search can still compare candidates.
    #[test]
    fn certain_predictions_cost_a_finite_amount() {
        let algo = unregularized();
        let graph = CompGraph::new();
        let policy = [[-50.0, 1e-5], [50.0, 1e-5]];
        let got = search(&algo, &graph).score(&policy[0], &[(1, (1.0, 1.0))], &policy);
        assert!(got.is_finite() && got > 20.0, "{got}");
    }

    /// Hand values for the two regularizers at (μ, σ) = (0, e):
    /// shrinkage 2·(ln e)² = 2, and 0.5 virtual wins plus 0.5 losses against
    /// an even opponent cost 1·ln 2.
    #[test]
    fn penalties_match_hand_values() {
        let graph = CompGraph::new();
        let point = [0.0, std::f64::consts::E];

        let shrink = EsRum {
            sigma_shrinkage: 2.0,
            ..unregularized()
        };
        assert!((search(&shrink, &graph).penalty(&point) - 2.0).abs() < 1e-12);

        let anchored = EsRum {
            virtual_games: 0.5,
            ..unregularized()
        };
        let got = search(&anchored, &graph).penalty(&point);
        assert!((got - 2f64.ln()).abs() < 1e-12, "{got}");
    }

    /// The total counts each pair once: two entities splitting 1–1 at even
    /// strength cost `2·ln 2`, not twice that.
    #[test]
    fn total_counts_each_pair_once() {
        let algo = unregularized();
        let graph: CompGraph = vec![vec![(1, (1.0, 2.0))], vec![(0, (1.0, 2.0))]];
        let got = search(&algo, &graph).score_all(&[[0.0, 1.0], [0.0, 1.0]]);
        assert!((got - 2.0 * 2f64.ln()).abs() < 1e-12, "{got}");
    }

    fn sweep() -> PairwiseDataset {
        let mut d = PairwiseDataset::new();
        for _ in 0..3 {
            d.push("champ", "mid", 1.0);
            d.push("mid", "low", 1.0);
        }
        d.push("low", "mid", 1.0);
        d
    }

    /// An undefeated entity has no finite likelihood optimum; the virtual
    /// games against an average opponent keep its lead modest, where the
    /// unanchored fit lets it run away.
    #[test]
    fn virtual_games_bound_an_undefeated_entity() {
        let gap = |algo: EsRum| {
            let m = algo.fit(&sweep()).unwrap();
            let s: HashMap<&str, f64> = m.scores().collect();
            s["champ"] - s["mid"]
        };
        let fixed = EsRum {
            mode: RumMode::FixedSigma,
            ..Default::default()
        };

        let anchored = gap(fixed);
        let free = gap(EsRum {
            virtual_games: 0.0,
            ..fixed
        });
        assert!(anchored < 4.0, "anchored gap {anchored}");
        assert!(free > 2.0 * anchored, "free {free} vs anchored {anchored}");
    }

    /// Strong shrinkage holds every σ at the common spread, so the learned-sigma
    /// fit reports the same σ for everyone.
    #[test]
    fn strong_shrinkage_equalizes_sigma() {
        let m = EsRum {
            sigma_shrinkage: 1e6,
            passes: 50,
            ..Default::default()
        }
        .fit(&data())
        .unwrap();
        for (name, _, sigma) in m.distributions() {
            assert!((sigma - 1.0).abs() < 0.01, "{name}: σ = {sigma}");
        }
    }

    /// The automatic population follows the documented rule, and a fixed
    /// one is used as given.
    #[test]
    fn population_sizes_follow_the_rule() {
        assert_eq!(RumPopulation::Auto.sizes(20), (100, 10));
        assert_eq!(RumPopulation::Auto.sizes(3902), (326, 32));
        let fixed = RumPopulation::Fixed {
            candidates: 8,
            blend: 2,
        };
        assert_eq!(fixed.sizes(3902), (8, 2));
    }

    /// Search sizes are real inputs: a different candidate count is a
    /// different (still valid) fit.
    #[test]
    fn search_sizes_change_the_fit() {
        let base = EsRum {
            passes: 20,
            ..Default::default()
        };
        let small = EsRum {
            individual_candidates: 4,
            individual_blend: 1,
            population: RumPopulation::Fixed {
                candidates: 6,
                blend: 2,
            },
            ..base
        };
        let a = base.fit(&data()).unwrap();
        let b = small.fit(&data()).unwrap();

        let order = |m: &EsRumModel| -> Vec<String> {
            m.sorted_scores().iter().map(|e| e.0.to_string()).collect()
        };
        assert_eq!(order(&b), vec!["a", "b", "c"]);
        let sa: Vec<f64> = a.scores().map(|(_, s)| s).collect();
        let sb: Vec<f64> = b.scores().map(|(_, s)| s).collect();
        assert_ne!(sa, sb);
    }

    #[test]
    fn invalid_params_are_rejected() {
        for algo in [
            EsRum {
                alpha: 0.0,
                ..Default::default()
            },
            EsRum {
                gamma: -1.0,
                ..Default::default()
            },
            EsRum {
                sigma_shrinkage: f64::NAN,
                ..Default::default()
            },
            EsRum {
                virtual_games: -0.5,
                ..Default::default()
            },
            EsRum {
                individual_blend: 0,
                ..Default::default()
            },
            EsRum {
                individual_candidates: 2,
                ..Default::default()
            },
            EsRum {
                population: RumPopulation::Fixed {
                    candidates: 4,
                    blend: 5,
                },
                ..Default::default()
            },
        ] {
            assert!(matches!(algo.fit(&data()), Err(Error::InvalidInput(_))));
        }
    }

    /// With variances pinned, the model is Thurstone-Mosteller on a doubled
    /// scale (a matchup's spread is σ_i + σ_j = 2), so the search has to
    /// land on that model's maximum-likelihood gaps.
    #[test]
    fn fixed_normal_finds_the_thurstone_mle() {
        use crate::algos::thurstone::ThurstoneMosteller;

        let d = data();
        let es = EsRum {
            mode: RumMode::FixedSigma,
            passes: 300,
            ..unregularized()
        }
        .fit(&d)
        .unwrap();
        let tm = ThurstoneMosteller::default().fit(&d).unwrap();

        let es: HashMap<&str, f64> = es.scores().collect();
        let tm: HashMap<&str, f64> = tm.scores().collect();
        for (hi, lo) in [("a", "b"), ("b", "c")] {
            let got = (es[hi] - es[lo]) / 2.0;
            let want = tm[hi] - tm[lo];
            assert!((got - want).abs() < 0.02, "{hi}-{lo}: {got} vs {want}");
        }
    }

    /// Shaping weights sum to zero, favour the best, and give the worse half
    /// the same (negative) weight. For 4 samples the raw weights are
    /// ln 3 − ln 1 and ln 3 − ln 2 over their sum ln 4.5, less 1/4 each.
    #[test]
    fn natural_utilities_match_hand_values() {
        let u = natural_utilities(4);
        let total = 4.5f64.ln();
        let want = [
            3f64.ln() / total - 0.25,
            1.5f64.ln() / total - 0.25,
            -0.25,
            -0.25,
        ];
        for (got, want) in u.iter().zip(want) {
            assert!((got - want).abs() < 1e-12, "{got} vs {want}");
        }

        for n in [2, 5, 20, 51] {
            let u = natural_utilities(n);
            assert!(u.iter().sum::<f64>().abs() < 1e-12);
            assert!(u.windows(2).all(|w| w[0] >= w[1]));
        }
    }

    /// The natural search reaches the same optimum as the elitist one: with
    /// variances pinned and no regularization, the Thurstone-Mosteller
    /// maximum-likelihood gaps (on the doubled scale).
    #[test]
    fn natural_search_finds_the_thurstone_mle() {
        use crate::algos::thurstone::ThurstoneMosteller;

        let d = data();
        let es = EsRum {
            mode: RumMode::FixedSigma,
            search: RumSearch::Natural,
            ..unregularized()
        }
        .fit(&d)
        .unwrap();
        let tm = ThurstoneMosteller::default().fit(&d).unwrap();

        let es: HashMap<&str, f64> = es.scores().collect();
        let tm: HashMap<&str, f64> = tm.scores().collect();
        for (hi, lo) in [("a", "b"), ("b", "c")] {
            let got = (es[hi] - es[lo]) / 2.0;
            let want = tm[hi] - tm[lo];
            assert!((got - want).abs() < 0.02, "{hi}-{lo}: {got} vs {want}");
        }
    }

    /// The natural search is seed-deterministic, learns a σ per entity, and
    /// is a different fit from the elitist one.
    #[test]
    fn natural_search_is_deterministic_and_learns_sigma() {
        let algo = EsRum {
            search: RumSearch::Natural,
            passes: 30,
            ..Default::default()
        };
        let m1 = algo.fit(&data()).unwrap();
        let m2 = algo.fit(&data()).unwrap();
        let rows = |m: &EsRumModel| -> Vec<(f64, f64)> {
            m.distributions()
                .map(|(_, mu, sigma)| (mu, sigma))
                .collect()
        };
        assert_eq!(rows(&m1), rows(&m2));

        let order: Vec<&str> = m1.sorted_scores().iter().map(|e| e.0).collect();
        assert_eq!(order, vec!["a", "b", "c"]);
        assert!(
            rows(&m1)
                .iter()
                .any(|(_, sigma)| (sigma - 1.0).abs() > 1e-6)
        );

        let elitist = EsRum {
            search: RumSearch::Elitist,
            ..algo
        }
        .fit(&data())
        .unwrap();
        assert_ne!(rows(&m1), rows(&elitist));
    }

    /// Adam hand values. The first estimate always moves the centre one full
    /// rate in its direction (bias correction cancels the decay), and a
    /// sign flip afterwards is damped by the running mean:
    /// m = 0.9·0.1·2 − 0.1·2 = −0.02 → m̂ = −0.02/0.19;
    /// v = 0.999·0.001·4 + 0.001·4 → v̂ = 4, so the move is m̂/2.
    #[test]
    fn adam_rule_matches_hand_values() {
        let mut rule = CentreRule::Adam {
            first: [0.0; 2],
            second: [0.0; 2],
        };
        let first = rule.advance(0, 2.0, 0);
        assert!((first - 1.0).abs() < 1e-6, "{first}");

        let second = rule.advance(0, -2.0, 1);
        let want = (-0.02 / 0.19) / 2.0;
        assert!((second - want).abs() < 1e-6, "{second} vs {want}");

        // The other parameter's moments are untouched.
        let other = rule.advance(1, -3.0, 0);
        assert!((other + 1.0).abs() < 1e-6, "{other}");

        assert_eq!(CentreRule::Latest.advance(0, 0.37, 5), 0.37);
    }

    /// Adam on the centre reaches the same optimum as the other searches.
    #[test]
    fn natural_adam_search_finds_the_thurstone_mle() {
        use crate::algos::thurstone::ThurstoneMosteller;

        let d = data();
        let es = EsRum {
            mode: RumMode::FixedSigma,
            search: RumSearch::NaturalAdam,
            ..unregularized()
        }
        .fit(&d)
        .unwrap();
        let tm = ThurstoneMosteller::default().fit(&d).unwrap();

        let es: HashMap<&str, f64> = es.scores().collect();
        let tm: HashMap<&str, f64> = tm.scores().collect();
        for (hi, lo) in [("a", "b"), ("b", "c")] {
            let got = (es[hi] - es[lo]) / 2.0;
            let want = tm[hi] - tm[lo];
            assert!((got - want).abs() < 0.02, "{hi}-{lo}: {got} vs {want}");
        }
    }

    /// A single sample cannot be ranked, so the natural search refuses it;
    /// the elitist search accepts one candidate.
    #[test]
    fn natural_search_needs_two_candidates() {
        let one = EsRum {
            individual_candidates: 1,
            individual_blend: 1,
            ..Default::default()
        };
        assert!(one.fit(&data()).is_ok());

        let natural = EsRum {
            search: RumSearch::Natural,
            ..one
        };
        assert!(matches!(natural.fit(&data()), Err(Error::InvalidInput(_))));
    }

    /// Every perturbation stream in a fit is distinct: neighbouring
    /// entities, consecutive passes, the two phases and the two stages never
    /// share a seed.
    #[test]
    fn perturbation_streams_do_not_collide() {
        let mut seen = std::collections::HashSet::new();
        for stage in [Stage::Means, Stage::Variances] {
            for phase in [Phase::Individual, Phase::Group] {
                for pass in 0..40 {
                    for slot in 0..40 {
                        assert!(seen.insert(stream_seed(2019, stage, phase, pass, slot)));
                    }
                }
            }
        }
    }

    /// Fractional weights (half-win ties) must reach the comparison record;
    /// truncating them to integers dropped the rows entirely.
    #[test]
    fn fractional_weights_are_not_truncated() {
        let mut d = PairwiseDataset::new();
        d.push("a", "b", 0.5);
        d.push("b", "a", 0.5);
        d.push("a", "b", 2.0);

        let graph = EsRum::default().build_graph(&d);
        assert_eq!(graph[0], vec![(1, (2.5, 3.0))]);
        assert_eq!(graph[1], vec![(0, (0.5, 3.0))]);
    }
}
