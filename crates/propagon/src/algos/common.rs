//! Shared plumbing for model types: the `{id, score}` line format, a
//! macro implementing [`RankModel`](crate::RankModel) for models whose entire
//! state is one `f64` per entity, and the convergence statistic shared by
//! the MM-family fitters.

use serde::{Deserialize, Serialize};

use crate::error::Result;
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
