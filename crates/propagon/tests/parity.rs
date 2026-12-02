//! Early numeric-parity checks against the captured v1 golden outputs
//! (`crates/propagon-cli/tests/golden/`), at the library level. The CLI-level
//! harness additionally checks output *formatting*; here we check that the
//! ported math reproduces v1's numbers on the example tournament data.
//!
//! Per AGENTS.md rule 7, integration tests are not exempt from the
//! unwrap/expect denies: every test propagates errors via `Result`.

use std::collections::HashMap;
use std::path::PathBuf;

use propagon::algos::{
    BradleyTerryMM, Confidence, Glicko2, Kemeny, KemenyPasses, Lsr, SectionKind, WinRate,
};
use propagon::{OnlineRanker, PairwiseDataset, RankModel, Ranker};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn repo_path(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel)
}

/// Loads the example edge file the way the CLI will: whitespace-separated
/// `winner loser [weight]`, blank lines as period boundaries.
fn baseball() -> Result<PairwiseDataset, Box<dyn std::error::Error>> {
    let text = std::fs::read_to_string(repo_path("examples/tournament/baseball.2018.edges"))?;
    let mut d = PairwiseDataset::new();

    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            d.new_period();
            continue;
        }

        let mut it = line.split_whitespace();
        let (Some(w), Some(l)) = (it.next(), it.next()) else {
            return Err(format!("bad row: {line:?}").into());
        };
        let x: f32 = match it.next() {
            Some(t) => t.parse()?,
            None => 1.0,
        };
        d.push(w, l, x);
    }

    Ok(d)
}

/// Parses golden `id: v1[\t v2 ...]` lines into id -> columns.
fn golden(name: &str) -> Result<HashMap<String, Vec<f64>>, Box<dyn std::error::Error>> {
    let text = std::fs::read_to_string(repo_path(&format!(
        "crates/propagon-cli/tests/golden/{name}"
    )))?;
    let mut out = HashMap::new();

    for line in text.lines() {
        let Some((id, rest)) = line.split_once(": ") else {
            continue;
        };
        let cols: Vec<f64> = rest
            .split_whitespace()
            .map(str::parse)
            .collect::<Result<_, _>>()?;

        if !cols.is_empty() {
            out.insert(id.to_string(), cols);
        }
    }

    Ok(out)
}

#[test]
fn btm_mm_matches_the_exact_mle() -> TestResult {
    // v1's golden embodied a denominator quirk (summing over beaten
    // opponents only), fixed in v2 — so the truth here is the exact PL/BT
    // MLE, cross-checked against the independent I-LSR implementation.
    let data = baseball()?;
    let model = BradleyTerryMM {
        iterations: 50_000,
        tolerance: 1e-13,
        ..Default::default()
    }
    .fit(&data)?;
    let ilsr = propagon::algos::ILsr::default().fit(&data)?;

    let ranked = &model.sections()[0];
    assert_eq!(ranked.kind, SectionKind::Ranked);
    assert_eq!(ranked.entries.len(), 30, "all 30 MLB teams ranked");

    let il: HashMap<&str, f64> = ilsr.scores().collect();
    let mm: HashMap<&str, f64> = ranked
        .entries
        .iter()
        .map(|&(id, s)| (model.name(id).unwrap_or("<unresolved>"), s))
        .collect();
    let anchor = *mm.keys().next().ok_or("non-empty")?;
    for (name, &s) in &mm {
        let gap_mm = (s / mm[anchor]).ln();
        let gap_il = il[name] - il[anchor];
        assert!(
            (gap_mm - gap_il).abs() < 1e-4,
            "{name}: mm gap {gap_mm} vs ilsr gap {gap_il}"
        );
    }

    Ok(())
}

#[test]
fn glicko2_matches_v1_golden() -> TestResult {
    let algo = Glicko2::default();
    let mut model = algo.init();
    algo.update(
        &mut model,
        &propagon::GamesDataset::from_pairwise(&baseball()?),
    )?;
    let want = golden("glicko2.out")?;

    let mut checked = 0;
    for (name, p) in model.players() {
        // golden columns: mu, rd, lower, upper (4dp).
        let cols = want.get(name).ok_or_else(|| format!("missing {name}"))?;
        let mu = model.mu(p);
        assert!(
            (mu - cols[0]).abs() < 2e-3,
            "{name} mu: {mu} vs {}",
            cols[0]
        );
        assert!(
            (p.rd - cols[1]).abs() < 2e-3,
            "{name} rd: {} vs {}",
            p.rd,
            cols[1]
        );

        let (lo, hi) = p.bounds();
        assert!(
            (lo - cols[2]).abs() < 5e-3,
            "{name} lower: {lo} vs {}",
            cols[2]
        );
        assert!(
            (hi - cols[3]).abs() < 5e-3,
            "{name} upper: {hi} vs {}",
            cols[3]
        );
        checked += 1;
    }

    assert_eq!(checked, want.len());
    Ok(())
}

/// v1 quirk: its CLI advertised `--confidence-interval 0.9` but the handler
/// matched the string `"0.90"`, so `0.9` silently fell through to the point
/// estimate. `rate-090.out` was captured with `0.9` and therefore holds P50
/// values; `rate-095.out` holds genuine Wilson P95 values.
#[test]
fn rate_matches_v1_golden() -> TestResult {
    for (confidence, file, tol) in [
        (Confidence::P50, "rate-090.out", 1e-6),
        (Confidence::P95, "rate-095.out", 1e-5),
    ] {
        let algo = WinRate { confidence };
        let mut model = algo.init();
        algo.update(&mut model, &baseball()?)?;
        let want = golden(file)?;

        let mut checked = 0;
        for (name, score) in model.scores() {
            let expected = want.get(name).ok_or_else(|| format!("missing {name}"))?[0];
            assert!(
                (score - expected).abs() < tol,
                "{file} {name}: v2 {score} vs v1 {expected}"
            );
            checked += 1;
        }

        assert_eq!(checked, want.len(), "{file}");
    }

    Ok(())
}

#[test]
fn kemeny_insertion_matches_v1_golden() -> TestResult {
    let model = Kemeny {
        passes: KemenyPasses::Fixed(5),
        ..Default::default()
    }
    .fit(&baseball()?)?;
    let want = golden("kemeny.out")?;

    let mut checked = 0;
    for (name, rank) in model.scores() {
        let expected = want.get(name).ok_or_else(|| format!("missing {name}"))?[0];
        assert_eq!(rank, expected, "{name}");
        checked += 1;
    }

    assert_eq!(checked, want.len());
    Ok(())
}

#[test]
fn lsr_power_method_matches_v1_golden() -> TestResult {
    let data = baseball()?;
    let model = Lsr {
        steps: 200,
        ..Default::default()
    }
    .fit(&data)?;
    let want = golden("lsr.out")?;

    // v2's power pass is a lazy half-step (aperiodic on bipartite data), so
    // it is run to convergence here; v1's 20 plain passes were within the
    // tolerance of the same stationary distribution.
    //
    // v1 discounted the stationary mass by sqrt(degree); v2 divides by the
    // full degree (the correct jump-chain correction). The chain itself is
    // unchanged, so v1's golden maps onto v2 exactly: subtract the missing
    // half log-degree (degree = half the weighted losses) and re-center.
    let mut losses: HashMap<&str, f64> = HashMap::new();
    for (_, l, x) in data.rows() {
        let name = data.interner().name(l).ok_or("unresolved loser id")?;
        *losses.entry(name).or_default() += f64::from(x);
    }

    let half_log_degree = |name: &str| -> Result<f64, String> {
        let lost = losses
            .get(name)
            .ok_or_else(|| format!("no losses for {name}"))?;
        Ok(0.5 * (lost / 2.0).ln())
    };
    let mut shift = 0.0;
    for name in want.keys() {
        shift += half_log_degree(name)?;
    }
    shift /= want.len() as f64;

    let mut checked = 0;
    for (name, score) in model.scores() {
        let v1 = want.get(name).ok_or_else(|| format!("missing {name}"))?[0];
        let expected = v1 - half_log_degree(name)? + shift;
        assert!(
            (score - expected).abs() < 2e-3,
            "{name}: v2 {score} vs degree-corrected v1 {expected}"
        );
        checked += 1;
    }

    assert_eq!(checked, want.len());
    Ok(())
}

/// Gradient descent and MM fit the same Bradley-Terry likelihood, so the
/// descended log-strengths must match the log of the MM strengths once both
/// are centered (the SGD's tiny L2 shrinkage accounts for the slack).
///
/// v1's `btm-lr.out` cannot serve as the reference here: v1 stopped after
/// 10 passes, about a sixth of the way to this optimum. The CLI golden
/// test holds the ranking to it instead.
#[test]
fn btm_lr_converges_to_the_bradley_terry_mle() -> TestResult {
    let data = baseball()?;
    let sgd = propagon::algos::BradleyTerryLR::default().fit(&data)?;
    let mm = BradleyTerryMM::default().fit(&data)?;

    let centered = |scores: Vec<(&str, f64)>| -> HashMap<String, f64> {
        let mean = scores.iter().map(|e| e.1).sum::<f64>() / scores.len() as f64;
        scores
            .into_iter()
            .map(|(n, s)| (n.to_string(), s - mean))
            .collect()
    };
    let descended = centered(sgd.scores().collect());
    let maximized = centered(mm.scores().map(|(n, pi)| (n, pi.ln())).collect());
    assert_eq!(descended.len(), maximized.len());

    for (name, s) in &descended {
        let want = maximized
            .get(name)
            .ok_or_else(|| format!("mm has no strength for {name}"))?;
        assert!((s - want).abs() < 5e-3, "{name}: sgd {s} vs mm {want}");
    }

    Ok(())
}
