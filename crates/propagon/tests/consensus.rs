//! Rank-aggregation ("consensus") tests: ballot sets whose correct answer
//! is known without running this library, so each of the seven ballot
//! algorithms is held to a number it did not produce itself.
//!
//! Three ballot sets:
//!
//! - **Tennessee** (the capital-election example used by the Borda, Kemeny
//!   and Condorcet literature): 100 complete ballots over four cities. Small
//!   enough that the Kemeny and footrule optima come from enumerating all 24
//!   orders, the MC4 chain's stationary distribution from solving its four
//!   balance equations in exact rationals, and the Mallows dispersion from
//!   its one-dimensional likelihood equation.
//! - **A noise-free Plackett-Luce record**: 60 complete ballots over three
//!   items in which each of the six orders appears exactly as often as
//!   Plackett-Luce predicts at strengths 3 : 2 : 1. The likelihood's score
//!   equations then hold at those strengths and the maximum is unique, so
//!   3 : 2 : 1 *is* the fit.
//! - **F1 2024** (`examples/rankings/f1-2024.rankings`): 24 real, partial
//!   ballots over 24 drivers. Its Kemeny optimum, 665 pairwise
//!   disagreements, was computed by an exhaustive subset dynamic program
//!   outside this library; no order can score lower.
//!
//! Assumes the tests run from the workspace checkout, so the F1 example
//! file is reachable from `CARGO_MANIFEST_DIR`.
//!
//! Gotcha: the test marked `#[ignore]` is a **known failure** kept as an
//! executable bug report, following `convergence.rs`. Run it with
//! `cargo test --test consensus -- --ignored`; if it starts passing it
//! should lose its `#[ignore]`.
//!
//! Per AGENTS.md rule 7, integration tests are not exempt from the
//! unwrap/expect denies: every test propagates errors via `Result`.

use std::collections::HashMap;
use std::path::PathBuf;

use propagon::algos::{
    Borda, Footrule, ILsr, Kemeny, KemenyAlgo, KemenyPasses, Mallows, Mc4, PlackettLuce,
};
use propagon::{Error, RankModel, Ranker, RankingsDataset};

type TestResult = Result<(), Box<dyn std::error::Error>>;

/// Ballots as owned names, best first — the form the independent distance
/// checks below read, separate from the library's interned dataset.
type Ballots = Vec<Vec<String>>;

/// The Tennessee capital election: `(voters, their ranking)`.
const TENNESSEE: [(usize, [&str; 4]); 4] = [
    (42, ["Memphis", "Nashville", "Chattanooga", "Knoxville"]),
    (26, ["Nashville", "Chattanooga", "Knoxville", "Memphis"]),
    (15, ["Chattanooga", "Knoxville", "Nashville", "Memphis"]),
    (17, ["Knoxville", "Chattanooga", "Nashville", "Memphis"]),
];

/// The order that minimizes both Kendall and footrule distance to the
/// Tennessee ballots, found by enumerating all 24 orders.
const TENNESSEE_CONSENSUS: [&str; 4] = ["Nashville", "Chattanooga", "Knoxville", "Memphis"];

/// Each order of `a b c` with the number of ballots Plackett-Luce predicts
/// out of 60 at strengths 3 : 2 : 1 — e.g. `a b c` has probability
/// `3/6 · 2/3 = 1/3`.
const PLACKETT_LUCE_RECORD: [(usize, [&str; 3]); 6] = [
    (20, ["a", "b", "c"]),
    (10, ["a", "c", "b"]),
    (15, ["b", "a", "c"]),
    (5, ["b", "c", "a"]),
    (6, ["c", "a", "b"]),
    (4, ["c", "b", "a"]),
];

/// The exact Kemeny optimum of the F1 ballots, from an exhaustive subset
/// dynamic program run outside this library.
const F1_KEMENY_OPTIMUM: usize = 665;

/// Expands `(count, order)` rows into one ballot per voter.
fn expand<const N: usize>(rows: &[(usize, [&str; N])]) -> Ballots {
    rows.iter()
        .flat_map(|(count, order)| {
            let ballot: Vec<String> = order.iter().map(|name| (*name).to_string()).collect();
            std::iter::repeat_n(ballot, *count)
        })
        .collect()
}

/// Reads the F1 example: one ballot per line, names separated by spaces.
fn f1() -> Result<Ballots, Box<dyn std::error::Error>> {
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples/rankings/f1-2024.rankings");
    let text = std::fs::read_to_string(path)?;

    Ok(text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| line.split_whitespace().map(str::to_string).collect())
        .collect())
}

/// Loads ballots into the library's dataset.
fn dataset(ballots: &Ballots) -> Result<RankingsDataset, Box<dyn std::error::Error>> {
    let mut data = RankingsDataset::new();

    for ballot in ballots {
        data.push_ranking(ballot.iter().map(String::as_str))?;
    }

    Ok(data)
}

/// A model's entities, best first.
fn order_of<M: RankModel>(model: &M) -> Vec<String> {
    model
        .sorted_scores()
        .into_iter()
        .map(|(name, _)| name.to_string())
        .collect()
}

/// Total Kendall distance from `order` to the ballots: the number of
/// (ballot, pair) combinations where the ballot ranks the pair the other way
/// round. A partial ballot only speaks for the pairs it contains. Written
/// against plain names so it shares no code with the library's tally.
fn kendall_distance(order: &[String], ballots: &Ballots) -> Result<usize, String> {
    let position: HashMap<&str, usize> = order
        .iter()
        .enumerate()
        .map(|(at, name)| (name.as_str(), at))
        .collect();
    let at = |name: &String| {
        position
            .get(name.as_str())
            .copied()
            .ok_or_else(|| format!("{name} missing from the consensus"))
    };
    let mut distance = 0;

    for ballot in ballots {
        for (rank, better) in ballot.iter().enumerate() {
            for worse in &ballot[rank + 1..] {
                if at(better)? > at(worse)? {
                    distance += 1;
                }
            }
        }
    }

    Ok(distance)
}

/// A model's scores keyed by name.
fn scores_of<M: RankModel>(model: &M) -> HashMap<String, f64> {
    model
        .scores()
        .map(|(name, score)| (name.to_string(), score))
        .collect()
}

/// Looks up one score, failing with the entity's name when it is absent.
fn score(scores: &HashMap<String, f64>, name: &str) -> Result<f64, String> {
    scores
        .get(name)
        .copied()
        .ok_or_else(|| format!("{name} has no score"))
}

/// The mean Kendall distance of a Mallows model over `n` items at
/// dispersion `phi`: `n·φ/(1−φ) − Σ_{j=1..n} j·φ^j/(1−φ^j)`
/// (Fligner & Verducci 1986).
fn mallows_mean_distance(n: usize, phi: f64) -> f64 {
    let n = n as f64;
    let tail: f64 = (1..=n as i32)
        .map(|j| f64::from(j) * phi.powi(j) / (1.0 - phi.powi(j)))
        .sum();

    n * phi / (1.0 - phi) - tail
}

/// The Mallows dispersion whose expected distance equals `mean`: the
/// maximum-likelihood φ, by bisection on the monotone expectation above.
fn mallows_phi(n: usize, mean: f64) -> f64 {
    let (mut low, mut high) = (1e-12, 1.0 - 1e-12);

    for _ in 0..200 {
        let mid = 0.5 * (low + high);

        if mallows_mean_distance(n, mid) < mean {
            low = mid;
        } else {
            high = mid;
        }
    }

    low
}

/// Positional Borda: 3/2/1/0 points per ballot give the published totals
/// Memphis 126, Nashville 194, Chattanooga 173, Knoxville 107.
#[test]
fn borda_matches_the_tennessee_totals() -> TestResult {
    let model = Borda::default().fit_rankings(&dataset(&expand(&TENNESSEE))?)?;
    let scores = scores_of(&model);

    for (city, points) in [
        ("Memphis", 126.0),
        ("Nashville", 194.0),
        ("Chattanooga", 173.0),
        ("Knoxville", 107.0),
    ] {
        assert_eq!(score(&scores, city)?, points, "{city}");
    }

    Ok(())
}

/// Kemeny: of the 24 orders, Nashville > Chattanooga > Knoxville > Memphis
/// disagrees with the fewest ballot pairs, 207; the runner-up scores 223.
/// Both search heuristics must find it.
#[test]
fn kemeny_finds_the_tennessee_optimum() -> TestResult {
    let ballots = expand(&TENNESSEE);
    let pairs = dataset(&ballots)?.to_pairwise();

    for algo in [KemenyAlgo::Insertion, KemenyAlgo::DiffEvo] {
        let model = Kemeny {
            algo,
            ..Default::default()
        }
        .fit(&pairs)?;
        let order = order_of(&model);
        assert_eq!(order, TENNESSEE_CONSENSUS, "{algo:?}");
        assert_eq!(kendall_distance(&order, &ballots)?, 207, "{algo:?}");
    }

    Ok(())
}

/// Footrule: the same order minimizes total rank displacement, at 380; the
/// runner-up scores 402.
#[test]
fn footrule_finds_the_tennessee_optimum() -> TestResult {
    let model = Footrule::default().fit(&dataset(&expand(&TENNESSEE))?)?;
    assert_eq!(order_of(&model), TENNESSEE_CONSENSUS);
    assert_eq!(model.cost(), 380);

    Ok(())
}

/// Mallows: the consensus is the Kemeny order, the mean Kendall distance is
/// 207/100, and the dispersion solves the model's likelihood equation
/// (φ ≈ 0.6388).
#[test]
fn mallows_recovers_the_tennessee_consensus_and_dispersion() -> TestResult {
    let model = Mallows::default().fit(&dataset(&expand(&TENNESSEE))?)?;
    assert_eq!(order_of(&model), TENNESSEE_CONSENSUS);
    assert!((model.mean_distance() - 2.07).abs() < 1e-12);

    let expected = mallows_phi(4, 2.07);
    assert!((expected - 0.638_794_78).abs() < 1e-8, "solver: {expected}");
    assert!(
        (model.phi() - expected).abs() < 1e-9,
        "phi {} vs {expected}",
        model.phi()
    );

    Ok(())
}

/// MC4: the Tennessee majorities form a strict order, so from each city the
/// chain moves (with probability 1/4 per target) to any city a majority
/// prefers. Solving the four balance equations of the teleporting chain in
/// exact rationals gives the stationary probabilities below.
#[test]
fn mc4_matches_the_exact_stationary_distribution() -> TestResult {
    let data = dataset(&expand(&TENNESSEE))?;
    let cases = [
        (
            0.85,
            [
                ("Nashville", 20.0 / 29.0),
                ("Chattanooga", 120.0 / 667.0),
                ("Knoxville", 40.0 / 483.0),
                ("Memphis", 1.0 / 21.0),
            ],
        ),
        (
            0.5,
            [
                ("Nashville", 2.0 / 5.0),
                ("Chattanooga", 4.0 / 15.0),
                ("Knoxville", 4.0 / 21.0),
                ("Memphis", 1.0 / 7.0),
            ],
        ),
    ];

    for (damping, expected) in cases {
        let model = Mc4 {
            damping,
            ..Default::default()
        }
        .fit(&data)?;
        let scores = scores_of(&model);

        for (city, probability) in expected {
            let got = score(&scores, city)?;
            assert!(
                (got - probability).abs() < 1e-8,
                "damping {damping}, {city}: {got} vs {probability}"
            );
        }
    }

    Ok(())
}

/// Plackett-Luce on its own noise-free record recovers strengths 3 : 2 : 1 —
/// to 1e-6 at the default tolerance and to 1e-10 at a tight one.
#[test]
fn plackett_luce_recovers_noise_free_strengths() -> TestResult {
    let data = dataset(&expand(&PLACKETT_LUCE_RECORD))?;
    let fitters = [
        (PlackettLuce::default(), 1e-6),
        (
            PlackettLuce {
                tolerance: 1e-12,
                ..Default::default()
            },
            1e-10,
        ),
    ];

    for (fitter, limit) in fitters {
        let scores = scores_of(&fitter.fit(&data)?);
        let weakest = score(&scores, "c")?;

        for (item, ratio) in [("a", 3.0), ("b", 2.0)] {
            let got = score(&scores, item)? / weakest;
            assert!(
                (got - ratio).abs() < limit,
                "{item}/c: {got} vs {ratio} (limit {limit:.0e})"
            );
        }
    }

    Ok(())
}

/// I-LSR fitted natively on ballots maximizes the same Plackett-Luce
/// likelihood and reports log-strengths, so the gaps on the noise-free
/// record must be ln 3 and ln 2.
#[test]
fn ilsr_on_ballots_recovers_noise_free_strengths() -> TestResult {
    let model = ILsr::default().fit_rankings(&dataset(&expand(&PLACKETT_LUCE_RECORD))?)?;
    let scores = scores_of(&model);
    let weakest = score(&scores, "c")?;

    for (item, ratio) in [("a", 3.0_f64), ("b", 2.0)] {
        let got = score(&scores, item)? - weakest;
        assert!(
            (got - ratio.ln()).abs() < 1e-8,
            "{item} - c: {got} vs ln {ratio}"
        );
    }

    Ok(())
}

/// Kemeny on real partial ballots: the insertion search reaches the exact
/// optimum given 50 passes and lands within one disagreement of it at the
/// default single pass; differential evolution stays within 1%.
#[test]
fn kemeny_reaches_the_exact_optimum_on_f1() -> TestResult {
    let ballots = f1()?;
    let pairs = dataset(&ballots)?.to_pairwise();
    let distance = |kemeny: Kemeny| -> Result<usize, Box<dyn std::error::Error>> {
        Ok(kendall_distance(&order_of(&kemeny.fit(&pairs)?), &ballots)?)
    };

    let thorough = distance(Kemeny {
        passes: KemenyPasses::Fixed(50),
        ..Default::default()
    })?;
    assert_eq!(thorough, F1_KEMENY_OPTIMUM);

    let default = distance(Kemeny::default())?;
    assert!(
        (F1_KEMENY_OPTIMUM..=F1_KEMENY_OPTIMUM + 1).contains(&default),
        "default insertion: {default}"
    );

    let evolved = distance(Kemeny {
        algo: KemenyAlgo::DiffEvo,
        ..Default::default()
    })?;
    assert!(
        (F1_KEMENY_OPTIMUM..=F1_KEMENY_OPTIMUM + 6).contains(&evolved),
        "differential evolution: {evolved}"
    );

    Ok(())
}

/// Every ballot algorithm that accepts partial ballots converges on the F1
/// season at its defaults, ranks all 24 drivers, puts the champion first,
/// and — since 665 is the exact optimum — cannot score below it.
#[test]
fn partial_ballot_fitters_agree_on_the_f1_champion() -> TestResult {
    let ballots = f1()?;
    let data = dataset(&ballots)?;
    let orders = [
        (
            "plackett-luce",
            order_of(&PlackettLuce::default().fit(&data)?),
        ),
        ("mc4", order_of(&Mc4::default().fit(&data)?)),
        ("i-lsr", order_of(&ILsr::default().fit_rankings(&data)?)),
        ("borda", order_of(&Borda::default().fit_rankings(&data)?)),
        (
            "kemeny",
            order_of(&Kemeny::default().fit(&data.to_pairwise())?),
        ),
    ];

    for (label, order) in orders {
        assert_eq!(order.len(), 24, "{label}");
        assert_eq!(order.first().map(String::as_str), Some("VER"), "{label}");

        let distance = kendall_distance(&order, &ballots)?;
        assert!(
            distance >= F1_KEMENY_OPTIMUM,
            "{label}: {distance} beats the exact optimum"
        );
    }

    Ok(())
}

/// Mallows needs every ballot to rank the same items; the F1 ballots do
/// not (retirements), so it must refuse them and say why.
#[test]
fn mallows_refuses_partial_ballots() -> TestResult {
    match Mallows::default().fit(&dataset(&f1()?)?) {
        Err(Error::InvalidInput(message)) => {
            assert!(message.contains("same item set"), "{message}");
            Ok(())
        }
        Err(other) => Err(format!("wrong error: {other}").into()),
        Ok(_) => Err("mallows accepted partial ballots".into()),
    }
}

/// Doohan appears on one of the 24 F1 ballots, in 15th place of 20. A
/// consensus should not rank him in the top half, let alone first.
#[test]
#[ignore = "defect: footrule charges an item only for the ballots it appears on, so a rarely seen item is ranked first"]
fn footrule_does_not_promote_a_rarely_seen_item() -> TestResult {
    let order = order_of(&Footrule::default().fit(&dataset(&f1()?)?)?);
    let place = order
        .iter()
        .position(|name| name == "DOO")
        .ok_or("DOO missing from the consensus")?;
    assert!(place >= 12, "DOO ranked {} of 24", place + 1);

    Ok(())
}
