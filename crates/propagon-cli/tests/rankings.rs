//! End-to-end checks of every `propagon rankings` command against answers
//! known without running the library — the CLI counterpart of the core's
//! `tests/consensus.rs`, which documents where each expected number comes
//! from (enumeration for Tennessee, the noise-free Plackett-Luce record,
//! an exhaustive search for the F1 Kemeny optimum).
//!
//! Assumes the tests run from the workspace checkout (the F1 example is
//! read from `examples/`) and that cargo provides `CARGO_TARGET_TMPDIR` for
//! the ballot files the tests write.
//!
//! Gotcha: `mallows` and `footrule` report their fit statistics (φ and mean
//! distance; total footrule distance) on stderr, not stdout, so those tests
//! read both streams.
//!
//! Per AGENTS.md rule 7, integration tests are not exempt from the
//! unwrap/expect denies: every test propagates errors via `Result`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;

type TestResult = Result<(), Box<dyn std::error::Error>>;

/// The Tennessee capital election: `(voters, their ranking)`.
const TENNESSEE: [(usize, &str); 4] = [
    (42, "Memphis Nashville Chattanooga Knoxville"),
    (26, "Nashville Chattanooga Knoxville Memphis"),
    (15, "Chattanooga Knoxville Nashville Memphis"),
    (17, "Knoxville Chattanooga Nashville Memphis"),
];

/// The order minimizing both Kendall and footrule distance to Tennessee.
const TENNESSEE_CONSENSUS: [&str; 4] = ["Nashville", "Chattanooga", "Knoxville", "Memphis"];

/// Each order of `a b c`, as often as Plackett-Luce predicts out of 60
/// ballots at strengths 3 : 2 : 1.
const PLACKETT_LUCE_RECORD: [(usize, &str); 6] = [
    (20, "a b c"),
    (10, "a c b"),
    (15, "b a c"),
    (5, "b c a"),
    (6, "c a b"),
    (4, "c b a"),
];

/// The exact Kemeny optimum of the F1 ballots.
const F1_KEMENY_OPTIMUM: usize = 665;

/// The four Tennessee cities with their exact MC4 stationary probability.
type Stationary = [(&'static str, f64); 4];

/// What one CLI run printed.
struct Output {
    /// `(name, score)` rows in the order printed, best first.
    rows: Vec<(String, f64)>,
    stderr: String,
}

impl Output {
    /// The printed names, best first.
    fn order(&self) -> Vec<&str> {
        self.rows.iter().map(|(name, _)| name.as_str()).collect()
    }

    /// One entity's score.
    fn score(&self, name: &str) -> Result<f64, String> {
        self.rows
            .iter()
            .find(|(row, _)| row == name)
            .map(|(_, score)| *score)
            .ok_or_else(|| format!("{name} missing from the output"))
    }
}

/// Writes `(count, ballot)` rows, one ballot line per voter, to a file
/// named after the calling test so parallel tests never share one.
fn write_ballots(test: &str, rows: &[(usize, &str)]) -> std::io::Result<PathBuf> {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("{test}.rankings"));
    let text: String = rows
        .iter()
        .flat_map(|(count, ballot)| std::iter::repeat_n(format!("{ballot}\n"), *count))
        .collect();
    std::fs::write(&path, text)?;

    Ok(path)
}

/// The F1 2024 example ballots.
fn f1_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples/rankings/f1-2024.rankings")
}

/// Runs `propagon rankings <args...> <ballots>`, returning the raw process
/// output whether or not the command succeeded.
fn invoke(args: &[&str], ballots: &Path) -> std::io::Result<std::process::Output> {
    Command::new(env!("CARGO_BIN_EXE_propagon"))
        .arg("rankings")
        .args(args)
        .arg(ballots)
        .output()
}

/// Runs a rankings command that must succeed and parses its `name: score`
/// rows.
fn run(args: &[&str], ballots: &Path) -> Result<Output, Box<dyn std::error::Error>> {
    let out = invoke(args, ballots)?;
    let stderr = String::from_utf8(out.stderr)?;
    assert!(out.status.success(), "rankings {args:?} failed: {stderr}");

    let mut rows = Vec::new();

    for line in String::from_utf8(out.stdout)?.lines() {
        let Some((name, score)) = line.split_once(": ") else {
            continue;
        };
        rows.push((name.trim_matches('"').to_string(), score.trim().parse()?));
    }

    Ok(Output { rows, stderr })
}

/// Total Kendall distance from `order` to the ballots in `path`, counted
/// independently of the library: a ballot contributes one for every pair it
/// ranks the other way round.
fn kendall_distance(order: &[&str], path: &Path) -> Result<usize, Box<dyn std::error::Error>> {
    let position: HashMap<&str, usize> = order
        .iter()
        .enumerate()
        .map(|(at, name)| (*name, at))
        .collect();
    let at = |name: &str| {
        position
            .get(name)
            .copied()
            .ok_or_else(|| format!("{name} missing from the consensus"))
    };
    let text = std::fs::read_to_string(path)?;
    let mut distance = 0;

    for line in text.lines() {
        let ballot: Vec<&str> = line.split_whitespace().collect();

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

#[test]
fn borda_count_matches_the_tennessee_totals() -> TestResult {
    let ballots = write_ballots("borda", &TENNESSEE)?;
    let out = run(&["borda-count"], &ballots)?;

    for (city, points) in [
        ("Memphis", 126.0),
        ("Nashville", 194.0),
        ("Chattanooga", 173.0),
        ("Knoxville", 107.0),
    ] {
        assert_eq!(out.score(city)?, points, "{city}");
    }

    Ok(())
}

#[test]
fn kemeny_finds_the_tennessee_optimum() -> TestResult {
    let ballots = write_ballots("kemeny", &TENNESSEE)?;

    for algo in ["insertion", "de"] {
        let out = run(&["kemeny", "--algo", algo], &ballots)?;
        assert_eq!(out.order(), TENNESSEE_CONSENSUS, "{algo}");
        assert_eq!(kendall_distance(&out.order(), &ballots)?, 207, "{algo}");
    }

    Ok(())
}

#[test]
fn footrule_finds_the_tennessee_optimum() -> TestResult {
    let ballots = write_ballots("footrule", &TENNESSEE)?;
    let out = run(&["footrule"], &ballots)?;
    assert_eq!(out.order(), TENNESSEE_CONSENSUS);
    assert!(
        out.stderr.contains("total footrule distance: 380"),
        "{}",
        out.stderr
    );

    Ok(())
}

#[test]
fn mallows_recovers_the_tennessee_consensus_and_dispersion() -> TestResult {
    let ballots = write_ballots("mallows", &TENNESSEE)?;
    let out = run(&["mallows"], &ballots)?;
    assert_eq!(out.order(), TENNESSEE_CONSENSUS);
    assert!(out.stderr.contains("0.6388"), "{}", out.stderr);
    assert!(out.stderr.contains("2.0700"), "{}", out.stderr);

    Ok(())
}

#[test]
fn markov_chain_matches_the_exact_stationary_distribution() -> TestResult {
    let ballots = write_ballots("markov-chain", &TENNESSEE)?;
    let cases: [(&[&str], Stationary); 2] = [
        (
            &["markov-chain"],
            [
                ("Nashville", 20.0 / 29.0),
                ("Chattanooga", 120.0 / 667.0),
                ("Knoxville", 40.0 / 483.0),
                ("Memphis", 1.0 / 21.0),
            ],
        ),
        (
            &["markov-chain", "--damping", "0.5"],
            [
                ("Nashville", 2.0 / 5.0),
                ("Chattanooga", 4.0 / 15.0),
                ("Knoxville", 4.0 / 21.0),
                ("Memphis", 1.0 / 7.0),
            ],
        ),
    ];

    for (args, expected) in cases {
        let out = run(args, &ballots)?;

        for (city, probability) in expected {
            let got = out.score(city)?;
            assert!(
                (got - probability).abs() < 1e-8,
                "{args:?}, {city}: {got} vs {probability}"
            );
        }
    }

    Ok(())
}

#[test]
fn plackett_luce_recovers_noise_free_strengths() -> TestResult {
    let ballots = write_ballots("plackett-luce", &PLACKETT_LUCE_RECORD)?;
    let out = run(&["plackett-luce", "--tolerance", "1e-12"], &ballots)?;
    let weakest = out.score("c")?;

    for (item, ratio) in [("a", 3.0), ("b", 2.0)] {
        let got = out.score(item)? / weakest;
        assert!((got - ratio).abs() < 1e-10, "{item}/c: {got} vs {ratio}");
    }

    Ok(())
}

#[test]
fn ilsr_recovers_noise_free_strengths() -> TestResult {
    let ballots = write_ballots("ilsr", &PLACKETT_LUCE_RECORD)?;
    let out = run(&["i-luce-spectral-ranking"], &ballots)?;
    let weakest = out.score("c")?;

    for (item, ratio) in [("a", 3.0_f64), ("b", 2.0)] {
        let got = out.score(item)? - weakest;
        assert!(
            (got - ratio.ln()).abs() < 1e-8,
            "{item} - c: {got} vs ln {ratio}"
        );
    }

    Ok(())
}

#[test]
fn kemeny_reaches_the_exact_optimum_on_f1() -> TestResult {
    let ballots = f1_path();
    let thorough = run(&["kemeny", "--passes", "50"], &ballots)?;
    assert_eq!(
        kendall_distance(&thorough.order(), &ballots)?,
        F1_KEMENY_OPTIMUM
    );

    let default = kendall_distance(&run(&["kemeny"], &ballots)?.order(), &ballots)?;
    assert!(
        (F1_KEMENY_OPTIMUM..=F1_KEMENY_OPTIMUM + 1).contains(&default),
        "default insertion: {default}"
    );

    Ok(())
}

#[test]
fn partial_ballot_commands_agree_on_the_f1_champion() -> TestResult {
    let ballots = f1_path();

    for command in [
        "plackett-luce",
        "markov-chain",
        "i-luce-spectral-ranking",
        "borda-count",
        "kemeny",
    ] {
        let out = run(&[command], &ballots)?;
        assert_eq!(out.rows.len(), 24, "{command}");
        assert_eq!(out.order().first(), Some(&"VER"), "{command}");

        let distance = kendall_distance(&out.order(), &ballots)?;
        assert!(
            distance >= F1_KEMENY_OPTIMUM,
            "{command}: {distance} beats the exact optimum"
        );
    }

    Ok(())
}

#[test]
fn mallows_refuses_partial_ballots() -> TestResult {
    let out = invoke(&["mallows"], &f1_path())?;
    assert!(!out.status.success());
    assert!(out.stdout.is_empty());

    let stderr = String::from_utf8(out.stderr)?;
    assert!(stderr.contains("same item set"), "{stderr}");

    Ok(())
}
