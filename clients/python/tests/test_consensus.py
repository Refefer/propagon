"""Rank-aggregation ("consensus") algorithms against independently known answers.

The Python counterpart of the core's ``tests/consensus.rs``, which documents
where each expected number comes from:

- **Tennessee**: 100 complete ballots over four cities. The Kemeny and footrule
  optima come from enumerating all 24 orders, the MC4 probabilities from solving
  the chain's balance equations in exact rationals, and the Mallows dispersion
  from its one-dimensional likelihood equation.
- **A noise-free Plackett-Luce record**: 60 ballots in which every order of
  three items appears exactly as often as Plackett-Luce predicts at strengths
  3 : 2 : 1, so 3 : 2 : 1 is the maximum-likelihood fit.
- **F1 2024** (``examples/rankings/f1-2024.rankings``): 24 real, partial
  ballots. Its Kemeny optimum, 665, comes from an exhaustive search run outside
  the library.

Borda and I-LSR fit ballots through ``fit_rankings``; Kemeny takes the pairs
that ``RankingsDataset.to_pairwise`` lowers the ballots to.
"""

import json
import math
from pathlib import Path

import propagon
import pytest
from conftest import TENNESSEE

TENNESSEE_CONSENSUS = ["Nashville", "Chattanooga", "Knoxville", "Memphis"]

# Each order of "abc" with its count out of 60 at strengths 3 : 2 : 1, e.g.
# P(a, b, c) = 3/6 * 2/3 = 1/3.
PLACKETT_LUCE_RECORD = [
    (20, ["a", "b", "c"]),
    (10, ["a", "c", "b"]),
    (15, ["b", "a", "c"]),
    (5, ["b", "c", "a"]),
    (6, ["c", "a", "b"]),
    (4, ["c", "b", "a"]),
]

F1_KEMENY_OPTIMUM = 665
F1_PATH = Path(__file__).resolve().parents[3] / "examples" / "rankings" / "f1-2024.rankings"


def expand(rows):
    """One ballot per voter from ``(count, order)`` rows."""
    return [list(order) for count, order in rows for _ in range(count)]


def f1_ballots():
    return [line.split() for line in F1_PATH.read_text().splitlines() if line.strip()]


def rankings(ballots):
    d = propagon.RankingsDataset()
    for ballot in ballots:
        d.push_ranking(ballot)
    return d


def pairwise(ballots):
    """Ballots lowered to ordered pairs by the library."""
    return rankings(ballots).to_pairwise()


def pairwise_by_hand(ballots):
    """Ballots lowered to ordered pairs here: one win per pair a ballot ranks."""
    d = propagon.PairwiseDataset()
    for ballot in ballots:
        for i, better in enumerate(ballot):
            for worse in ballot[i + 1:]:
                d.push(better, worse)
    return d


def order_of(model):
    return [name for name, _ in model.sorted_scores()]


def kendall_distance(order, ballots):
    """Ballot pairs that ``order`` ranks the other way round, counted here."""
    position = {name: at for at, name in enumerate(order)}
    return sum(
        position[better] > position[worse]
        for ballot in ballots
        for i, better in enumerate(ballot)
        for worse in ballot[i + 1:]
    )


def params_of(model):
    """The ``params`` object from the header line of a model's saved state."""
    return json.loads(model.save_state().splitlines()[0])["params"]


def test_borda_matches_the_tennessee_totals():
    scores = propagon.Borda().fit_rankings(rankings(expand(TENNESSEE))).scores()
    assert scores == {
        "Memphis": 126.0,
        "Nashville": 194.0,
        "Chattanooga": 173.0,
        "Knoxville": 107.0,
    }


def test_borda_on_partial_ballots_scores_by_position():
    # a: 2 + 0 + 1, b: 1 + 1 + 0, c: 0 + 2 (absent from the two-item ballot).
    d = rankings([["a", "b", "c"], ["b", "a"], ["c", "a", "b"]])
    assert propagon.Borda().fit_rankings(d).scores() == {"a": 3.0, "b": 2.0, "c": 2.0}


def test_to_pairwise_matches_pairs_built_by_hand():
    ballots = f1_ballots()
    lowered = pairwise(ballots)
    by_hand = pairwise_by_hand(ballots)
    assert len(lowered) == len(by_hand) == sum(len(b) * (len(b) - 1) // 2 for b in ballots)
    assert lowered.n_entities() == 24
    # Win counts depend only on the pairs, so they must agree exactly.
    assert propagon.Borda().fit(lowered).scores() == propagon.Borda().fit(by_hand).scores()


@pytest.mark.parametrize("algo", ["insertion", "diff-evo"])
def test_kemeny_finds_the_tennessee_optimum(algo):
    ballots = expand(TENNESSEE)
    order = order_of(propagon.Kemeny(algo=algo).fit(pairwise(ballots)))
    assert order == TENNESSEE_CONSENSUS
    assert kendall_distance(order, ballots) == 207


def test_footrule_finds_the_tennessee_optimum():
    model = propagon.Footrule().fit(rankings(expand(TENNESSEE)))
    assert order_of(model) == TENNESSEE_CONSENSUS
    assert params_of(model)["cost"] == 380


def test_mallows_recovers_the_tennessee_consensus_and_dispersion():
    model = propagon.Mallows().fit(rankings(expand(TENNESSEE)))
    assert order_of(model) == TENNESSEE_CONSENSUS

    params = params_of(model)
    assert params["mean_distance"] == pytest.approx(2.07, abs=1e-12)
    # The root of n*phi/(1-phi) - sum_j j*phi^j/(1-phi^j) = 2.07 for n = 4.
    assert params["phi"] == pytest.approx(0.6387947836666297, abs=1e-9)


@pytest.mark.parametrize(
    ("damping", "expected"),
    [
        (0.85, {"Nashville": 20 / 29, "Chattanooga": 120 / 667, "Knoxville": 40 / 483, "Memphis": 1 / 21}),
        (0.5, {"Nashville": 2 / 5, "Chattanooga": 4 / 15, "Knoxville": 4 / 21, "Memphis": 1 / 7}),
    ],
)
def test_mc4_matches_the_exact_stationary_distribution(damping, expected):
    scores = propagon.Mc4(damping=damping).fit(rankings(expand(TENNESSEE))).scores()
    assert scores == pytest.approx(expected, abs=1e-8)


@pytest.mark.parametrize(("tolerance", "limit"), [(None, 1e-6), (1e-12, 1e-10)])
def test_plackett_luce_recovers_noise_free_strengths(tolerance, limit):
    fitter = propagon.PlackettLuce() if tolerance is None else propagon.PlackettLuce(tolerance=tolerance)
    scores = fitter.fit(rankings(expand(PLACKETT_LUCE_RECORD))).scores()
    assert scores["a"] / scores["c"] == pytest.approx(3.0, abs=limit)
    assert scores["b"] / scores["c"] == pytest.approx(2.0, abs=limit)


def test_ilsr_on_ballots_recovers_noise_free_strengths():
    # I-LSR maximizes the Plackett-Luce likelihood and reports log-strengths.
    scores = propagon.ILsr().fit_rankings(rankings(expand(PLACKETT_LUCE_RECORD))).scores()
    assert scores["a"] - scores["c"] == pytest.approx(math.log(3.0), abs=1e-8)
    assert scores["b"] - scores["c"] == pytest.approx(math.log(2.0), abs=1e-8)


def test_kemeny_reaches_the_exact_optimum_on_f1():
    ballots = f1_ballots()
    pairs = pairwise(ballots)

    thorough = propagon.Kemeny(passes=propagon.KemenyPasses.fixed(50)).fit(pairs)
    assert kendall_distance(order_of(thorough), ballots) == F1_KEMENY_OPTIMUM

    default = kendall_distance(order_of(propagon.Kemeny().fit(pairs)), ballots)
    assert F1_KEMENY_OPTIMUM <= default <= F1_KEMENY_OPTIMUM + 1


@pytest.mark.parametrize(
    "fit",
    [
        lambda ballots: propagon.PlackettLuce().fit(rankings(ballots)),
        lambda ballots: propagon.Mc4().fit(rankings(ballots)),
        lambda ballots: propagon.ILsr().fit_rankings(rankings(ballots)),
        lambda ballots: propagon.Borda().fit_rankings(rankings(ballots)),
        lambda ballots: propagon.Kemeny().fit(pairwise(ballots)),
    ],
    ids=["plackett-luce", "mc4", "i-lsr", "borda", "kemeny"],
)
def test_partial_ballot_fitters_agree_on_the_f1_champion(fit):
    ballots = f1_ballots()
    order = order_of(fit(ballots))
    assert len(order) == 24
    assert order[0] == "VER"
    # 665 is the exact optimum, so no order can score below it.
    assert kendall_distance(order, ballots) >= F1_KEMENY_OPTIMUM


def test_mallows_refuses_partial_ballots():
    with pytest.raises(propagon.InvalidInputError, match="same item set"):
        propagon.Mallows().fit(rankings(f1_ballots()))


def test_plackett_luce_scores_sum_to_one_on_a_connected_record():
    scores = propagon.PlackettLuce().fit(rankings(expand(PLACKETT_LUCE_RECORD))).scores()
    assert math.fsum(scores.values()) == pytest.approx(1.0, abs=1e-12)
