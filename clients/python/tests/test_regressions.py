"""Regression checks for core fixes, exercised through the Python surface.

Each test pins a defect that once returned a wrong answer (or panicked)
without raising, so the binding is known to carry the corrected behavior.
"""

import json
import math

import pytest

import propagon as pg


def _params(model):
    return json.loads(model.save_state().splitlines()[0])["params"]


def test_lsr_recovers_head_to_head_strength_ratio():
    d = pg.PairwiseDataset()
    d.push("a", "b", 3.0)
    d.push("b", "a", 1.0)
    s = pg.Lsr().fit(d).scores()
    assert s["a"] - s["b"] == pytest.approx(math.log(3), abs=1e-9)


@pytest.mark.parametrize(
    ("estimator", "steps"), [("power-method", 10000), ("monte-carlo", 1000)]
)
def test_lsr_default_steps_follow_the_estimator(estimator, steps):
    d = pg.PairwiseDataset()
    d.push("a", "b", 1.0)
    d.push("b", "a", 1.0)
    assert _params(pg.Lsr(estimator=estimator).fit(d))["steps"] == steps
    assert _params(pg.Lsr(estimator=estimator, steps=7).fit(d))["steps"] == 7


def test_zero_budgets_are_invalid_input():
    d = pg.PairwiseDataset()
    d.push("a", "b", 1.0)
    with pytest.raises(pg.InvalidInputError):
        pg.Lsr(steps=0).fit(d)
    with pytest.raises(pg.InvalidInputError):
        pg.Kemeny(passes=pg.KemenyPasses.fixed(0)).fit(d)


def test_fractional_weights_are_not_truncated():
    d = pg.PairwiseDataset()
    d.push("best", "mid", 0.5)
    d.push("mid", "low", 0.5)
    d.push("best", "low", 0.5)
    d.push("low", "best", 0.25)

    kemeny = pg.Kemeny(min_obs=0).fit(d).sorted_scores()
    assert [name for name, _ in kemeny] == ["best", "mid", "low"]

    es_rum = pg.EsRum(passes=20, min_obs=0).fit(d).sorted_scores()
    assert len(es_rum) == 3
    assert es_rum[0][0] == "best"
    assert all(math.isfinite(v) for _, v in es_rum)


def test_copeland_ignores_self_comparisons():
    d = pg.PairwiseDataset()
    d.push("a", "b", 1.0)
    d.push("b", "b", 5.0)
    assert pg.Copeland().fit(d).scores() == {"a": 1.0, "b": 0.0}


def test_log_pool_skip_pools_over_quoting_sources():
    d = pg.ForecastDataset()
    d.push_source("s1", [("a", 0.5), ("b", 0.45), ("c", 0.05)])
    d.push_source("s2", [("a", 0.5), ("b", 0.5)])
    s = pg.OpinionPool(kind="logarithmic", missing="skip").fit(d).scores()
    assert s["c"] < s["b"] < s["a"]
    assert sum(s.values()) == pytest.approx(1.0)


@pytest.mark.parametrize("alpha", [1.0, 1.01])
def test_katz_slow_divergence_raises(alpha):
    g = pg.GraphDataset()
    g.push("a", "b", 1.0)
    g.push("b", "a", 1.0)
    with pytest.raises(pg.NumericError):
        pg.Katz(alpha=alpha).fit(g)


def _rps():
    d = pg.GamesDataset()
    for x, y in [("a", "b"), ("b", "c"), ("c", "a")]:
        d.push_pair(x, y, 4.0)
        d.push_pair(y, x, 1.0)
    return d


def test_melo_learns_cyclic_win_rates():
    algo = pg.MElo(
        k=1, lr_rating=0.01, lr_vector=0.01, initial_rating=0.0, init_scale=0.5, seed=2018
    )
    m = algo.init()
    d = _rps()
    for _ in range(3000):
        algo.update(m, d)

    rows = {r["id"]: r for r in map(json.loads, m.save_state().splitlines()[1:])}

    def p(a, b):
        ra, rb = rows[a], rows[b]
        logit = ra["s"] - rb["s"] + ra["c"][0] * rb["c"][1] - ra["c"][1] * rb["c"][0]
        return 1.0 / (1.0 + math.exp(-logit))

    # Each edge of the cycle is won 4 times out of 5.
    for a, b in [("a", "b"), ("b", "c"), ("c", "a")]:
        assert p(a, b) == pytest.approx(0.8, abs=0.02)


def test_melo_k_mismatch_raises_instead_of_panicking():
    d = _rps()
    built = pg.MElo(k=1)
    m = built.fit(d)
    with pytest.raises(pg.ParamMismatchError):
        pg.MElo(k=2).update(m, d)


def test_single_scale_fitters_reject_disconnected_data():
    d = pg.PairwiseDataset()
    for w, l in [("a", "b"), ("b", "a"), ("x", "y"), ("y", "x")]:
        d.push(w, l, 1.0)
    for algo in (pg.Massey(), pg.HodgeRank(), pg.ILsr(), pg.ThurstoneMosteller()):
        with pytest.raises(pg.NumericError, match="disconnected"):
            algo.fit(d)


def test_failed_update_leaves_the_model_untouched():
    algo = pg.Glicko2()
    seed = pg.GamesDataset()
    seed.push_pair("a", "b")
    m = algo.fit(seed)
    before = m.save_state()

    bad = pg.GamesDataset()
    bad.push_pair("b", "a")
    bad.new_period()
    bad.push_game(["a", "b"], ["c"], pg.GameOutcome.side1_win())
    with pytest.raises(pg.InvalidInputError):
        algo.update(m, bad)
    assert m.save_state() == before


def test_lsr_settles_on_a_bipartite_schedule():
    d = pg.PairwiseDataset()
    d.push("a", "b", 3.0)
    d.push("b", "a", 1.0)
    odd = pg.Lsr(steps=301).fit(d).scores()
    even = pg.Lsr(steps=302).fit(d).scores()
    assert odd == pytest.approx(even, abs=1e-9)


def test_portfolio_kelly_reaches_the_optimum_near_the_cap():
    # Three strong bets want nearly the whole bankroll; the solver used to
    # stall at 0.3233 each after hitting the cap.
    stakes = pg.portfolio_kelly([(0.9, 2.0)] * 3)
    assert stakes == pytest.approx([0.33279] * 3, abs=1e-5)
    assert sum(stakes) < 1.0


def test_portfolio_kelly_sizes_risky_bets_against_a_sure_one():
    stakes = pg.portfolio_kelly([(1.0, 0.5), (0.6, 3.0), (0.4, 1.0)])
    assert stakes == pytest.approx([0.64, 0.36, 0.0], abs=1e-9)


def test_whr_heavy_record_is_centred_on_the_anchor():
    # Per-player sweeps barely move the common offset when game counts dwarf
    # the prior draw; the fit used to return a = 68, b = -2 here.
    d = pg.PairwiseDataset()
    d.push("a", "b", 6000.0)
    d.push("b", "a", 4000.0)
    s = pg.Whr().fit(d).scores()
    assert s["a"] == pytest.approx(35.2, abs=0.1)
    assert s["a"] + s["b"] == pytest.approx(0.0, abs=0.01)


def test_offense_defense_without_total_support_is_an_error():
    d = pg.PairwiseDataset()
    for scorer, opponent, points in [("a", "b", 3), ("b", "c", 2), ("c", "a", 1), ("a", "c", 5)]:
        d.push(scorer, opponent, float(points))
    with pytest.raises(pg.NumericError, match="total support"):
        pg.OffenseDefense().fit(d)


def test_blade_chest_weights_are_multiplicities_not_step_sizes():
    # Aggregated counts used to scale the SGD step: at 1000x the scores
    # overflowed to NaN and came back as a successful fit.
    def fit(scale):
        d = pg.PairwiseDataset()
        for w, l, x in [("a", "b", 8), ("b", "a", 2), ("b", "c", 8), ("c", "b", 2), ("a", "c", 9), ("c", "a", 1)]:
            d.push(w, l, x * scale)
        return pg.BladeChest().fit(d).scores()

    base, heavy = fit(1.0), fit(1000.0)
    assert all(math.isfinite(v) for v in heavy.values())
    assert heavy == pytest.approx(base, abs=1e-6)
    assert heavy["a"] > heavy["b"] > heavy["c"]


def test_fractional_kelly_accepts_its_documented_keyword():
    assert pg.fractional_kelly(0.6, 1.0, lambda_=0.5) == pytest.approx(0.1)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan")])
def test_count_fitters_reject_unusable_weights(bad):
    d = pg.PairwiseDataset()
    d.push("a", "b", 1.0)
    d.push("b", "a", 1.0)
    d.push("c", "a", bad)
    for algo in (pg.BradleyTerryMM(), pg.Lsr(), pg.RandomWalker(), pg.Colley()):
        with pytest.raises(pg.InvalidInputError):
            algo.fit(d)


def test_non_finite_reward_is_rejected():
    d = pg.RewardsDataset()
    d.push("x", 1.0)
    d.push("y", float("nan"))
    with pytest.raises(pg.InvalidInputError):
        pg.Bandit().fit(d)


def test_ranking_with_a_repeated_item_is_rejected():
    r = pg.RankingsDataset()
    with pytest.raises(pg.InvalidInputError):
        r.push_ranking(["a", "b", "a"])
    assert r.n_entities() == 0


def test_pagerank_damping_is_validated():
    g = pg.GraphDataset()
    g.push("a", "b", 1.0)
    g.push("b", "a", 1.0)
    with pytest.raises(pg.InvalidInputError):
        pg.PageRank(damping=1.5).fit(g)


def test_footrule_puts_a_unanimous_loser_last_on_partial_ballots():
    r = pg.RankingsDataset()
    r.push_ranking(["a", "b", "c", "d"])
    for top in ["a", "b", "c", "d"]:
        r.push_ranking([top, "z"])
    assert pg.Footrule().fit(r).sorted_scores()[-1][0] == "z"


def test_birank_alpha_and_beta_change_the_fit():
    def fit(**kw):
        g = pg.GraphDataset()
        for u, i, w in [("u1", "A", 3.0), ("u1", "B", 1.0), ("u2", "B", 1.0), ("u3", "A", 2.0)]:
            g.push(u, i, w)
        return pg.BiRank(iterations=200, **kw).fit(g).scores()

    assert fit(alpha=0.85, beta=0.85) != fit()
    assert fit(alpha=0.85, beta=0.85, seed=1) == pytest.approx(fit(alpha=0.85, beta=0.85), abs=1e-9)
    with pytest.raises(pg.InvalidInputError):
        fit(alpha=1.5)


def test_bt_mm_keeps_an_entity_orphaned_by_stripping():
    d = pg.PairwiseDataset()
    for w, l in [("a", "b"), ("b", "a"), ("top", "a"), ("top", "x")]:
        d.push(w, l, 1.0)
    assert set(pg.BradleyTerryMM().fit(d).scores()) == {"a", "b", "top", "x"}


def test_rank_centrality_errors_when_it_stops_at_the_cap():
    d = pg.PairwiseDataset()
    for i in range(59):
        d.push(f"e{i:02}", f"e{i + 1:02}", 2.0)
        d.push(f"e{i + 1:02}", f"e{i:02}", 1.0)
    with pytest.raises(pg.NumericError, match="raise iterations"):
        pg.RankCentrality().fit(d)


def test_online_update_rejects_a_differently_configured_updater():
    d = pg.GamesDataset()
    d.push_pair("a", "b")
    model = pg.Elo(k=16.0).fit(d)
    with pytest.raises(pg.ParamMismatchError):
        pg.Elo(k=32.0).update(model, d)
    pg.Elo(k=16.0).update(model, d)


def test_linear_pool_skip_pools_over_quoting_sources():
    d = pg.ForecastDataset()
    d.push_source("s1", [("a", 0.5), ("b", 0.45), ("c", 0.05)])
    d.push_source("s2", [("a", 0.5), ("b", 0.5)])
    s = dict(pg.OpinionPool(kind="linear", missing="skip").fit(d).scores())
    assert s["c"] == pytest.approx(0.05 / 1.025)
    assert s["a"] == pytest.approx(0.5 / 1.025)


def test_glicko2_idle_player_rd_grows():
    algo = pg.Glicko2()
    model = algo.init()
    first = pg.GamesDataset()
    first.push_pair("a", "b", 1.0)
    first.push_pair("c", "d", 1.0)
    algo.update(model, first)
    before = {name: p for name, p in model.players()}

    second = pg.GamesDataset()
    second.push_pair("a", "b", 1.0)
    algo.update(model, second)
    after = {name: p for name, p in model.players()}

    assert after["c"].rd > before["c"].rd
    assert after["c"].r == before["c"].r


def test_btm_mm_fake_games_rank_a_winless_entity():
    d = pg.PairwiseDataset()
    for w, l in [("a", "b"), ("b", "a"), ("b", "c"), ("c", "b"), ("a", "patsy")]:
        d.push(w, l, 1.0)
    s = dict(pg.BradleyTerryMM(create_fake_games=0.1).fit(d).scores())
    assert 0.0 < s["patsy"] < s["a"]


def test_melo_default_learning_rate_stays_calibrated():
    d = pg.GamesDataset()
    for i in range(1000):
        if i % 5 < 3:
            d.push_pair("a", "b", 1.0)
        else:
            d.push_pair("b", "a", 1.0)
    algo = pg.MElo(k=0)
    model = algo.init()
    algo.update(model, d)
    # k = 0 is plain Elo in nats: the gap is the log-odds, about 0.4 here.
    s = model.scores()
    assert 0.0 < s["a"] - s["b"] < 1.5


def _uneven_pairs():
    d = pg.PairwiseDataset()
    names = ["a", "b", "c", "d", "e"]
    for i, hi in enumerate(names):
        for j in range(i + 1, len(names)):
            if (i, j) in ((0, 4), (1, 3)):
                continue
            d.push(hi, names[j], float(2 + i + 2 * j))
            d.push(names[j], hi, 1.0)
    return d


@pytest.mark.parametrize(
    "algo",
    [
        lambda: pg.BradleyTerryMM(iterations=1),
        lambda: pg.ThurstoneMosteller(iterations=1),
        lambda: pg.ILsr(outer=1),
        lambda: pg.Whr(iterations=1),
        lambda: pg.Keener(iterations=1),
        lambda: pg.RandomWalker(iterations=1),
        lambda: pg.Colley(iterations=1),
        lambda: pg.Massey(iterations=1),
        lambda: pg.HodgeRank(iterations=1),
    ],
)
def test_exhausted_budget_raises(algo):
    with pytest.raises(pg.NumericError, match="did not converge"):
        algo().fit(_uneven_pairs())


def test_default_budgets_converge_on_the_same_data():
    d = _uneven_pairs()
    for algo in (pg.BradleyTerryMM(), pg.ThurstoneMosteller(), pg.ILsr(), pg.Whr(), pg.Colley()):
        assert len(algo.fit(d).scores()) == 5


def _endorsements():
    g = pg.GraphDataset()
    for src, dst in [("a", "b"), ("b", "c"), ("c", "a"), ("a", "c"), ("d", "a"), ("c", "d")]:
        g.push(src, dst, 1.0)
    return g


def test_pagerank_stops_at_its_tolerance():
    g = _endorsements()
    loose = pg.PageRank(tolerance=1e-3).fit(g).scores()
    tight = pg.PageRank(tolerance=1e-13).fit(g).scores()
    assert sum(tight.values()) == pytest.approx(1.0)
    assert max(abs(loose[k] - tight[k]) for k in tight) < 1e-2
    assert loose != tight


@pytest.mark.parametrize(
    "fit",
    [
        lambda: pg.PageRank(iterations=2).fit(_endorsements()),
        lambda: pg.BiRank(iterations=2, alpha=0.85, beta=0.85).fit(_endorsements()),
        lambda: pg.Lsr(steps=2).fit(_uneven_pairs()),
    ],
)
def test_power_iterations_raise_when_the_budget_runs_out(fit):
    with pytest.raises(pg.NumericError, match="did not converge"):
        fit()


def test_lsr_monte_carlo_runs_exactly_its_steps():
    m = pg.Lsr(estimator="monte-carlo", steps=50, tolerance=1e-300).fit(_uneven_pairs())
    assert len(m.scores()) == 5


def test_bradley_terry_lbfgs_reaches_the_mle():
    d = _uneven_pairs()
    lr = pg.BradleyTerryLR().fit(d).scores()
    mm = {k: math.log(v) for k, v in pg.BradleyTerryMM(tolerance=1e-12).fit(d).scores().items()}
    centre = lambda s: {k: v - sum(s.values()) / len(s) for k, v in s.items()}
    lr, mm = centre(lr), centre(mm)
    assert max(abs(lr[k] - mm[k]) for k in mm) < 1e-6


def test_bradley_terry_lbfgs_needs_a_penalty_for_an_unbeaten_entity():
    d = pg.PairwiseDataset()
    d.push("a", "b", 5.0)
    with pytest.raises(pg.NumericError, match="l2 > 0"):
        pg.BradleyTerryLR().fit(d)
    s = pg.BradleyTerryLR(l2=0.01).fit(d).scores()
    assert s["a"] > s["b"] and math.isfinite(s["a"])


def test_bradley_terry_lbfgs_raises_when_the_budget_runs_out():
    with pytest.raises(pg.NumericError, match="did not converge"):
        pg.BradleyTerryLR(iterations=1).fit(_uneven_pairs())


def test_es_rum_virtual_games_bound_an_undefeated_entity():
    # An undefeated entity has no finite likelihood optimum; the default
    # virtual games against an average opponent keep its lead modest.
    d = pg.PairwiseDataset()
    for _ in range(3):
        d.push("champ", "mid")
        d.push("mid", "low")
    d.push("low", "mid")

    def gap(**kw):
        s = pg.EsRum(mode="fixed-sigma", **kw).fit(d).scores()
        return s["champ"] - s["mid"]

    assert gap() < 4.0
    assert gap(virtual_games=0.0) > 2.0 * gap()


def test_es_rum_rejects_negative_regularizers():
    d = pg.PairwiseDataset()
    d.push("a", "b")
    d.push("b", "a")
    for kw in ({"sigma_shrinkage": -1.0}, {"virtual_games": -1.0}):
        with pytest.raises(pg.InvalidInputError):
            pg.EsRum(**kw).fit(d)


def test_es_rum_search_sizes_are_configurable_and_validated():
    d = pg.PairwiseDataset()
    for _ in range(4):
        d.push("a", "b")
        d.push("b", "c")
    d.push("b", "a")
    d.push("c", "b")

    small = pg.EsRum(
        passes=20,
        individual_candidates=4,
        individual_blend=1,
        population=pg.RumPopulation.fixed(6, 2),
    ).fit(d)
    assert [n for n, _ in small.sorted_scores()] == ["a", "b", "c"]
    assert small.scores() != pg.EsRum(passes=20).fit(d).scores()

    for kw in (
        {"individual_blend": 0},
        {"individual_candidates": 2},
        {"population": pg.RumPopulation.fixed(4, 5)},
    ):
        with pytest.raises(pg.InvalidInputError):
            pg.EsRum(**kw).fit(d)


def test_es_rum_distributions_and_objectives():
    d = pg.PairwiseDataset()
    for _ in range(4):
        d.push("a", "b")
        d.push("b", "c")
    d.push("b", "a")
    d.push("c", "b")

    fits = {}
    for distribution in ("gaussian", "logistic", "laplace", "gumbel", "empirical"):
        for objective in ("log-likelihood", "brier"):
            m = pg.EsRum(distribution=distribution, objective=objective, passes=20).fit(d)
            assert [n for n, _ in m.sorted_scores()] == ["a", "b", "c"]
            fits[distribution, objective] = m.scores()
    # The settings are real inputs: each combination is a different fit.
    assert len({tuple(sorted(s.items())) for s in fits.values()}) == len(fits)

    for kw in ({"distribution": "cauchy"}, {"objective": "accuracy"}, {"search": "cma"}):
        with pytest.raises(pg.InvalidInputError):
            pg.EsRum(**kw)


def test_es_rum_natural_search():
    d = pg.PairwiseDataset()
    for _ in range(4):
        d.push("a", "b")
        d.push("b", "c")
    d.push("b", "a")
    d.push("c", "b")

    natural = pg.EsRum(search="natural", passes=30).fit(d)
    assert [n for n, _ in natural.sorted_scores()] == ["a", "b", "c"]
    assert natural.scores() != pg.EsRum(passes=30).fit(d).scores()

    adam = pg.EsRum(search="natural-adam", passes=30).fit(d)
    assert [n for n, _ in adam.sorted_scores()] == ["a", "b", "c"]
    assert adam.scores() != natural.scores()
    with pytest.raises(pg.InvalidInputError):
        pg.EsRum(search="natural", individual_candidates=1, individual_blend=1).fit(d)

