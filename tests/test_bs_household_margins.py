# PopulationSim
# See full license in LICENSE.txt.
"""Preserve household counts in each cell and for each selected donor."""

import numpy as np
import pandas as pd
import pytest

from populationsim.balancing import simul_balancer
from populationsim.core import config
from populationsim.integerizing import bs_options, controlled_search, path_record
from populationsim.integerizing.household_margins import (
    allocate_households,
    integerize_with_margins,
)
from populationsim.steps import sub_balancing as step
from tests.settings_isolation import patch_settings

SETTING = "INTEGERIZER_ENFORCE_HOUSEHOLD_MARGINS"


def test_floor_excess_needs_reopened_edge():
    weights = np.array([[1.0, 1.0], [0.0, 0.0]])
    totals = np.array([1, 1])
    allowed = np.ones_like(weights, dtype=bool)
    x, stats = allocate_households(weights, totals, totals, allowed)
    assert x.sum(1).tolist() == x.sum(0).tolist() == [1, 1]
    assert stats["reopened_units"] == stats["withdrawn_units"] == 1

    allowed[1, :] = False
    with pytest.raises(ValueError, match="shortfall=1"):
        allocate_households(weights, totals, totals, allowed)


def test_positive_edges_and_fractional_costs():
    weights = np.array([[1.1, 0.9], [0.9, 0.1]])
    x, stats = allocate_households(weights, [2, 1], [2, 1], weights > 0)
    assert x.tolist() == [[1, 1], [1, 0]]
    assert stats["path"] == "ceil"

    weights = np.array([[2.0, 0.0], [0.1, 1.0]])
    x, stats = allocate_households(weights, [1, 3], [3, 1], np.ones((2, 2), bool))
    assert x.tolist() == [[1, 0], [2, 1]]
    assert stats["path"] == "expanded"
    assert stats["reopened_units"] == 0


def test_reopening_has_priority_over_distance():
    weights = np.array([[1, 0.01, 0], [0, 1, 0.01], [0, 0, 0]])
    allowed = np.ones_like(weights, dtype=bool)
    allowed[2, 1:] = False
    x, stats = allocate_households(weights, [1] * 3, [1] * 3, allowed)
    assert x.tolist() == [[0, 1, 0], [0, 0, 1], [1, 0, 0]]
    assert stats["reopened_units"] == 1


def test_unequal_margins_fail():
    with pytest.raises(ValueError, match="shortfall=2"):
        allocate_households([[1]], [3], [1], [[True]])


@pytest.mark.parametrize(
    "weight,cell,donor,allowed",
    [
        (-1, 1, 1, True),
        (np.inf, 1, 1, True),
        (np.nan, 1, 1, True),
        (1, 0.5, 0.5, True),
        (1, -1, -1, True),
        (1, 1, 1, np.nan),
        (1, 2**63, 2**63, True),
        (1, 10**14, 10**14, True),
    ],
)
def test_invalid_input_fails(weight, cell, donor, allowed):
    with pytest.raises(ValueError):
        allocate_households([[weight]], [cell], [donor], [[allowed]])


@pytest.fixture
def settings(monkeypatch, tmp_path):
    values = patch_settings(
        monkeypatch,
        {
            "INTEGERIZER_ROUNDING": "controlled",
            "SUB_BALANCE_WITH_FLOAT_SEED_WEIGHTS": False,
            "INTEGERIZER_PATH_RECORD": True,
            SETTING: True,
        },
    )
    monkeypatch.setattr(
        config,
        "build_output_file_path",
        lambda name, use_prefix=None: str(tmp_path / name),
    )
    bs_options.reset_for_tests()
    path_record.reset_for_tests()
    yield values
    bs_options.reset_for_tests()
    path_record.reset_for_tests()


def _problem(donors=(1, 1), cells=(1, 1)):
    ids = pd.Index([30, 10, 20][: len(donors)], name="hh_id")
    zones = [8, 4, 6][: len(cells)]
    return dict(
        incidence_df=pd.DataFrame({"hh": 1, "person": 1}, index=ids),
        parent_weights=pd.Series(donors, index=ids),
        sub_controls_df=pd.DataFrame({"hh": cells, "person": cells}, index=zones),
        control_spec=pd.DataFrame(
            {
                "target": ["hh", "person"],
                "importance": [10000, 10],
                "geography": "Z",
            }
        ),
        total_hh_control_col="hh",
        parent_geography="P",
        parent_id=42,
        sub_geographies=["Z"],
        crosswalk_df=pd.DataFrame({"P": 42, "Z": zones}),
        use_numba=False,
        numba_precision="float64",
    )


def _balance_to(monkeypatch, weights):
    """Reproduce a final iterate, including an in-place change of its input."""

    def kernel(*args):
        initial = args[8]
        initial[:] = weights
        return initial, np.ones_like(args[11]), (True, 1, 0, 0)

    monkeypatch.setattr(simul_balancer, "np_simul_balancer_py", kernel)


def _report(tmp_path):
    rows = pd.read_csv(tmp_path / "household_margins.csv")
    assert len(rows) == 1
    row = rows.iloc[0]
    assert row.trace_label == "P_42" and row.geography == "Z"
    assert row.cell_diff == row.donor_diff == 0
    assert row.elapsed_s >= 0
    return row


def test_valid_result_unchanged(settings, tmp_path):
    problem = _problem(donors=(2, 1), cells=(1, 2))
    del settings[SETTING]
    original = step.balance_and_integerize(**problem)
    assert not (tmp_path / "household_margins.csv").exists()
    settings[SETTING] = True
    checked = step.balance_and_integerize(**problem)
    pd.testing.assert_frame_equal(checked, original, check_exact=True)
    assert _report(tmp_path).path == "unchanged"


def test_parent_counts_not_only_cell_totals(monkeypatch, settings, tmp_path):
    _balance_to(monkeypatch, [[0.3, 1.7], [0.2, 0.8]])
    problem = _problem(donors=(2, 1), cells=(2, 1))
    settings[SETTING] = False
    original = step.balance_and_integerize(**problem)
    assert original.groupby("Z", sort=False).integer_weight.sum().tolist() == [2, 1]
    assert original.groupby("hh_id").integer_weight.sum().to_dict() != {30: 2, 10: 1}
    settings[SETTING] = True
    result = step.balance_and_integerize(**problem)
    assert result.integer_weight.tolist() == [1, 1, 1, 0]
    assert result.balanced_weight.tolist() == [0.3, 1.7, 0.2, 0.8]
    assert _report(tmp_path).trigger == "mismatch"


@pytest.mark.parametrize("fast", [False, True])
def test_zero_target_and_sparse_output(monkeypatch, settings, tmp_path, fast):
    settings.update(STORE_POSITIVE_WEIGHT_ROWS_ONLY=True, FAST_PATHS=fast)
    _balance_to(monkeypatch, [[1, 1], [0, 0]])
    problem = _problem(donors=(1, 0, 1), cells=(1, 0, 1))
    result = step.balance_and_integerize(**problem)
    assert result.groupby("Z").integer_weight.sum().to_dict() == {8: 1, 6: 1}
    assert result.groupby("hh_id").integer_weight.sum().to_dict() == {30: 1, 20: 1}
    assert result.index.tolist()[:2] == [0, 2]
    assert result.balanced_weight.tolist() == [1, 1, 0]
    row = _report(tmp_path)
    assert row.path == "reopened" and row.trigger == "floor_excess"
    assert row.cell_floor_excess == row.withdrawn_units == row.reopened_units == 1
    paths = pd.read_csv(tmp_path / "integerizer_paths.csv")
    assert paths.row_type.tolist() == ["outcome"]
    assert paths.outcome.tolist() == ["simultaneous"]


def test_donor_order_and_cell_labels(monkeypatch, settings, tmp_path):
    problem = _problem(donors=(2, 1), cells=(1, 2))
    problem["incidence_df"] = problem["incidence_df"].iloc[::-1]
    _balance_to(monkeypatch, [[2, 1], [0, 0]])
    balance = step.do_simul_balancing

    def shuffled(**kwargs):
        weights, status = balance(**kwargs)
        return weights.iloc[::-1, ::-1], status

    monkeypatch.setattr(step, "do_simul_balancing", shuffled)
    result = step.balance_and_integerize(**problem)
    assert result.hh_id.tolist() == [30, 10, 30, 10]
    assert result.Z.tolist() == [8, 8, 4, 4]
    assert result.balanced_weight.tolist() == [2, 1, 0, 0]
    assert result.groupby("hh_id").integer_weight.sum().to_dict() == {30: 2, 10: 1}
    assert _report(tmp_path).reopened_units == 2


def test_repair_rejects_reordered_cell_targets(settings, tmp_path):
    problem = _problem(donors=(2, 1), cells=(1, 2))
    parent = problem["parent_weights"]
    zones = pd.Series(["Z_8", "Z_4"], index=[8, 4])
    weights = pd.DataFrame({"Z_8": [2.0, 1.0], "Z_4": 0.0}, index=parent.index)
    with pytest.raises(ValueError, match="cell target.*order"):
        integerize_with_margins(
            step.do_simul_integerizing,
            parent,
            pd.DataFrame(True, index=parent.index, columns=zones.values),
            trace_label="P_42",
            sub_geography="Z",
            sub_control_zones=zones,
            sub_controls_df=problem["sub_controls_df"].iloc[::-1],
            total_hh_control_col="hh",
            sub_weights=weights,
        )
    assert not (tmp_path / "household_margins.csv").exists()


@pytest.mark.parametrize("key", ["parent_weights", "incidence_df", "sub_controls_df"])
def test_duplicate_ids_rejected(settings, key):
    problem = _problem()
    problem[key].index = pd.Index([8, 8], name=problem[key].index.name)
    with pytest.raises(ValueError, match="P_42.*unique"):
        step.balance_and_integerize(**problem)


def test_unequal_margins_name_the_area(settings):
    with pytest.raises(ValueError, match="P_42.*shortfall=1"):
        step.balance_and_integerize(**_problem(donors=(2, 1)))


def test_solver_failure_does_not_reopen_edges(monkeypatch, settings):
    _balance_to(monkeypatch, [[1, 1], [0, 0]])
    monkeypatch.setattr(
        controlled_search, "_min_cost_flow", lambda *args: ("BAD_RESULT", None)
    )
    with pytest.raises(RuntimeError, match="P_42.*ceil.*BAD_RESULT"):
        step.balance_and_integerize(**_problem())


def test_only_last_level(monkeypatch, settings, tmp_path):
    problem = _problem()
    problem["sub_geographies"].append("child")
    _balance_to(monkeypatch, [[1, 1], [0, 0]])
    result = step.balance_and_integerize(**problem)
    assert result.groupby("Z").integer_weight.sum().to_dict() == {8: 2, 4: 1}
    assert not (tmp_path / "household_margins.csv").exists()


@pytest.mark.parametrize(
    "key, value",
    [
        (SETTING, "true"),
        ("INTEGERIZER_ROUNDING", "round"),
        ("SUB_BALANCE_WITH_FLOAT_SEED_WEIGHTS", True),
        ("USE_CVXPY", True),
    ],
)
def test_incompatible_options_refused(settings, key, value):
    settings[key] = value
    with pytest.raises(ValueError, match=key):
        step.balance_and_integerize(**_problem())


def test_sparse_step_counts_zero_targets(monkeypatch, settings, tmp_path):
    from tests.test_bs_positive_weight_rows import (
        _run_sub_balancing,
        _sub_balancing_problem,
    )

    problem = _sub_balancing_problem({10: [2, 1, 0, 3, 1, 1], 11: [1, 0, 0, 2, 0, 1]})
    controls = problem[3]["TAZ"]
    controls.loc[1] = [8, 3]
    controls.loc[2] = [0, 0]
    added = _run_sub_balancing(monkeypatch, settings, problem, True)
    result = added["TAZ_weights_sparse"]
    assert result.groupby("TAZ").integer_weight.sum().to_dict() == {1: 8, 3: 4}
    assert result.groupby("hh_id").integer_weight.sum().to_dict() == {
        1: 3,
        2: 1,
        4: 5,
        5: 1,
        6: 2,
    }
    report = pd.read_csv(tmp_path / "household_margins.csv")
    assert report.trace_label.tolist() == ["TRACT_10", "TRACT_11"]
    assert (report[["cell_diff", "donor_diff"]] == 0).all().all()


def test_repair_ties_follow_ids_not_input_order(monkeypatch, settings):
    _balance_to(monkeypatch, [[1, 1], [0, 0]])
    problem = _problem()
    before = step.balance_and_integerize(**problem)
    problem["parent_weights"] = problem["parent_weights"].iloc[::-1]
    after = step.balance_and_integerize(**problem)
    assert after.hh_id.tolist() == [10, 30, 10, 30]
    keys = ["Z", "hh_id"]
    pd.testing.assert_series_equal(
        before.set_index(keys).integer_weight.sort_index(),
        after.set_index(keys).integer_weight.sort_index(),
    )


def test_no_supply_and_no_cells(settings, tmp_path):
    settings["STORE_POSITIVE_WEIGHT_ROWS_ONLY"] = True
    result = step.balance_and_integerize(**_problem(donors=(0, 0), cells=()))
    assert result.empty
    assert result.columns.tolist() == [
        "hh_id",
        "Z",
        "balanced_weight",
        "integer_weight",
        "P",
    ]
    assert _report(tmp_path).trigger == "empty"


def test_balancer_nan_is_not_an_allowed_zero(monkeypatch, settings):
    _balance_to(monkeypatch, [[1, 1], [np.nan, 0]])
    with pytest.raises(ValueError, match="P_42.*finite"):
        step.balance_and_integerize(**_problem())


def test_positive_but_forbidden_edge_stays_closed():
    x, stats = allocate_households(
        [[1, 0], [0, 1]], [1, 1], [1, 1], [[False, True], [True, True]]
    )
    assert x.tolist() == [[0, 1], [1, 0]]
    assert stats["reopened_units"] == 2


@pytest.mark.parametrize("bad_support", ["missing", "extra_donor", "blocked"])
def test_unknown_or_blocked_support_is_never_assumed(
    monkeypatch, settings, bad_support
):
    _balance_to(monkeypatch, [[1, 1], [0, 0]])
    balance = step.do_simul_balancing

    def restrict(**kwargs):
        weights, status = balance(**kwargs)
        if bad_support == "missing":
            del status["initial_support"]
        elif bad_support == "extra_donor":
            status["initial_support"].loc[999] = True
        else:
            status["initial_support"]["Z_4"] = False
        return weights, status

    monkeypatch.setattr(step, "do_simul_balancing", restrict)
    reason = "shortfall=1" if bad_support == "blocked" else "support"
    with pytest.raises(ValueError, match=f"P_42.*{reason}"):
        step.balance_and_integerize(**_problem())


def test_cost_overflow_on_reopening():
    with pytest.raises(ValueError, match="cost overflow.*shortfall=unknown.*requested=3000001"):
        allocate_households(
            [[3000000.0, 0.0], [0.0, 1.0]],
            [2999999, 2],
            [3000000, 1],
            [[True, True], [True, True]],
        )


def test_zero_supply():
    x, stats = allocate_households([[0, 0]], [0], [0, 0], [[False, False]])
    assert x.tolist() == [[0, 0]] and stats["path"] == "empty"


@pytest.mark.parametrize("positive", [False, True])
def test_cell_owned_by_two_parents(monkeypatch, settings, positive):
    from tests.test_bs_positive_weight_rows import (
        _run_sub_balancing,
        _sub_balancing_problem,
    )

    problem = _sub_balancing_problem({10: [2, 1, 0, 3, 1, 1], 11: [1, 0, 0, 2, 0, 1]})
    crosswalk = problem[1]
    crosswalk.loc[3] = crosswalk.iloc[1]
    crosswalk.loc[3, "TRACT"] = 11
    with pytest.raises(ValueError, match="multiple parents"):
        _run_sub_balancing(monkeypatch, settings, problem, positive)


def test_mixed_donor_ids_follow_stable_order(monkeypatch, settings):
    _balance_to(monkeypatch, [[1, 1], [0, 0]])
    problem = _problem()
    for key in ("parent_weights", "incidence_df"):
        problem[key].index = pd.Index([30, "A"], name="hh_id")
    before = step.balance_and_integerize(**problem)
    problem["parent_weights"] = problem["parent_weights"].iloc[::-1]
    after = step.balance_and_integerize(**problem)
    assert after.hh_id.tolist() == ["A", 30, "A", 30]
    keys = ["Z", "hh_id"]
    pd.testing.assert_series_equal(
        before.set_index(keys).integer_weight.sort_index(),
        after.set_index(keys).integer_weight.sort_index(),
    )


def test_repair_rejects_output_overflow(monkeypatch, settings):
    from populationsim.integerizing import household_margins

    monkeypatch.setattr(household_margins, "_OUTPUT_MAX", 1, raising=False)
    _balance_to(monkeypatch, [[3, 1], [0, 0]])
    with pytest.raises(ValueError, match="output range"):
        step.balance_and_integerize(**_problem(donors=(3, 1), cells=(2, 2)))


@pytest.mark.parametrize("positive", [False, True])
def test_missing_cell_mapping(monkeypatch, settings, positive):
    from tests.test_bs_positive_weight_rows import (
        _run_sub_balancing,
        _sub_balancing_problem,
    )

    problem = _sub_balancing_problem({10: [2, 1, 0, 3, 1, 1], 11: [1, 0, 0, 2, 0, 1]})
    get = step.inject.get_injectable

    def worker(key, default=None, **kwargs):
        if key == "is_sub_task":
            return True
        if key == "num_processes":
            return 1
        return get(key, default, **kwargs)

    monkeypatch.setattr(step.inject, "get_injectable", worker)
    problem[3]["TAZ"].loc[4] = [2, 1]
    with pytest.raises(ValueError, match="missing from crosswalk"):
        _run_sub_balancing(monkeypatch, settings, problem, positive)


def test_overfull_does_not_skip_control_validation(monkeypatch, settings):
    _balance_to(monkeypatch, [[1, 1], [0, 0]])
    problem = _problem()
    problem["control_spec"].loc[1, "importance"] = np.nan
    with pytest.raises(ValueError, match="importance.*NaN"):
        step.balance_and_integerize(**problem)


def test_ambiguous_raw_crosswalk_before_parent_filter(settings, monkeypatch):
    from importlib import import_module
    from types import SimpleNamespace

    setup = import_module("populationsim.steps.setup_data_structures")
    settings["geographies"] = ["REGION", "PUMA", "TAZ"]
    raw = pd.DataFrame({"REGION": [1, 1], "PUMA": [10, 11], "TAZ": [1, 1]})
    monkeypatch.setattr(
        setup.inject, "get_table", lambda name: SimpleNamespace(to_frame=lambda: raw)
    )
    monkeypatch.setattr(setup, "get_control_data_table", lambda g: raw.iloc[:1])
    with pytest.raises(ValueError, match="multiple parents"):
        setup.build_crosswalk_table()


@pytest.mark.parametrize("sparse", [True, False])
def test_coalesced_result_checked_against_unsliced_checkpoint(sparse):
    from populationsim.integerizing import household_margins

    controls = pd.Series([1, 1, 1], index=[1, 2, 3])
    weights = pd.DataFrame({"TAZ": [1, 2, 3], "integer_weight": [1, 1, 0]})
    if sparse:
        weights = weights.iloc[:2]
    with pytest.raises(ValueError, match="coalesced"):
        household_margins.check_coalesced(weights, "TAZ", controls)
    household_margins.check_coalesced(weights, "TAZ", pd.Series([1, 1, 0], index=[1, 2, 3]))


def test_two_workers_meet_all_published_cell_controls(tmp_path):
    from tests.test_bs_positive_weight_rows import REPO_ROOT, _run_mp_example

    ids, _ = _run_mp_example(
        tmp_path,
        "margins",
        True,
        INTEGERIZER_ENFORCE_HOUSEHOLD_MARGINS=True,
        INTEGERIZER_ROUNDING="controlled",
        SUB_BALANCE_WITH_FLOAT_SEED_WEIGHTS=False,
    )
    path = REPO_ROOT / "examples" / "example_test" / "data" / "taz_controls.csv"
    targets = pd.read_csv(path, index_col="TAZ").HHBASE
    pd.testing.assert_series_equal(
        ids.groupby("TAZ").size(), targets.sort_index(), check_names=False
    )


def test_missing_sparse_merge_is_not_a_complete_run():
    from populationsim.integerizing import household_margins

    names = {"Z_weights", "Z_weights_sparse"}
    with pytest.raises(ValueError, match="coalesce"):
        household_margins.margin_tables({"Z_weights"}, names, "Z")
    assert household_margins.margin_tables(names, names, "Z") == names


def test_resumed_worker_cannot_duplicate_a_parent_donor():
    from populationsim.integerizing import household_margins

    parent = pd.DataFrame({"P": 1, "hh_id": [3, 5], "integer_weight": [1, 1]})
    weights = parent.assign(Z=[4, 6])
    household_margins.check_parent_rows(weights, parent, "P", "hh_id")
    with pytest.raises(ValueError, match="parent donor"):
        household_margins.check_parent_rows(
            weights.assign(hh_id=3), parent, "P", "hh_id"
        )


def test_seed_parent_with_household_id_index():
    from populationsim.integerizing import household_margins

    weights = pd.DataFrame({"P": 1, "hh_id": [3, 5], "integer_weight": [1, 1]})
    parent = weights.set_index("hh_id", drop=False)
    household_margins.check_parent_rows(weights, parent, "P", "hh_id")


def test_duplicate_cell_before_zero_target_filter(settings, monkeypatch):
    from importlib import import_module
    from types import SimpleNamespace

    setup = import_module("populationsim.steps.setup_data_structures")
    settings["geographies"] = ["REGION", "PUMA", "TAZ"]
    walk = pd.DataFrame({"REGION": 1, "PUMA": 10, "TAZ": [1, 2]})
    totals = pd.DataFrame({"TAZ": [1, 1, 2], "HHBASE": [0, 1, 1]})
    monkeypatch.setattr(
        setup.inject, "get_table", lambda name: SimpleNamespace(to_frame=lambda: walk)
    )
    monkeypatch.setattr(setup, "get_control_data_table", lambda g: totals)
    with pytest.raises(ValueError, match="unique"):
        setup.build_crosswalk_table()


@pytest.mark.parametrize("positive", [False, True])
@pytest.mark.parametrize("defect", ["missing_parent", "filtered_crosswalk", "swapped"])
def test_resumed_step_checks_source_and_parent_coverage(monkeypatch, settings, positive, defect):
    from tests.test_bs_positive_weight_rows import (
        Table,
        _run_sub_balancing,
        _sub_balancing_problem,
    )

    problem = _sub_balancing_problem({10: [2, 1, 0, 3, 1, 1], 11: [1, 0, 0, 2, 0, 1]})
    raw = problem[1].copy()
    if defect == "missing_parent":
        problem[3]["TRACT"].drop(11, inplace=True)
        error = "missing from crosswalk"
    elif defect == "swapped":
        raw.loc[raw.TAZ.isin([1, 3]), "TRACT"] = [11, 10]
        error = "assignment.*crosswalk"
    else:
        raw = pd.concat([raw, raw.iloc[:1].assign(TRACT=99)])
        error = "multiple parents"
    tables = {"geo_cross_walk": Table(raw)}
    monkeypatch.setattr(step.inject, "get_table", tables.get)
    with pytest.raises(ValueError, match=error):
        _run_sub_balancing(monkeypatch, settings, problem, positive)


@pytest.mark.parametrize("positive", [False, True])
def test_parent_without_any_children_cannot_disappear(monkeypatch, settings, positive):
    from tests.test_bs_positive_weight_rows import (
        _run_sub_balancing,
        _sub_balancing_problem,
    )

    problem = _sub_balancing_problem({10: [2, 1, 0, 3, 1, 1], 11: [1, 0, 0, 2, 0, 1]})
    problem[1].drop(problem[1].index[problem[1].TAZ.eq(3)], inplace=True)
    problem[3]["TAZ"].drop(3, inplace=True)
    with pytest.raises(ValueError, match="parent donor"):
        _run_sub_balancing(monkeypatch, settings, problem, positive)


def test_parent_first_integerized_in_workers():
    from populationsim.integerizing import household_margins

    seed = pd.DataFrame({"P": [1, 2], "hh_id": [3, 5], "balanced_weight": 1.0})
    integer = seed.assign(integer_weight=1)
    parts = [integer.iloc[:1], integer.iloc[1:]]
    for old in (seed, None, integer.assign(hh_id=[7, 9])):
        pd.testing.assert_frame_equal(
            household_margins.parent_for_merge(old, parts, "P"), integer
        )
    assert household_margins.parent_for_merge(integer, [], "P") is integer
    with pytest.raises(ValueError, match="unsliced"):
        household_margins.parent_for_merge(integer, [parts[0]], "P")
    with pytest.raises(ValueError, match="parent donor"):
        household_margins.parent_for_merge(seed, [], "P")


def test_mirrored_resume_still_checks_both_tables():
    from populationsim.integerizing import household_margins

    names = {"Z_weights", "Z_weights_sparse"}
    assert household_margins.margin_tables(set(), names, "Z", names) == names
    assert household_margins.margin_tables({"Z_weights_sparse"}, names, "Z", names) == names
    with pytest.raises(ValueError, match="coalesce"):
        household_margins.margin_tables(set(), names, "Z", set())


def test_control_parent_column_must_match_crosswalk(settings, monkeypatch):
    from importlib import import_module
    from types import SimpleNamespace

    setup = import_module("populationsim.steps.setup_data_structures")
    settings["geographies"] = ["REGION", "PUMA", "TAZ"]
    walk = pd.DataFrame({"REGION": 1, "PUMA": [10, 11], "TAZ": [1, 2]})
    controls = walk.assign(PUMA=[11, 10], HHBASE=1)
    monkeypatch.setattr(
        setup.inject, "get_table", lambda name: SimpleNamespace(to_frame=lambda: walk)
    )
    monkeypatch.setattr(setup, "get_control_data_table", lambda g: controls)
    with pytest.raises(ValueError, match="control.*crosswalk"):
        setup.build_crosswalk_table()


def test_zeroed_donor_is_checked_before_reopening(monkeypatch, settings):
    _balance_to(monkeypatch, [[0.75, 0.0], [0.75, 0.0]])
    problem = _problem(donors=(1, 1), cells=(1, 1))
    problem["incidence_df"].loc[10, "person"] = np.nan
    problem["control_spec"].loc[1, "geography"] = "P"
    problem["sub_controls_df"].drop(columns="person", inplace=True)
    with pytest.raises(ValueError, match="incidence.*non-finite"):
        step.balance_and_integerize(**problem)


@pytest.mark.parametrize("stale", ["cells", "donors", "geography", "disabled"])
def test_resume_at_expansion_rejects_stale_weights(settings, monkeypatch, stale):
    from importlib import import_module

    expand = import_module("populationsim.steps.expand_households")
    settings.update(
        geographies=["R", "P", "Z"],
        household_id_col="hh_id",
        seed_geography="P",
        total_hh_control="num_hh",
        GROUP_BY_INCIDENCE_SIGNATURE=False,
    )
    parent = pd.DataFrame({"P": 1, "hh_id": [3, 5], "integer_weight": [3, 1]})
    children = parent.assign(
        Z=[1, 2], integer_weight=[2, 2] if stale == "cells" else [1, 3]
    )
    totals = pd.DataFrame({"num_hh": [1, 3]}, index=[1, 2])
    monkeypatch.setattr(expand.inject, "get_step_arg", lambda key, default=None: default)
    monkeypatch.setattr(expand.inject, "add_table", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        expand, "get_weight_table", lambda g, sparse=False: parent if g == "P" else children
    )
    monkeypatch.setattr(expand, "get_control_table", lambda g: totals)
    error = "unsliced controls" if stale == "cells" else "parent donor"
    if stale == "disabled":
        settings["NO_INTEGERIZATION_EVER"] = True
        error = "NO_INTEGERIZATION_EVER"
    if stale == "geography":
        from types import SimpleNamespace

        walk = pd.DataFrame({"R": 1, "P": [10, 20], "Z": [1, 2]})
        tables = {"geo_cross_walk": SimpleNamespace(to_frame=lambda: walk)}
        monkeypatch.setattr(expand.inject, "get_table", tables.get)
        parent = parent.assign(P=[10, 20], integer_weight=2)
        children = pd.concat([parent.assign(Z=z, integer_weight=1) for z in [1, 2]])
        totals["num_hh"] = 2
        error = "assignment.*crosswalk"
    with pytest.raises(ValueError, match=error):
        expand.expand_households()


@pytest.mark.parametrize(
    "models,expected",
    [
        (["initial_seed_balancing", "integerize_final_seed_weights"], None),
        (["sub_balancing.geography=P"], None),
        (["sub_balancing.geography=Z"], "weights"),
        (["_sub_balancing.geography=Z", "expand_households"], "expanded"),
        (["expand_households"], "expanded"),
        (["repop_balancing", "expand_households.repop;replace"], None),
        (["expand_households", "repop_setup_data_structures"], None),
    ],
)
def test_only_validate_active_parallel_household_stage(models, expected):
    from populationsim.integerizing import household_margins

    assert household_margins.merge_stage(models, "Z") == expected


@pytest.mark.parametrize("cells", [[1], [1, 2, 1, 2]])
def test_parallel_expansion_cannot_drop_or_duplicate_a_worker(cells):
    from populationsim.integerizing import household_margins

    targets = pd.Series([1, 1], index=[1, 2])
    household_margins.check_expanded(pd.DataFrame({"Z": [1, 2]}), "Z", targets)
    with pytest.raises(ValueError, match="expanded"):
        household_margins.check_expanded(pd.DataFrame({"Z": cells}), "Z", targets)


@pytest.mark.parametrize(
    "models,seed,redrawn",
    [
        (["expand_households"], "P", False),
        (["sub_balancing.geography=Z"], "P", False),
        (["integerize_final_seed_weights", "sub_balancing.geography=Z"], "P", True),
        (["integerize_final_seed_weights", "sub_balancing.geography=Z"], "S", False),
        (["sub_balancing.geography=P", "sub_balancing.geography=Z"], "S", True),
    ],
)
def test_parent_draw_must_belong_to_current_step(models, seed, redrawn):
    from populationsim.integerizing import household_margins as margins

    original = pd.DataFrame({"P": 10, "hh_id": [3, 5], "integer_weight": [1, 1]})
    current = original.assign(integer_weight=[2, 0])
    assert margins.redraws_parent(models, "P", seed) is redrawn
    if redrawn:
        result = margins.parent_for_merge(original, [current], "P")
        pd.testing.assert_frame_equal(result, current)
    else:
        with pytest.raises(ValueError, match="parent donor"):
            margins.parent_for_merge(original, [current], "P", preserve_by="hh_id")


def test_exact_large_cell_ids_survive_mixed_numeric_expansion(monkeypatch, settings):
    from importlib import import_module
    from types import SimpleNamespace
    from populationsim.integerizing import household_margins as margins

    expand = import_module("populationsim.steps.expand_households")
    settings.update(
        geographies=["R", "P", "Z"], household_id_col="hh_id", seed_geography="P",
        total_hh_control="num_hh", GROUP_BY_INCIDENCE_SIGNATURE=False,
    )
    key = 10**16 + 1
    weights = pd.DataFrame({"P": [1.0], "hh_id": 3, "Z": key, "integer_weight": 1})
    targets = pd.DataFrame({"num_hh": [1]}, index=[key])
    walk = weights[["P", "Z"]].assign(R=1)
    output = {}
    tables = {"geo_cross_walk": SimpleNamespace(to_frame=lambda: walk)}
    monkeypatch.setattr(expand.inject, "get_table", tables.get)
    monkeypatch.setattr(expand.inject, "get_step_arg", lambda key, default=None: default)
    monkeypatch.setattr(expand.inject, "add_table", lambda k, df, **kw: output.update({k: df}))
    monkeypatch.setattr(expand, "get_weight_table", lambda g, sparse=False: weights)
    monkeypatch.setattr(expand, "get_control_table", lambda g: targets)
    expand.expand_households()
    actual = output["expanded_household_ids"]
    assert int(actual.Z.iloc[0]) == key
    with pytest.raises(ValueError, match="expanded"):
        margins.check_expanded(actual.assign(Z=float(key)), "Z", targets.num_hh)


def test_mirrored_parent_must_contain_every_original_donor():
    from populationsim.integerizing import household_margins as margins

    full = pd.DataFrame({"P": [10, 20], "hh_id": [3, 5], "integer_weight": 1})
    with pytest.raises(ValueError, match="parent donor"):
        margins.parent_for_merge(full, None, "P", preserve_by="hh_id", mirrored=full.iloc[:1])
    verified = margins.parent_for_merge(full, None, "P", preserve_by="hh_id", mirrored=full)
    pd.testing.assert_frame_equal(verified, full)


def test_large_numeric_ids_must_match_the_actual_crosswalk():
    from populationsim.integerizing import household_margins as margins

    key = 10**16 + 1
    walk = pd.DataFrame({"P": [1], "Z": [float(key)]})
    targets = pd.Series([1], index=[key])
    weights = pd.DataFrame({"P": [1], "Z": [key], "integer_weight": 1})
    with pytest.raises(ValueError, match="missing from crosswalk"):
        margins.check_cell_coverage(walk, "Z", targets)
    with pytest.raises(ValueError, match="assignment.*crosswalk"):
        margins.check_assignments(weights, "Z", walk.set_index("Z"))
    parents = pd.DataFrame({"P": [float(key)], "Z": [1]})
    with pytest.raises(ValueError, match="control.*crosswalk"):
        margins.check_hierarchy(parents, ["P", "Z"], parents.assign(P=key))


@pytest.mark.parametrize("positive", [False, True])
def test_parent_ids_keep_integer_precision_across_geographies(monkeypatch, settings, positive):
    from tests.test_bs_positive_weight_rows import (
        _run_sub_balancing,
        _sub_balancing_problem,
    )

    problem = _sub_balancing_problem({10: [2, 1, 0, 3, 1, 1], 11: [1, 0, 0, 2, 0, 1]})
    region = 10**16 + 1
    for table in (problem[1], problem[4]):
        table["REGION"] = region
        table["PUMA"] = table["PUMA"].astype("uint64")
    added = _run_sub_balancing(monkeypatch, settings, problem, positive)
    result = added["TAZ_weights_sparse"]
    assert set(result["REGION"].tolist()) == {region}
    assert result.groupby("TAZ").integer_weight.sum().to_dict() == {1: 5, 2: 3, 3: 4}
