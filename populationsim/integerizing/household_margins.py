# PopulationSim
# See full license in LICENSE.txt.
"""Exact cell and donor totals for the last simultaneous integerization."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from populationsim.integerizing import controlled_rounding, controlled_search, path_record
from populationsim.integerizing.controlled_search import COST_SCALE
from populationsim.integerizing.wrappers import reshape_result

# The upstream dense and positive-row output paths cast weights to numpy int.
_OUTPUT_MAX = np.iinfo(int).max


def _counts(values, name):
    values = np.asarray(values)
    if (
        values.ndim != 1
        or values.dtype.kind not in "iuf"
        or not np.isfinite(values).all()
        or (values < 0).any()
        or (values >= 2**63).any()
        or (values != np.floor(values)).any()
    ):
        raise ValueError(f"{name} must be a vector of non-negative integer counts")
    return values.astype(np.int64, copy=False)


def _margins(cell_totals, donor_totals):
    cells = _counts(cell_totals, "cell_totals")
    donors = _counts(donor_totals, "donor_totals")
    demand = sum(map(int, cells))
    supply = sum(map(int, donors))
    if demand != supply:
        raise ValueError(
            f"Unequal household totals: cells={demand}, donors={supply}, "
            f"shortfall={abs(demand - supply)}"
        )
    if supply > np.iinfo(np.int64).max:
        raise ValueError("Household total exceeds int64")
    return cells, donors, supply


def _floors(weights, cells, donors, allowed):
    if (
        weights.shape != (cells.size, donors.size)
        or weights.dtype.kind not in "iuf"
        or not np.isfinite(weights).all()
        or (weights < 0).any()
        or weights.sum(dtype=float) >= 2**63
    ):
        raise ValueError(
            "Expected finite non-negative weights (cells by donors) within int64"
        )
    if allowed.shape != weights.shape or allowed.dtype.kind != "b":
        raise ValueError("Expected a boolean initial support mask matching weights")
    return np.floor(weights).astype(np.int64)


def _transport(weights, floors, cells, donors, edges, supply, path):
    """Source -> donors -> cells -> sink, with parallel arcs for |x - w|."""
    sink = donors.size + cells.size + 1
    # All marginal costs are in [-scale, scale]. One extra reopened unit
    # must cost more than the largest possible difference over the whole flow.
    penalty = 2 * supply * COST_SCALE + 1 if path == "reopened" else 0
    max_cost = COST_SCALE + penalty
    # Bound both the objective and OR-Tools' internal node-scaled costs.
    if max_cost * max(supply, sink + 2) > np.iinfo(np.int64).max:
        raise ValueError(
            f"Household flow cost overflow: shortfall=unknown (requested={supply})"
        )

    z, h = np.nonzero(edges)
    if not z.size:
        return None, supply
    w = weights[z, h]
    floor = floors[z, h]
    limit = np.minimum(cells[z], donors[h])
    fraction = w - floor
    first = np.minimum(floor, limit)
    next_unit = ((fraction > 0) & (first < limit)).astype(np.int64)
    capacities = [first, next_unit]
    costs = [
        np.full(z.size, -COST_SCALE, dtype=np.int64),
        np.rint((1 - 2 * fraction) * COST_SCALE).astype(np.int64),
    ]
    if path != "ceil":
        capacities.append(limit - first - next_unit)
        costs.append(COST_SCALE + (w == 0) * penalty)

    # Keep a deterministic arc order within each segment and omit empty arcs.
    segment, edge = np.nonzero(capacities)
    z, h = z[edge], h[edge]
    if sink + edge.size > np.iinfo(np.int32).max:
        raise ValueError(
            f"Household flow network exceeds int32: shortfall=unknown (requested={supply})"
        )
    donor_nodes = np.arange(1, donors.size + 1, dtype=np.int32)
    cell_nodes = np.arange(donors.size + 1, sink, dtype=np.int32)
    tails = np.concatenate(
        [np.zeros(donors.size, np.int32), donor_nodes[h], cell_nodes]
    )
    heads = np.concatenate(
        [donor_nodes, cell_nodes[z], np.full(cells.size, sink, np.int32)]
    )
    capacity = np.concatenate([donors, np.asarray(capacities)[segment, edge], cells])
    cost = np.zeros(capacity.size, dtype=np.int64)
    middle = slice(donors.size, donors.size + edge.size)
    cost[middle] = np.asarray(costs)[segment, edge]
    status, flow = controlled_search._min_cost_flow(
        tails, heads, capacity, cost, 0, sink, supply
    )
    if status != "OPTIMAL":
        raise RuntimeError(
            f"Household flow {path} failed: {status}, shortfall=unknown (requested={supply})"
        )
    shortfall = supply - int(flow[: donors.size].sum())
    if shortfall:
        return None, shortfall
    x = np.zeros(weights.shape, dtype=np.int64)
    np.add.at(x, (z, h), flow[middle])
    return x, 0


def _stats(x, weights, floors, cells, donors, path, start):
    cell_diff = int(np.abs(x.sum(axis=1) - cells).sum())
    donor_diff = int(np.abs(x.sum(axis=0) - donors).sum())
    if cell_diff or donor_diff:
        raise RuntimeError(
            f"Household flow mismatch: cells={cell_diff}, donors={donor_diff}"
        )
    return {
        "path": path,
        "cell_floor_excess": int(np.maximum(floors.sum(axis=1) - cells, 0).sum()),
        "donor_floor_excess": int(np.maximum(floors.sum(axis=0) - donors, 0).sum()),
        "cell_diff": cell_diff,
        "donor_diff": donor_diff,
        "withdrawn_units": int(np.maximum(floors - x, 0).sum()),
        "reopened_units": int(x[weights == 0].sum()),
        "elapsed_s": time.perf_counter() - start,
    }


def allocate_households(
    weights: np.ndarray,
    cell_totals: np.ndarray,
    donor_totals: np.ndarray,
    allowed: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Return integer counts and diagnostics for one parent area.

    Rows are cells and columns are donors in the supplied order. Pass
    the original integer parent weights as donor_totals and the boolean
    support *before* balancing as allowed. Only a proven max-flow shortfall
    permits extending positive capacities beyond ceil, then using zero edges.
    Within the first feasible network minimize reopened units, then absolute
    distance to weights (marginal costs rounded to 1 / COST_SCALE).
    """
    start = time.perf_counter()
    cells, donors, supply = _margins(cell_totals, donor_totals)
    weights, allowed = np.asarray(weights), np.asarray(allowed)
    floors = _floors(weights, cells, donors, allowed)
    if not supply:
        x = np.zeros_like(floors)
        return x, _stats(x, weights, floors, cells, donors, "empty", start)

    active = allowed & (cells[:, None] > 0) & (donors > 0)
    positive = active & (weights > 0)
    for path in ("ceil", "expanded", "reopened"):
        edges = active if path == "reopened" else positive
        x, shortfall = _transport(weights, floors, cells, donors, edges, supply, path)
        if not shortfall:
            return x, _stats(x, weights, floors, cells, donors, path, start)
    raise ValueError(
        f"No feasible household allocation on allowed edges: shortfall={shortfall}"
    )


def check_cell_ids(ids, geography):
    """Check original IDs before zero-target rows can disappear."""
    if ids.hasnans or not ids.is_unique:
        raise ValueError(f"{geography}: expected unique, non-null cell IDs")


def check_original_tables(geographies, targets):
    """An old checkpoint may have discarded ambiguous paths during setup."""
    from populationsim.core import inject

    lowest = geographies[-1]
    controls = inject.get_table(f"{lowest}_control_data", None)
    data = None if controls is None else controls.to_frame()
    ids = targets.index if data is None else pd.Index(data[lowest])
    check_cell_ids(ids, lowest)
    raw = inject.get_table("geo_cross_walk", None)
    if raw is None:
        raw = inject.get_table("crosswalk", None)
    if raw is not None:
        walk = raw.to_frame()
        return check_hierarchy(walk.loc[walk[lowest].isin(ids)], geographies, data)
    return None


def check_hierarchy(crosswalk, geographies, controls=None):
    """Reject ambiguous paths before aggregation can discard one of the parents."""
    paths = crosswalk[list(geographies)].drop_duplicates()
    if paths.isna().any().any():
        raise ValueError(f"{geographies[-1]}: missing ID in household crosswalk")
    if paths[geographies[-1]].duplicated().any():
        raise ValueError(f"{geographies[-1]}: a cell belongs to multiple parents")

    lowest = geographies[-1]
    assignments = paths.set_index(lowest)
    # Aggregation uses the parent columns of the controls when present.
    if controls is not None:
        for parent in geographies[:-1]:
            if parent in controls:
                assigned = assignments[parent].to_dict()
                for cell, value in zip(controls[lowest].tolist(), controls[parent].tolist()):
                    if cell in assigned and (pd.isna(value) or assigned[cell] != value):
                        raise ValueError(f"{parent}: control data disagree with crosswalk")
    return assignments


def check_assignments(weights, geography, assignments):
    """Matching totals do not rule out households swapped across parent areas."""
    if assignments is None:
        raise ValueError(f"{geography}: no crosswalk for household assignments")
    columns = assignments.columns.intersection(weights.columns)
    observed = weights.loc[weights["integer_weight"] > 0, [geography, *columns]]
    # Compare tuples column by column. A mixed numeric pandas join can
    # silently round different integer IDs onto the same float64 key.
    expected = set(assignments[columns].itertuples(index=True, name=None))
    actual = observed.drop_duplicates().itertuples(index=False, name=None)
    if any(row not in expected for row in actual):
        raise ValueError(f"{geography}: household assignment disagrees with crosswalk")


def _model_args(model):
    from populationsim.core import pipeline

    name, _, raw = model.lstrip(pipeline.NO_CHECKPOINT_PREFIX).partition(".")
    args = dict(pipeline.split_arg(a, "=", default=True) for a in raw.split(";") if a)
    return name, args


def redraws_parent(models, parent, seed):
    """A partitioned table is not necessarily a fresh draw."""
    for model in models:
        name, args = _model_args(model)
        if parent == seed and name == "integerize_final_seed_weights":
            return True
        if name == "sub_balancing" and args.get("geography") == parent:
            return True
    return False


def merge_stage(models, geography):
    """Only check ordinary allocations when this step produces or expands them."""
    for model in reversed(models):
        name, args = _model_args(model)
        if name in ("repop_setup_data_structures", "repop_balancing"):
            return None
        if name not in ("expand_households", "sub_balancing"):
            continue
        if name == "expand_households":
            return None if args.get("append") or args.get("replace") else "expanded"
        if args.get("geography") == geography:
            return "weights"
    return None


def check_expanded(expanded, geography, targets):
    """Detect missing and duplicated worker outputs after parallel expansion."""
    if expanded is None or expanded[geography].isna().any():
        raise ValueError(f"{geography}: missing expanded households or cell IDs")
    counts = expanded.groupby(geography, observed=True).size()
    # Pandas can align mixed numeric indexes through float64, losing ID bits.
    if counts.to_dict() != targets[targets > 0].to_dict():
        raise ValueError(f"{geography}: expanded household counts differ from the controls")


def margin_tables(omnibus, produced, geography, existing=()):
    """Both the stored weights and expansion input must contain all workers."""
    from populationsim.core.helper import weight_table_name

    names = {weight_table_name(geography), weight_table_name(geography, sparse=True)}
    if not names.intersection(produced):
        return set()
    # A later step may mirror intact tables. Validate these too, since an
    # incorrectly configured resume can mirror just the first worker.
    if names.issubset(existing) and names.issubset(produced):
        return names
    if not names.issubset(omnibus):
        raise ValueError(f"{geography}: coalesce both household weight tables")
    return names


def parent_for_merge(original, parts, geography, *, preserve_by=None, mirrored=None):
    """Check the parent table that will actually be written to the checkpoint."""
    if mirrored is not None:
        parts = [mirrored]
    available = original is not None and "integer_weight" in original
    if preserve_by is not None and not available:
        raise ValueError(f"{geography}: missing original parent donor weights")
    if not parts and available:
        return original
    if not parts or any("integer_weight" not in part for part in parts):
        raise ValueError("Missing integer parent donor weights at coalescing")
    current = pd.concat(parts, sort=False)
    if preserve_by is not None:
        check_parent_rows(current, original, geography, preserve_by)
    elif available:
        totals = original.groupby(original[geography], observed=True)["integer_weight"].sum()
        check_coalesced(current, geography, totals)
    return current


def check_parent_rows(weights, parent, geography, household_id):
    """Preserve all selected donors, even parents missing from the crosswalk."""
    keys = [geography, household_id]

    def totals(frame):
        if frame is None or frame[keys].isna().any().any():
            raise ValueError(f"{geography}: missing parent donor weights or IDs")
        _counts(frame["integer_weight"], "integer_weight")
        # For a direct split of the seed geography, the donor ID is both a
        # column and the index name. Only the columns identify the margin.
        positive = frame.loc[frame["integer_weight"] > 0, keys + ["integer_weight"]]
        positive = positive.reset_index(drop=True)
        return positive.groupby(keys, observed=True)["integer_weight"].sum()

    if totals(weights).to_dict() != totals(parent).to_dict():
        raise ValueError(f"{geography}: weights differ from parent donor totals")


def check_coalesced(weights, geography, targets):
    """Check all workers against the pre-split controls, even on resume."""
    _counts(targets, "cell_totals")
    _counts(weights["integer_weight"], "integer_weight")
    if weights[geography].isna().any() or not targets.index.is_unique:
        raise ValueError(f"{geography}: invalid IDs in coalesced weights or targets")
    actual = weights.groupby(geography, observed=True)["integer_weight"].sum()
    if actual[actual > 0].to_dict() != targets[targets > 0].to_dict():
        raise ValueError(f"{geography}: coalesced counts differ from the unsliced controls")


def check_cell_coverage(crosswalk, geography, targets):
    """Check all requested cells before splitting the crosswalk into parent areas."""
    check_cell_ids(targets.index, geography)
    _counts(targets, "cell_totals")
    covered = set(crosswalk[geography].tolist())
    missing = [key for key in targets.index[targets > 0].tolist() if key not in covered]
    if len(missing):
        raise ValueError(
            f"{geography}: {len(missing)} positive cells missing from crosswalk, "
            f"including {missing[0]!r}"
        )


def align_incidence(incidence, parent, targets, trace_label):
    """Align the incidence rows to the parent's original donor order before balancing."""
    for name, ids in (
        ("parent donors", parent.index),
        ("incidence donors", incidence.index),
        ("cells", targets.index),
    ):
        if not ids.is_unique or ids.hasnans:
            raise ValueError(f"{trace_label}: {name} must have unique, non-null IDs")
    if len(incidence) != len(parent) or not parent.index.isin(incidence.index).all():
        raise ValueError(f"{trace_label}: incidence and parent donor IDs differ")
    try:
        _margins(targets, parent)
    except ValueError as error:
        raise ValueError(f"{trace_label}: {error}") from error
    return incidence.reindex(parent.index)


def _candidate(result, geography, zone_ids, donor_ids):
    """Read the canonical long result, including implicit zero rows in sparse mode."""
    values = _counts(result["integer_weight"], "integer_weight")
    positive = values > 0
    z = zone_ids.get_indexer(result.loc[positive, geography])
    h = donor_ids.get_indexer(result.loc[positive, donor_ids.name])
    if (z < 0).any() or (h < 0).any():
        raise ValueError("Unknown cell or donor ID in integerized weights")
    x = np.zeros((len(zone_ids), len(donor_ids)), dtype=np.int64)
    x[z, h] = values[positive]
    if np.count_nonzero(x) != z.size:
        raise ValueError("Duplicate cell and donor ID in integerized weights")
    return x


def empty_result(parent_weights, zones, geography, label):
    """Return a typed empty table for a checked zero-supply, zero-demand area."""
    ids = parent_weights.index
    weights = np.zeros((0, len(ids)))
    _, stats = allocate_households(weights, [], parent_weights, weights > 0)
    result = pd.DataFrame(
        {
            ids.name: ids[:0],
            geography: zones,
            "balanced_weight": np.empty(0, dtype=float),
            "integer_weight": np.empty(0, dtype=int),
        }
    )
    stats["trigger"] = "empty"
    path_record.record_outcome("simultaneous", geography, label, 0, 0)
    path_record.record_household_margins(geography, label, 0, stats)
    return result


def integerize_with_margins(integerizer, parent_weights, initial_support, **kwargs):
    """Keep a valid controlled result verbatim, otherwise solve from balanced weights."""
    start = time.perf_counter()
    geography = kwargs["sub_geography"]
    label = kwargs["trace_label"]
    zones = kwargs["sub_control_zones"]
    ids = parent_weights.index
    targets = kwargs["sub_controls_df"][kwargs["total_hh_control_col"]]
    if not targets.index.equals(zones.index):
        raise ValueError(
            "The cell target IDs must match the zone IDs in the same order"
        )
    cells, donors, _ = _margins(targets, parent_weights)
    shape = (len(ids), len(zones))
    if not isinstance(initial_support, pd.DataFrame) or initial_support.shape != shape:
        raise ValueError(
            f"Missing or misaligned initial support, expected shape {shape}"
        )
    if kwargs["sub_weights"].shape != shape:
        raise ValueError(f"Misaligned balanced weights, expected shape {shape}")
    balanced = kwargs["sub_weights"].reindex(
        index=ids, columns=zones.values, copy=False
    )
    support = initial_support.reindex(index=ids, columns=zones.values, copy=False)
    weights = balanced.to_numpy().T
    allowed = support.to_numpy().T
    floors = _floors(weights, cells, donors, allowed)
    overfull = (floors.sum(axis=1) > cells).any() or (floors.sum(axis=0) > donors).any()
    # A repair can reopen donors omitted by the ordinary solver when every
    # balanced weight is zero. Check all original rows before either path.
    spec = kwargs["control_spec"]
    controlled_rounding._checked(
        "importance", spec["importance"], (len(spec),), allow_inf=True
    )
    controlled_rounding._checked(
        "incidence", kwargs["incidence_df"][spec.target], (len(ids), len(spec))
    )
    if not overfull:
        kwargs["sub_weights"] = balanced
        result = integerizer(**kwargs)
        x = _candidate(result, geography, zones.index, ids)
        if (
            np.array_equal(x.sum(axis=1), cells)
            and np.array_equal(x.sum(axis=0), donors)
            and not ((x > 0) & (~allowed | (weights == 0))).any()
        ):
            stats = _stats(x, weights, floors, cells, donors, "unchanged", start)
            stats["trigger"] = "valid"
            path_record.record_household_margins(geography, label, len(zones), stats)
            return result

    # Resolve ties in ID order, then restore both original axis orders.
    # Pandas orders mixed integer/string labels without comparing unlike types.
    z = pd.factorize(zones.index, sort=True)[0].argsort()
    h = pd.factorize(ids, sort=True)[0].argsort()
    order = np.ix_(z, h)
    x, stats = allocate_households(weights[order], cells[z], donors[h], allowed[order])
    if (x > _OUTPUT_MAX).any():
        raise ValueError(f"{label}: household allocation exceeds integer output range")
    integer = pd.DataFrame(x.T, index=ids[h], columns=zones.values[z]).reindex(
        index=ids, columns=zones.values
    )
    result = reshape_result(balanced, integer, geography, zones)
    if overfull:
        # The direct simultaneous flow bypassed the wrapper and its outcome.
        path_record.record_outcome("simultaneous", geography, label, len(zones), 0)
    stats["trigger"] = "floor_excess" if overfull else "mismatch"
    stats["elapsed_s"] = time.perf_counter() - start
    path_record.record_household_margins(geography, label, len(zones), stats)
    return result
