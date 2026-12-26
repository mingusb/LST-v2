"""Choice of training objectives. Public row numbers are one based.

The selection is fixed before fitting. It never changes in response to the
current example, gradient, sensor reading, checkpoint, or validation score.
All raw measurements are retained for evaluation in the original order.
"""
ALL_ROWS=tuple(range(1,51))
# Exploratory post-hoc choice on the existing three path_moments fits.
# Keep the numbers stable even if a display label is revised.
MONITOR_ONLY=(10,16,17,24,25,26,29,30,31,43,47,48)
FIXED_ROWS=tuple(r for r in ALL_ROWS if r not in MONITOR_ONLY)
# Exclude any departure from the original inclusive pilot interval across
# the six-condition series and the additional camera bank in the same fits.
OUTSIDE_ZONE=(1,4,10,11,12,16,17,24,25,26,29,30,31,35,36,41,42,43,44,47,48)
ZONE_ROWS=tuple(r for r in ALL_ROWS if r not in OUTSIDE_ZONE)
POLICIES=("all50","fixed38","zone29")


def objective_rows(policy="all50"):
    if policy=="all50":
        return ALL_ROWS
    if policy=="fixed38":
        return FIXED_ROWS
    if policy=="zone29":
        return ZONE_ROWS
    raise ValueError(f"Unknown criticality objective set {policy!r}")


def objective_indices(policy="all50",count=50,requested=None):
    """Return zero-based PCGrad indices and prevent unintended reactivation."""
    if count not in (17,50) or (count==17 and policy!="all50"):
        raise ValueError("The reduced objective requires the 50-row measurement protocol")
    allowed=tuple(r-1 for r in objective_rows(policy) if r<=count)
    if requested is None:
        return allowed
    indices=tuple(requested)
    if len(set(indices))!=len(indices) or not indices or any(i not in allowed for i in indices):
        raise ValueError("Select unique active metric indices within the configured objective set")
    return indices


def path_rows(rows,policy="all50"):
    allowed=objective_rows(policy)
    return tuple(r for r in rows if r in allowed)
