"""Convert coordinate partitions into complete joint states.

This module never reads cached predictions or case/GT/camera files. Source
generation, common profile, preparation, seed conversion, full-J scoring,
serialization and state identity all consume the caller's external deadline.
The initializer leaves the supplied partition fixed. CPD pair maps
are never spliced into shared Theta. Latent templates remain integrated.
"""

from contextlib import contextmanager
import time
from . import baseline_utils as U

VERSION = "initialization_v1"
SOURCES = ("CPD_NATIVE",)


@contextmanager
def _reuse_profile(scores, profile_diag):
    old = U.profile_scores

    def current_online_profile(*args, **kwargs):
        return scores, dict(profile_diag, same_call_points_profile_reused=True)

    U.profile_scores = current_online_profile
    try:
        yield
    finally:
        U.profile_scores = old


def _source_partition(points, source, deadline, seed, scores, profile_diag, cfg, reference_groups):
    """Return only an actually produced legal Pi plus source diagnostics."""
    source = str(source).upper()
    sizes = tuple(map(len, points))
    latest = U.singletons(points)
    updates = 0
    latest_detail = {"stage": "SOURCE_INITIAL_SINGLETONS_ONLY"}

    def capture(groups, detail):
        nonlocal latest, updates, latest_detail
        if time.monotonic() < deadline:
            latest = U.complete(groups, sizes)
            updates += 1
            latest_detail = dict(detail)

    if source == "CPD_NATIVE":
        from . import affine_cpd as cpd

        effective = dict(
            kind="cpd_affine",
            outlier_weight=0.1,
            max_iterations=100,
            tolerance=1e-5,
            posterior_threshold=0.5,
        )
        effective.update(cfg)
        if effective["kind"] != "cpd_affine":
            raise ValueError("Use the affine CPD initializer.")
        groups, diag = cpd.predict(points, effective, deadline, seed, checkpoint=capture)
        late = time.monotonic() >= deadline
        if not late:
            latest = U.complete(groups, sizes)
            latest_detail = dict(diag)
        return latest, dict(
            diag,
            source_effective_configuration=effective,
            source_checkpoint_count=updates,
            source_output_is_legal_partition=True,
            source_algorithm_completed=diag.get("native_pairs_returned", 0)
            == diag.get("pair_count_requested", -1),
            source_return_after_source_deadline=late,
            actual_source_output_diagnostics=latest_detail,
            native_pair_transforms_role="diagnostic only, independent of the shared maps",
        )
    raise ValueError("Unknown online source " + source)
