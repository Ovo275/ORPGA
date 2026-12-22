"""Record the initial partitions used for refinement."""

from . import multistart as reference_family
from .trace_recorder import run_observed_family

VERSION = "multistart_entry_v1"


def predict(points, config, deadline, seed, initial=None, checkpoint=None):
    return run_observed_family(
        reference_family, points, config, deadline, seed, initial=initial, checkpoint=checkpoint
    )
