"""The fixed order and the two source functions used by the six-start algorithm."""

from .initial_partitions import _source_partition, _reuse_profile

ARMS = ("CPD_NATIVE",)
ORDER = ("GREEDA", "coordinate", "Strong", "NMGM", "relabel0", "relabel1")
