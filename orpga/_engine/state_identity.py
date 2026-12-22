import hashlib, json
from .execution_common import clean


def identity(x):
    return hashlib.sha256(
        json.dumps(
            clean(x), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode()
    ).hexdigest()
