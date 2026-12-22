"""Same prediction and safe complete-state checkpoints; append event history once."""

from pathlib import Path
import importlib, json, time

HISTORY = {"accepted_events", "optimizer_accepted_events", "search_events"}


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [clean(v) for v in x]
    if hasattr(x, "tolist"):
        return clean(x.tolist())
    if hasattr(x, "item"):
        return clean(x.item())
    if isinstance(x, float) and not (-float("inf") < x < float("inf")):
        return None
    return x


def predict(points, config, deadline, seed, initial=None, checkpoint=None):
    cfg = dict(config)
    target = cfg["target_module"]
    settings = dict(cfg["target_config"])
    sink = cfg["_record_dir"]
    settings["_record_dir"] = sink
    path = Path(sink).parent / "trajectory_journal.jsonl"
    cursor = {}
    counts = {"events_written": 0, "checkpoint_calls": 0}

    def thin(value, location=()):
        if isinstance(value, dict):
            result = {}
            for key, item in value.items():
                p = location + (str(key),)
                if key in HISTORY and isinstance(item, list):
                    previous = cursor.get(p, 0)
                    start = previous if len(item) >= previous else 0
                    if len(item) > start:
                        with path.open("a", encoding="utf8") as f:
                            for index in range(start, len(item)):
                                f.write(
                                    json.dumps(
                                        clean(dict(path=list(p), index=index, event=item[index])),
                                        ensure_ascii=False,
                                        allow_nan=False,
                                        separators=(",", ":"),
                                    )
                                    + "\n"
                                )
                                counts["events_written"] += 1
                    cursor[p] = len(item)
                    result[key] = []
                    result[key + "_journal"] = dict(file=path.name, path=list(p), count=len(item))
                else:
                    result[key] = thin(item, p)
            return result
        if isinstance(value, (tuple, list)):
            return [thin(item, location + (str(i),)) for i, item in enumerate(value)]
        return value

    def capture(groups, detail):
        if time.monotonic() >= deadline:
            return
        counts["checkpoint_calls"] += 1
        # Full current Pi/Theta/profile/J remain in each checkpoint; only repeated histories move to the journal.
        snapshot = thin(detail)
        snapshot.update(
            capture_mode="append_history_complete_state_v1", trajectory_journal=str(path)
        )
        if checkpoint:
            checkpoint(groups, snapshot)

    module = importlib.import_module("." + target, __package__)
    groups, detail = module.predict(
        points, settings, deadline, seed, initial=initial, checkpoint=capture
    )
    # The final worker write retains the original complete diagnostic and all histories inline as well.
    return groups, dict(
        detail,
        capture_mode="append_history_complete_state_v1",
        capture_counts=counts,
        trajectory_journal=str(path),
        actual_target_module=target,
        actual_target_module_file=str(module.__file__),
    )
