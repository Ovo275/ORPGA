"""Read the recorded ORPGA states and events without invoking the optimizer."""

import hashlib
import io
import json
import re
import tarfile


def h(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(x):
    return h(
        json.dumps(
            x, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False
        ).encode()
    )


def pick(x, fields):
    return {k: x[k] for k in fields.split() if k in x}


def part(g):
    return sorted([sorted([list(n) for n in row]) for row in g])


def state(st):
    return dict(
        partition=part(st["groups"]),
        order_digest=digest(st["groups"]),
        **pick(st, "objective objective_components shared_A shared_b"),
    )


def event(e):
    key = pick(
        e,
        "operation round anchor neighbor changed_views affected_old_groups affected_new_groups",
    )
    detail = pick(e.get("detail", {}), "status solver_success iterations")
    return dict(
        key=key,
        accept_info=detail,
        before=e["before"],
        after=e["after"],
        gain_components=e.get("gain_components", {}),
        post=state(e["joint_state_after"]),
    )


def normalized(blob):
    obs = {}
    payload = None
    output = None
    src = io.BytesIO(blob) if isinstance(blob, bytes) else None
    with tarfile.open(name=None if src else str(blob), fileobj=src, mode="r|gz") as t:
        for j in t:
            if not j.isfile():
                continue
            name = j.name.removeprefix("./")
            if name == "result.json":
                output = json.loads(t.extractfile(j).read())
            elif name == "result.work/A/prediction.json":
                payload = json.loads(t.extractfile(j).read())
            elif re.fullmatch(r"result\.work/A/observer/start_0[0-5]\.json", name):
                n = int(name[-7:-5])
                if n in obs:
                    raise ValueError("Duplicate slot")
                obs[n] = json.loads(t.extractfile(j).read())
    if output is None or payload is None:
        raise ValueError("Missing result.json or final A/prediction.json")
    d = payload["diag"]
    slots = d["slots"]
    if len(obs) != 6 or len(slots) != 6:
        raise ValueError("Missing a slot or raw initial")
    states = []
    profiles = {}
    for i, s in enumerate(slots):
        if s["slot"] != i:
            raise ValueError("Wrong slot order")
        start = obs[i]
        scores = start["pair_scores"]
        profile = digest(scores)
        profiles.setdefault(profile, scores)
        sr = state(start)
        live = state(s["optimizer_live_initial"])
        if any((sr[k] != live[k] for k in ["partition", "shared_A", "shared_b"])):
            raise ValueError("Observer/optimizer input discrepancy")
        states.append(
            dict(
                slot=i,
                source=s["actual_source"],
                raw=sr,
                live=live,
                profile=profile,
                conversion=s["selected_conversion"],
                conversion_candidate_scores=s["conversion_candidates"],
                status=s["status"],
                stop=s["optimizer_final_status"],
                counts=s["optimizer_counts"],
                events=[event(e) for e in s["optimizer_accepted_events"]],
            )
        )
    final = state(output["state"])
    if (
        final != state(d["state_payload"])
        or part(payload["groups"]) != final["partition"]
        or part(output["groups"]) != final["partition"]
    ):
        raise ValueError("Inconsistent final output")
    ctrl = pick(
        output,
        "status method seed input_sha256 source_manifest_sha256 partition_legal point_counts",
    )
    ctrl.update(
        pick(
            d,
            "status model_version joint_switches joint_version search_arm supply effective_model_config source_objective_config actual_distribution actual_opp_multiplier actual_identifiability_hold",
        )
    )
    ctrl.update(
        worker_status=output["status"],
        ground_truth_opened=payload["ground_truth_opened"],
        received_reference_data=d["received_reference_data"],
    )
    return dict(
        control=ctrl,
        profiles=profiles,
        slots=states,
        selected=pick(d.get("selected_origin") or {}, "slot actual_source phase"),
        final=final,
    )


def comparison_state(record):
    control = {
        k: v for k, v in record["control"].items() if k != "source_manifest_sha256"
    }
    final = {k: v for k, v in record["final"].items() if k != "partition"}
    return {
        "control": control,
        "selected": record["selected"],
        "final": final,
        "slot_signatures": [digest(slot) for slot in record["slots"]],
        "accepted_events": sum(len(slot["events"]) for slot in record["slots"]),
    }
