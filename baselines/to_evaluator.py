import argparse, json
from pathlib import Path
from hashlib import sha256


def main():
    p = argparse.ArgumentParser()
    for field in ("input", "raw", "output"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    a = p.parse_args()
    data = a.input.read_bytes()
    obs = json.loads(data)
    pred = json.loads(a.raw.read_bytes())
    if (
        pred.get("status") != "VALID"
        or set(obs) != {"points"}
        or sha256(data).hexdigest() != pred["input_sha256"]
    ):
        raise ValueError("Require a valid output with its original points-only input")
    if "seed" in pred and int(pred["seed"]) != a.seed:
        raise ValueError("Unexpected identifier")
    subset = dict(
        status="VALID", groups=pred["groups"], input_sha256=pred["input_sha256"], seed=a.seed
    )
    with a.output.open("x", encoding="utf8") as f:
        json.dump(subset, f, allow_nan=False)


if __name__ == "__main__":
    main()
