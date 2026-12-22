"""Install an matching copy of the Strong initializer into this checkout."""
import argparse
from hashlib import sha256
from pathlib import Path

REQUIRED = {
    "hybrid_graph_builder.py": "53ab0c8272ef1ecfbf497d15627e3435049a7827aaf1b83ee63d3112c8a3c659",
    "homography_filter.py": "b03fbe481a7f128773aa1f369040cdcf880449cb83aa6cb15da4a3f68729b8ff",
    "support_expand.py": "f5dc9b2679c3c2d07558ee5f241b05406399ed7d7c1f959cb0f319e79c2cd72c",
    "triangle_similarity.py": "1aca559fe9466ac58feb9f995cc337a0c468d053bf6fa3fbb068bd0555b0063a",
}


def install(src):
    dst = Path(__file__).resolve().parents[1] / "orpga" / "_engine" / "topomatch"
    files = {}
    for name, digest in REQUIRED.items():
        p = src / name
        if p.is_symlink() or not p.is_file():
            raise ValueError(f"Missing regular file: {name}")
        data = p.read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"Incompatible {name}. Use the documented Strong export.")
        files[name] = data
    files["__init__.py"] = b""
    if dst.is_symlink():
        raise ValueError("Refusing to install through a symlink")
    dst.mkdir(exist_ok=True)
    for name, data in files.items():
        path = dst / name
        if path.is_symlink() or (path.exists() and path.read_bytes() != data):
            raise ValueError(f"Existing file differs: {name}. Use a fresh checkout.")
    for name, data in files.items():
        path = dst / name
        if not path.exists():
            with path.open("xb") as f:
                f.write(data)
    print("Installed the four verified Strong modules.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Authorized topomatch directory")
    args = parser.parse_args()
    try:
        install(args.source)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
