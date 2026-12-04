"""Validate mounted model directories before starting a single API process."""

import os
import sys
from pathlib import Path


def main():
    for name in ("BGE_M3_PATH", "BGE_RERANKER_LARGE"):
        path = Path(os.environ.get(name, ""))
        has_weights = any(path.glob("*.safetensors")) or any(path.glob("pytorch_model*.bin"))
        if not (path / "config.json").is_file() or not has_weights:
            sys.exit(
                f"{name}: no complete model found at {path}. "
                "Set the host model directory in .env; it must contain config.json "
                "and model weights. See deploy/README.md."
            )
    if len(sys.argv) < 2:
        sys.exit("Pass the API command to the container entrypoint.")
    os.execvp(sys.argv[1], sys.argv[1:])


if __name__ == "__main__":
    main()
