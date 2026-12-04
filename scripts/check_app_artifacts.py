"""Check the inputs required by the local Streamlit launcher."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check(root=ROOT):
    index = root / "results/summary.json"
    if not index.is_file():
        return ["Missing results/summary.json. Restore the research outputs and run python -m scripts.consolidate."]
    try:
        summary = json.loads(index.read_text(encoding="utf-8"))
        deployment = summary["selection"]["deployment"]
        model = next(m for m in summary["models"] if m["artifact"] == deployment)
        split, family = model["split"], model["family"]
    except (ValueError, KeyError, StopIteration, TypeError) as exc:
        return [f"Invalid results index ({exc}). Run python -m scripts.consolidate."]
    required = {
        deployment: "train",
        f"results/experiments/phase3/{split}/{family}/fit.json": "train",
        f"artifacts/phase4/{split}_{family}.json": "evaluate",
        f"data/processed/{split}.csv": "prepare",
        "data/processed/feature_schema.json": "prepare",
        "data/raw/AmesHousing.txt": "acquire_ames",
        "data/raw/DataDocumentation.txt": "acquire_ames",
        "data/raw/provenance.json": "acquire_ames",
    }
    return [f"Missing {name}. Restore the artifact or run python -m scripts.{script}."
            for name, script in required.items() if not (root / name).is_file()]


if __name__ == "__main__":
    issues = check()
    for message in issues:
        print(message)
    raise SystemExit(bool(issues))
