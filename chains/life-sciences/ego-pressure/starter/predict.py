import json
import os
from pathlib import Path

seeds = json.loads((Path(os.environ["PC_TRAINED"]) / "seeds.json").read_text())
rows = [
    {"seed": s, "sample_id": f.stem, "prediction": 0}
    for s in seeds
    for f in sorted(Path(os.environ["PC_INPUTS"]).glob("*.jpg"))
]
(Path(os.environ["PC_OUT"]) / "predictions.json").write_text(
    json.dumps({"records": rows})
)
