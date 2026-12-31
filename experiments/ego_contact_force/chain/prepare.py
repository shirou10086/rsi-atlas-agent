import io
import json
import random
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from rsi_atlas.core.storage import sha, write_json

from chain.tasks import NODES, REVISION, describe
from pilot import FILES, sequences, total_force


def label_for(task, y):
    """y spans t-7 through t+3. Exclude missing observations."""
    if task == "A":
        return int(y[7] >= 0.2) if np.isfinite(y[7]) else None
    end = 7 if task == "B" else 10
    delta = y[end] - y[end - 3]
    if (
        not np.isfinite(y[end - 7 : end + 1]).all()
        or not np.all(y[end - 7 : end + 1] >= 0.2)
        or abs(delta) < 0.2
    ):
        return None
    return int(delta > 0)


def prepare(root, out, person, split):
    rng = random.Random(1226 + person)
    clips = {k: [] for k in "ABC"}
    sources = {}
    for sub, _, side, level, rel in sequences("full"):
        if sub != f"p_{person:03d}" or level == "no-contact":
            continue
        folder = root / rel
        sources[str(rel)] = {f: sha(folder / f) for f in FILES}
        table = pq.read_table(folder / FILES[1], columns=["frame", "force"])
        ids = table["frame"].to_pylist()
        forces = {i: total_force(cell) for i, cell in zip(ids, table["force"])}
        images = pq.read_table(folder / FILES[0], columns=["frame", "image"])
        index = {v: i for i, v in enumerate(images["frame"].to_pylist())}
        if len(index) != len(images) or len(forces) != len(ids):
            raise ValueError(f"Duplicate frame in {rel}")
        for t in sorted(index):
            if not all(i in index for i in range(t - 8, t + 1)):
                continue
            y = np.array([forces.get(i, np.nan) for i in range(t - 7, t + 4)])
            if not np.isfinite(y[7]):
                continue
            for task in NODES:
                label = label_for(task, y)
                if label is None:
                    continue
                clips[task].append((side, label, str(rel), t))
    chosen = {}
    for task, candidates in clips.items():
        for trial in range(500):
            rng.shuffle(candidates)
            selected = []
            for hand, label, path, t in candidates:
                if sum(x[:2] == (hand, label) for x in selected) >= 3:
                    continue
                if any(x[2] == path and abs(x[3] - t) < 9 for x in selected):
                    continue
                selected.append((hand, label, path, t))
                if len(selected) == 12:
                    break
            if len(selected) == 12:
                break
        if len(selected) != 12:
            raise ValueError((person, task, len(selected)))
        rng.shuffle(selected)
        chosen[task] = [(f"{rng.getrandbits(64):016x}", *x) for x in selected]
    for rel in sources:
        images = pq.read_table(root / rel / FILES[0], columns=["frame", "image"])
        index = {v: i for i, v in enumerate(images["frame"].to_pylist())}
        for task, items in chosen.items():
            for sid, _, _, path, t in items:
                if path != rel:
                    continue
                target = out / task / f"public/assets/{split}"
                target.mkdir(parents=True, exist_ok=True)
                sheet = Image.new("RGB", (1728, 972))
                for j in range(9):
                    raw = images["image"][index[t - 8 + j]].as_py()["bytes"]
                    with Image.open(io.BytesIO(raw)) as im:
                        sheet.paste(
                            im.resize((576, 324), Image.Resampling.LANCZOS),
                            (j % 3 * 576, j // 3 * 324),
                        )
                sheet.save(target / f"{sid}.jpg", quality=95)
    for task, items in chosen.items():
        base = out / task
        labels = base / f"public/assets/{split}" / "labels.json"
        d = json.loads(labels.read_text()) if labels.exists() else {}
        d.update({x[0]: x[2] for x in items})
        write_json(labels, d)
        write_json(
            base / f"audit/p{person}.json",
            {"split": split, "clips": items, "sources": sources},
        )


if __name__ == "__main__":
    root = Path("local_data")
    if (root / "pilot_revision.txt").read_text().strip() != REVISION:
        raise ValueError("Unexpected dataset revision")
    out = Path(sys.argv[1])
    out.mkdir(parents=True)
    for person in range(1, 5):
        prepare(root, out, person, "validation" if person == 4 else "train")
    for node in NODES:
        describe(out / node, node)
