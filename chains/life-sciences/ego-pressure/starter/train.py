import json
import os
from pathlib import Path

protocol = json.loads((Path(os.environ["PC_PUBLIC"]) / "protocol.json").read_text())
(Path(os.environ["PC_OUT"]) / "seeds.json").write_text(json.dumps(protocol["seeds"]))
