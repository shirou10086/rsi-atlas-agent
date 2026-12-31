"""Send one anonymous montage at a time to the selected model. No labels or code in the prompt."""

import argparse
import json
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROFILES = {
    "astra63": ("chatgpt-gpt-6.3-astra", "low"),
    "astra63-xhigh": ("chatgpt-gpt-6.3-astra", "xhigh"),
    "astra62": ("gpt-6.2-astra", "xhigh"),
    "arkdeepseek": ("deepseek-v4.1-flash-1214", "max"),
    "glm": ("glm-5.4", "max"),
    "kimi": ("kimi-k3.1-pro", "max"),
}


def infer(image, prompt, output, profile):
    model, effort = PROFILES[profile]
    dest = output / image.stem
    dest.mkdir()
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp, (dest / "session.log").open("w") as log:
        clip = Path(tmp) / "clip.jpg"
        clip.write_bytes(image.read_bytes())
        subprocess.run(
            [
                "codex",
                "exec",
                "--ephemeral",
                "--skip-git-repo-check",
                "-C",
                tmp,
                "-s",
                "read-only",
                "-m",
                model,
                "-c",
                f'model_reasoning_effort="{effort}"',
                "-o",
                str(dest / "answer.json"),
                "-i",
                str(clip),
                "-",
            ],
            input=prompt,
            text=True,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=900,
            check=True,
        )
    lines = (dest / "session.log").read_text().splitlines()
    if (
        f"model: {model}" not in lines
        or f"reasoning effort: {effort}" not in lines
        or any(line == "exec" or line.startswith("tool ") for line in lines)
    ):
        raise ValueError(f"Review model settings or tool calls in {dest}")
    reply = json.loads((dest / "answer.json").read_text())
    if (
        set(reply) != {"answer"}
        or type(reply["answer"]) is not int
        or reply["answer"] not in (0, 1)
    ):
        raise ValueError(f"Malformed reply in {dest}")
    return {
        "sample_id": image.stem,
        "prediction": reply["answer"],
        "seconds": round(time.monotonic() - start, 3),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices="ABC")
    parser.add_argument("images", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", choices=PROFILES, default="astra63")
    args = parser.parse_args()
    images = sorted(args.images.glob("*.jpg"))
    if not images:
        parser.error("No JPEG inputs")
    prompt = Path(__file__).with_name(args.task + ".txt").read_text()
    output = args.output.resolve()
    output.mkdir(parents=True)
    (output / "prompt.txt").write_text(prompt)
    model, effort = PROFILES[args.profile]
    (output / "profile.json").write_text(
        json.dumps({"model": model, "reasoning_effort": effort}, indent=2)
    )
    with ThreadPoolExecutor(3) as pool:
        records = list(
            pool.map(lambda path: infer(path, prompt, output, args.profile), images)
        )
    (output / "answers.json").write_text(json.dumps(records, indent=2))
