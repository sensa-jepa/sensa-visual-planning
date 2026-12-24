"""Translate a fixed GitHub request into an environment name. Never pass issue text to the simulator."""

from pathlib import Path
import json
import os

NAMES = {
    "pusht": "Push-T",
    "ant": "Visual AntMaze",
    "cube": "OGBench Cube",
    "fourroom": "FourRoom Distractors",
}
TITLES = {
    f"[{label}] Replay {name}": key
    for key, name in NAMES.items()
    for label in ("SenSa", "Sensa")
}


def admit(event, data):
    if event == "workflow_dispatch":
        game = data["inputs"]["environment"]
        if game in NAMES or game == "suite":
            return game
    if (
        event == "issues"
        and data["action"] == "opened"
        and data["issue"]["user"]["type"] == "User"
    ):
        return TITLES[data["issue"]["title"]]
    raise ValueError("unsupported event")


if __name__ == "__main__":
    source = os.environ["GITHUB_EVENT_NAME"]
    game = admit(source, json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_bytes()))
    with open(os.environ["GITHUB_OUTPUT"], "a") as f:
        print("game=" + game, file=f)
