from __future__ import annotations

import argparse
import os
from dataclasses import dataclass


KEYWORDS = ("ffw", "sh5", "ai_worker", "ai-worker", "aiworker", "ai worker", "scene", "model", "robot")
HIGH_VALUE = ("ffw", "sh5", "ai_worker", "ai-worker", "aiworker")


@dataclass
class XmlCandidate:
    path: str
    score: int
    reason: str


def score_xml(path: str) -> XmlCandidate:
    normalized = path.lower().replace(os.sep, " ").replace("-", "_")
    reasons: list[str] = []
    score = 0
    for keyword in KEYWORDS:
        aliases = {keyword, keyword.replace("-", "_"), keyword.replace("_", "-")}
        if any(alias in normalized for alias in aliases):
            weight = 5 if keyword in HIGH_VALUE else 2
            score += weight
            reasons.append(f"{keyword}+{weight}")
    filename = os.path.basename(path).lower()
    if filename in {"scene.xml", "model.xml", "robot.xml"}:
        score += 3
        reasons.append(f"{filename}+3")
    return XmlCandidate(os.path.abspath(path), score, ", ".join(reasons) or "generic XML")


def find_xml_files(repo: str) -> list[XmlCandidate]:
    repo = os.path.abspath(os.path.expanduser(repo))
    if not os.path.isdir(repo):
        raise NotADirectoryError(f"Repository directory not found: {repo}")
    candidates = []
    for root, _, files in os.walk(repo):
        for filename in files:
            if filename.lower().endswith(".xml"):
                candidates.append(score_xml(os.path.join(root, filename)))
    return sorted(candidates, key=lambda c: (-c.score, c.path))


def main() -> None:
    parser = argparse.ArgumentParser(description="Find likely ROBOTIS FFW-SH5 MuJoCo XML files.")
    parser.add_argument("--repo", required=True, help="Path to robotis_mujoco_menagerie clone")
    parser.add_argument("--limit", type=int, default=30, help="Maximum candidates to print")
    args = parser.parse_args()

    candidates = find_xml_files(args.repo)
    if not candidates:
        print("No XML files found.")
        return
    print(f"Found {len(candidates)} XML files. Ranked candidates:\n")
    for rank, candidate in enumerate(candidates[: args.limit], start=1):
        print(f"{rank:2d}. score={candidate.score:2d}  {candidate.path}")
        print(f"    reason: {candidate.reason}")
    print("\nTip: try the highest-scoring scene.xml first, then run inspect_model.py on it.")


if __name__ == "__main__":
    main()

