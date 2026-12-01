"""Check prospective question selection and the production snapshot without inference."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from eval.business_cases import ROOT, BusinessCase


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _path(root: Path, name: str) -> Path:
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError("holdout input must be a file within the repository")
    return path


def validate_prospective(
    info: dict,
    cases: list[BusinessCase] | None = None,
    *,
    controls: dict | None = None,
    root: Path = ROOT,
) -> list[Path]:
    """Reject drift or changed sampling before spending calls on a prospective test.

    This checks recorded selection, not the truth of assistant overlap judgments or
    labels. Independent human review remains a separate, explicit limitation.
    """
    paths = []
    for item in info["preregistration_files"]:
        path = _path(root, item["file"])
        if _sha(path) != item["sha256"]:
            raise ValueError("holdout preregistration input changed")
        paths.append(path)
    names = {p.name: p for p in paths}
    protocol_path = names["prospective_holdout_v2_protocol.json"]
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    snapshot_path = _path(root, protocol["system_snapshot"])
    if snapshot_path not in paths or _sha(snapshot_path) != protocol["system_snapshot_sha256"]:
        raise ValueError("holdout production snapshot changed")
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    if controls is not None and controls != snapshot["controls"]:
        raise ValueError("runtime controls changed since prospective snapshot")
    for group, pattern in (
        ("app_files", "app/**/*.py"),
        ("corpus_files", "corpora/headphones_commerce_v1/**/*"),
    ):
        current = {
            str(p.relative_to(root)): _sha(p)
            for p in root.glob(pattern)
            if p.is_file() and (group == "app_files" or p.suffix in {".md", ".json"})
        }
        recorded = {str(Path(k)): v for k, v in snapshot[group].items()}
        if current != recorded:
            raise ValueError("production code or knowledge changed since prospective snapshot")
    for name, digest in snapshot["existing_question_files"].items():
        if _sha(_path(root, name)) != digest:
            raise ValueError("historical question inputs changed after collection began")
    selection = json.loads(
        names["prospective_holdout_v2_selection.json"].read_text(encoding="utf-8")
    )
    for name, digest in selection["source_files"].items():
        if _sha(_path(protocol_path.parent, name)) != digest:
            raise ValueError("selected pool or overlap decisions changed")
    for name, digest in selection["historical_inputs"].items():
        if _sha(_path(root, name)) != digest:
            raise ValueError("historical overlap input changed")
    pool = [
        json.loads(line)
        for line in names["prospective_holdout_v2_candidates.jsonl"]
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    audit = [
        json.loads(line)
        for line in names["prospective_holdout_v2_overlap.jsonl"]
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    decisions = {r["candidate_id"]: r["decision"] for r in audit}
    if (
        len(pool) > protocol["maximum_candidate_pool"]
        or len(decisions) != len(audit)
        or set(decisions) != {r["id"] for r in pool}
        or len({r["source_question_id"] for r in pool}) != len(pool)
        or len({r["id"] for r in pool}) != len(pool)
    ):
        raise ValueError("invalid candidate pool or incomplete overlap audit")
    eligible = sorted(
        [r for r in pool if decisions[r["id"]] == "eligible"],
        key=lambda r: hashlib.sha256(r["source_question_url"].encode()).hexdigest(),
    )
    expected = eligible[: protocol["target_questions"]]
    actual = selection["selected"]
    if len(expected) != len(actual) or any(
        a["candidate_id"] != e["id"]
        or a["query"] != e["query"]
        or a["source_question_url"] != e["source_question_url"]
        for a, e in zip(actual, expected, strict=True)
    ):
        raise ValueError("holdout differs from preregistered hash-order selection")
    if cases is not None and (
        len(cases) != len(actual)
        or any(
            c.id != r["id"] or len(c.turns) != 1 or c.turns[0].message != r["query"]
            for c, r in zip(cases, actual, strict=True)
        )
    ):
        raise ValueError("executable holdout questions differ from frozen selection")
    return paths
