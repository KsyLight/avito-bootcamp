from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

DATA_FOLDER = "DS Bootcamp Classic ML + LLM 27w1"
REGISTRY_NAME = "submissions_registry.csv"
FIELDNAMES = [
    "version",
    "notebook",
    "ndcg_day4",
    "ndcg_day3",
    "ndcg_mean",
    "submission_csv",
    "submission_txt",
    "status",
    "updated_at",
    "notes",
]


def find_root(start: Path | None = None) -> Path:
    base = (start or Path.cwd()).resolve()
    for candidate in (base, *base.parents):
        if (candidate / DATA_FOLDER).is_dir():
            return candidate
    raise FileNotFoundError(f"Не найдена папка {DATA_FOLDER} относительно {base}")


def register_submission(
    version: str,
    notebook: str,
    ndcg_day4: float | None = None,
    ndcg_day3: float | None = None,
    output_dir: Path | None = None,
    notes: str = "",
) -> Path:
    root = find_root(output_dir)
    out_dir = (output_dir or Path.cwd()).resolve()
    registry_path = root / REGISTRY_NAME

    rows: dict[str, dict[str, str]] = {}
    if registry_path.is_file():
        with registry_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                rows[row["version"]] = row

    csv_file = out_dir / "submission.csv"
    txt_file = out_dir / "submission-top10.txt"
    rel = lambda p: p.relative_to(root).as_posix()

    mean_val = None
    if ndcg_day4 is not None and ndcg_day3 is not None:
        mean_val = 0.5 * (ndcg_day4 + ndcg_day3)

    rows[version] = {
        "version": version,
        "notebook": notebook,
        "ndcg_day4": f"{ndcg_day4:.6f}" if ndcg_day4 is not None else "",
        "ndcg_day3": f"{ndcg_day3:.6f}" if ndcg_day3 is not None else "",
        "ndcg_mean": f"{mean_val:.6f}" if mean_val is not None else "",
        "submission_csv": rel(csv_file),
        "submission_txt": rel(txt_file),
        "status": "ready" if txt_file.is_file() else "not_generated",
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "notes": notes,
    }

    ordered = sorted(
        rows.values(),
        key=lambda r: float(r["ndcg_day4"]) if r["ndcg_day4"] else -1.0,
        reverse=True,
    )
    with registry_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(ordered)
    return registry_path
