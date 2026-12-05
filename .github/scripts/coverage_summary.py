"""Write GitHub's coverage summary and the data for the two README badges."""

import json
import os
from pathlib import Path
import sys


def main(report_dir):
    python = json.loads((report_dir / "python.json").read_text())["totals"]
    native = json.loads((report_dir / "cpp.json").read_text())["data"][0]["files"]
    native_lines = [
        entry["summary"]["lines"]
        for entry in native
        if Path(entry["filename"]).parent.name == "qshap"
        and Path(entry["filename"]).suffix in {".cpp", ".h"}
    ]
    results = (
        ("Python", "python", python["covered_lines"], python["num_statements"]),
        ("C++", "cpp", sum(item["covered"] for item in native_lines),
         sum(item["count"] for item in native_lines)),
    )

    summary = ["### Test coverage", "",
               "| Source | Covered lines | Line coverage |", "| --- | ---: | ---: |"]
    for source, filename, covered, total in results:
        if not 0 < covered <= total:
            raise ValueError(f"Missing or invalid coverage for {source}: {covered}/{total}")
        percent = f"{covered / total:.2%}"
        badge = {
            "schemaVersion": 1,
            "label": f"{source} coverage",
            "message": percent,
            "color": "2875cb",
        }
        (report_dir / f"{filename}-badge.json").write_text(
            json.dumps(badge, indent=2) + "\n", encoding="utf-8"
        )
        summary.append(f"| {source} | {covered} / {total} | {percent} |")

    if summary_file := os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(summary_file).open("a", encoding="utf-8") as output:
            output.write("\n".join([*summary, ""]))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
