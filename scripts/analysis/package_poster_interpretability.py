"""Archive source, documentation and selected derived outputs for sharing."""
import argparse
import json
from zipfile import ZIP_DEFLATED, ZipFile

from scripts.utils.poster_interpretability.inputs import CONFIG, PUBLICATION, RESULTS, ROOT, run_path

DELIVERY = RESULTS / "poster_interpretability_delivery.zip"
SOURCES = (
    CONFIG,
    ROOT / "requirements_interpretability.txt",
    ROOT / "scripts/evaluation/eval_poster_interpretability.py",
    *(sorted((ROOT / "scripts/utils/poster_interpretability").glob("*.py"))),
    *(ROOT / "scripts/analysis" / f"{name}_poster_interpretability.py"
      for name in ("verify", "plot", "test", "package")),
    *(sorted((ROOT / "docs/interpretability").glob("*.md"))),
)
ALLOWED = {".csv", ".json", ".md", ".txt", ".py", ".npy", ".npz", ".pdf", ".png"}


def selected_outputs(runs, publication_run):
    for name in runs:
        run_dir = run_path(name)
        verification = json.loads((run_dir / "verification.json").read_text(encoding="utf-8"))
        if not verification["verified"]:
            raise ValueError(f"Run is not verified: {run_dir}")
        yield from (path for path in run_dir.iterdir() if path.suffix in (".csv", ".json"))
        record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        for base, result in record["bases"].items():
            for image_id, reason in result["selection"].items():
                if reason not in ("figure6_anchor", "Disgust_hmd_error"):
                    continue
                figure = run_dir / "figures" / base / f"{image_id}.png"
                if figure.is_file():
                    yield figure
                samples = run_dir / "samples" / base / image_id
                yield from samples.glob("*/cam_*.npy")
    publication = PUBLICATION / run_path(publication_run).name
    if not (publication / "figures" / "provenance.json").is_file():
        raise ValueError(f"Missing article figures for {publication_run}.")
    yield from (path for path in publication.glob("figures/*") if path.suffix in ALLOWED and not path.name.startswith("."))
    report = publication / "analysis_report.md"
    if report.is_file():
        yield report


def package(runs, publication_run):
    files = sorted(set(SOURCES) | set(selected_outputs(runs, publication_run)))
    staging = DELIVERY.with_suffix(".tmp")
    with ZipFile(staging, "w", ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            member = path.relative_to(ROOT)
            if path.stat().st_size > 8_000_000 or path.suffix not in ALLOWED:
                raise ValueError(f"File outside the archive scope: {member}")
            if path.suffix in (".png", ".pdf") and "figures" not in member.parts:
                raise ValueError(f"Only derived figures may be included: {member}")
            archive.write(path, arcname=member.as_posix())
    with ZipFile(staging) as archive:
        failed = archive.testzip()
        if failed is not None:
            raise ValueError(f"Archive checksum failed: {failed}")
        if len(set(archive.namelist())) != len(files):
            raise ValueError("Duplicate or missing archive members.")
    staging.replace(DELIVERY)
    print(f"{DELIVERY} | {len(files)} files | {DELIVERY.stat().st_size} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", default=["sample"])
    parser.add_argument("--publication-run", default="sample")
    args = parser.parse_args()
    package(args.runs, args.publication_run)

