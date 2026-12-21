"""Command-line entry point: ``vns download | verify | evaluate | report | train-model | serve``."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from vns import download as dl
from vns.data import load_subset
from vns.experiment import ExperimentConfig, parse_subsets, run, save, to_markdown
from vns.inference import RulPredictor

DEFAULT_DATA_DIR = Path("data/raw")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vns", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download", help="download C-MAPSS and verify SHA-256 checksums")
    p_dl.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p_dl.add_argument("--url", default=dl.CMAPSS_URL, help="https URL of the archive")
    p_dl.add_argument(
        "--archive", type=Path, help="use an already-downloaded zip instead of the network"
    )

    p_verify = sub.add_parser("verify", help="check the data files against pinned checksums")
    p_verify.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)

    p_eval = sub.add_parser("evaluate", help="train all models and score the official test sets")
    p_eval.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p_eval.add_argument("--out", type=Path, default=Path("results"))
    p_eval.add_argument("--subsets", nargs="+", default=list(ExperimentConfig().subsets))
    p_eval.add_argument("--seeds", nargs="+", type=int, default=list(ExperimentConfig().cnn_seeds))
    p_eval.add_argument("--max-epochs", type=int, default=ExperimentConfig().cnn.max_epochs)
    p_eval.add_argument(
        "--skip-verify", action="store_true", help="do not check data checksums first"
    )

    p_report = sub.add_parser("report", help="re-render RESULTS.md from an existing results.json")
    p_report.add_argument("--results", type=Path, default=Path("results/results.json"))

    p_train = sub.add_parser("train-model", help="fit the GBM predictor used by the HTTP API")
    p_train.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p_train.add_argument("--subset", default="FD001")
    p_train.add_argument("--out", type=Path, default=Path("artifacts/model.joblib"))

    p_serve = sub.add_parser("serve", help="run the HTTP inference API")
    p_serve.add_argument("--model", type=Path, default=Path("artifacts/model.joblib"))
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "download":
            files = dl.download(args.data_dir, url=args.url, archive_path=args.archive)
            print(f"{len(files)} files verified in {args.data_dir}")
        elif args.command == "verify":
            dl.verify(args.data_dir)
            print(f"all {len(dl.EXPECTED_SHA256)} files match their SHA-256 checksums")
        elif args.command == "evaluate":
            if not args.skip_verify:
                dl.verify(args.data_dir)
            base = ExperimentConfig()
            cfg = dataclasses.replace(
                base,
                subsets=parse_subsets(args.subsets),
                cnn_seeds=tuple(args.seeds),
                cnn=dataclasses.replace(base.cnn, max_epochs=args.max_epochs),
            )
            results = run(args.data_dir, cfg)
            save(results, args.out)
            print(f"wrote {args.out / 'results.json'} and {args.out / 'RESULTS.md'}")
        elif args.command == "report":
            results = json.loads(args.results.read_text())
            target = args.results.with_name("RESULTS.md")
            target.write_text(to_markdown(results))
            print(f"wrote {target}")
        elif args.command == "train-model":
            (subset,) = parse_subsets([args.subset])
            predictor = RulPredictor.train(load_subset(args.data_dir, subset).train, subset)
            digest = predictor.save(args.out)
            print(f"wrote {args.out} (sha256 {digest[:12]}...)")
        elif args.command == "serve":  # pragma: no cover - runs a server until interrupted
            import uvicorn

            from vns.api import create_app

            uvicorn.run(create_app(args.model), host=args.host, port=args.port)
    except (dl.ChecksumError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
