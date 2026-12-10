"""Command-line entry point for demo, bench, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional

from caustify_align.alkali_reconcile import AlkaliReconciler
from caustify_align.http_api import build_http_server
from caustify_align.pipeline import CaustifyAlignmentPipeline, default_data_dir


def _load_sample_batch() -> dict:
    batch_file = default_data_dir() / "caustify_batches.json"
    return json.loads(batch_file.read_text(encoding="utf-8"))


def run_demo(db_path: str) -> dict:
    sample = _load_sample_batch()
    pipe = CaustifyAlignmentPipeline(db_path=db_path)
    try:
        aligned = pipe.align_batch(
            batch_id=sample["batch_id"],
            records=sample["records"],
            window_start_ts=sample["window_start_ts"],
            window_end_ts=sample["window_end_ts"],
            micro_batch_size=3,
        )
        reconciled = pipe.reconcile_batch(
            batch_id=sample["batch_id"],
            records=sample["records"],
            window_start_ts=sample["window_start_ts"],
            window_end_ts=sample["window_end_ts"],
        )
        return {
            "command": "demo",
            "aligned": aligned,
            "reconciled": reconciled,
        }
    finally:
        pipe.close()


def run_bench(items: int, batches: int) -> dict:
    pipe = CaustifyAlignmentPipeline(db_path=":memory:")
    try:
        rule = pipe.ledger.fetch_active_rule()
        reconciler = AlkaliReconciler(rule, pipe.guard_policy)
        report = reconciler.benchmark_throughput(
            items_total=items,
            batches_count=batches,
            base_weights=pipe.active_weights(),
        )
        return {"command": "bench", "metrics": report.to_dict()}
    finally:
        pipe.close()


def run_fault_replay() -> dict:
    sample = _load_sample_batch()
    pipe = CaustifyAlignmentPipeline(db_path=":memory:")
    try:
        rule = pipe.ledger.fetch_active_rule()
        reconciler = AlkaliReconciler(rule, pipe.guard_policy)
        summary = reconciler.run_fault_replay(
            records=sample["records"],
            window_start_ts=sample["window_start_ts"],
            window_end_ts=sample["window_end_ts"],
            base_weights=pipe.active_weights(),
        )
        return {"command": "fault-replay", "summary": asdict(summary)}
    finally:
        pipe.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="caustify_align",
        description="Kraft recovery furnace green-liquor causticizing alignment CLI",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    demo_p = sub.add_parser("demo", help="Run sample shift alignment and 5-mode reconciliation")
    demo_p.add_argument("--db", default=":memory:", help="SQLite ledger path (default :memory:)")

    bench_p = sub.add_parser("bench", help="Run O(N) micro-batch throughput and memory benchmark")
    bench_p.add_argument("--items", type=int, default=1200, help="Total synthetic samples")
    bench_p.add_argument("--batches", type=int, default=8, help="Batch count")

    sub.add_parser("fault-replay", help="Replay 5-mode parity, extreme offset, and rollback checks")

    serve_p = sub.add_parser("serve", help="Start stdlib HTTP API server")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port")
    serve_p.add_argument(
        "--db",
        default=os.environ.get("CAUSTIFY_DB_PATH", "/tmp/caustify_align.sqlite3"),
        help="SQLite WAL path",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.subcommand == "demo":
        out = run_demo(args.db)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0
    if args.subcommand == "bench":
        out = run_bench(args.items, args.batches)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0
    if args.subcommand == "fault-replay":
        out = run_fault_replay()
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0 if out["summary"]["all_passed"] else 1
    if args.subcommand == "serve":
        db_path = Path(args.db)
        if str(db_path) != ":memory:":
            db_path.parent.mkdir(parents=True, exist_ok=True)
        pipe = CaustifyAlignmentPipeline(db_path=str(db_path))
        server = build_http_server(args.host, args.port, pipe)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipe.close()
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
