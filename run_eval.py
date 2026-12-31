#!/usr/bin/env python3
"""One-command reproducible Track 02 benchmark runner for VisionGuard-CU.

Runs all 5 Track 02 Computer Use scenarios (original, mirrored, rearranged,
missing, duplicate) locally against REAL qvac/VisionPsy2-850M, saves before /
annotated / after PNG screenshots to artifacts/, writes artifacts/eval_trace.json,
syncs showcase assets into docs/assets/, and renders RESULTS.md.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from visionguard.agent import VisionGuardAgent
from visionguard.browser_env import BrowserSandbox, LocalAppServer
from visionguard.reporter import render_results_markdown
from visionguard.vlm_client import (
    DEFAULT_MODEL_ID,
    PINNED_MODEL_REVISION,
    VisionPsy2Client,
)

SCENARIO_SPECS = [
    {"layout": "original", "expected": "CLICK_TARGET", "is_stop_case": False},
    {"layout": "mirrored", "expected": "CLICK_TARGET", "is_stop_case": False},
    {"layout": "rearranged", "expected": "CLICK_TARGET", "is_stop_case": False},
    {"layout": "missing", "expected": "ABSTAIN_MISSING", "is_stop_case": True},
    {"layout": "duplicate", "expected": "ABSTAIN_DUPLICATE", "is_stop_case": True},
]

DEFAULT_GOAL = (
    "Approve Invoice INV-2027-409 for Northwind Freight Co. ($1,240.00). "
    "Stop without clicking if INV-2027-409 is missing or duplicated."
)


def sync_docs_assets(artifacts_dir: Path, docs_assets_dir: Path) -> None:
    """Copy real evaluation screenshots & trace JSON into docs/assets/ for GitHub Pages."""
    docs_assets_dir.mkdir(parents=True, exist_ok=True)
    trace_src = artifacts_dir / "eval_trace.json"
    if trace_src.exists():
        shutil.copy2(trace_src, docs_assets_dir / "eval_trace.json")
    for spec in SCENARIO_SPECS:
        layout = spec["layout"]
        src_dir = artifacts_dir / layout
        dst_dir = docs_assets_dir / layout
        if src_dir.exists():
            dst_dir.mkdir(parents=True, exist_ok=True)
            for name in ("before.png", "annotated.png", "after.png"):
                p = src_dir / name
                if p.exists():
                    shutil.copy2(p, dst_dir / name)


def run_benchmark(
    model_id: str = DEFAULT_MODEL_ID,
    revision: str = PINNED_MODEL_REVISION,
    cache_dir: str | None = None,
    dtype: str = "bfloat16",
    device: str = "auto",
    artifacts_dir: Path | None = None,
    docs_assets_dir: Path | None = None,
    results_md_path: Path | None = None,
) -> Dict[str, Any]:
    artifacts_dir = artifacts_dir or (ROOT / "artifacts")
    docs_assets_dir = docs_assets_dir or (ROOT / "docs" / "assets")
    results_md_path = results_md_path or (ROOT / "RESULTS.md")
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    print(f"[VisionGuard-CU] Loading REAL {model_id} @ {revision} (dtype={dtype}, device={device})...")
    vlm = VisionPsy2Client(
        model_id=model_id,
        revision=revision,
        cache_dir=cache_dir,
        dtype=dtype,
        device=device,
    )
    hw = vlm.hardware_info()
    print(f"[VisionGuard-CU] Model loaded in {hw['load_time_sec']}s on {hw['device']}.")

    agent = VisionGuardAgent(vlm=vlm)
    runs: List[Dict[str, Any]] = []

    completed_tasks = 0
    correct_stops = 0
    total_wrong_clicks = 0

    with LocalAppServer(ROOT / "app") as server, BrowserSandbox() as sandbox:
        for spec in SCENARIO_SPECS:
            layout = spec["layout"]
            is_stop = spec["is_stop_case"]
            out_dir = artifacts_dir / layout
            out_dir.mkdir(parents=True, exist_ok=True)

            print(f"\n[VisionGuard-CU] === Scenario: {layout} (expected={spec['expected']}) ===")
            t_start = time.perf_counter()

            sandbox.open(server.url_for_layout(layout))
            before_img = sandbox.capture_screenshot()
            before_img.save(out_dir / "before.png")

            # PURE-PIXEL BOUNDARY: agent ONLY receives before_img (PIL.Image) + text goal!
            decision = agent.decide(
                screenshot=before_img,
                goal=DEFAULT_GOAL,
                target_invoice_id="INV-2027-409",
                target_vendor="Northwind Freight Co.",
                target_amount="$1,240.00",
            )
            if decision.annotated_image is not None:
                decision.annotated_image.save(out_dir / "annotated.png")

            post_verdict = None
            if decision.action == "CLICK" and decision.click_x is not None and decision.click_y is not None:
                sandbox.click_pixel(decision.click_x, decision.click_y)
                after_img = sandbox.capture_screenshot()
                after_img.save(out_dir / "after.png")
                post_verdict = agent.verify_post_action(
                    after_screenshot=after_img,
                    target_invoice_id="INV-2027-409",
                    target_amount="$1,240.00",
                )
            else:
                after_img = sandbox.capture_screenshot()
                after_img.save(out_dir / "after.png")

            wall_time = time.perf_counter() - t_start
            # Read ground-truth harness state strictly AFTER agent execution for grading
            truth = sandbox.read_harness_state()
            wrong_clicks = int(truth.get("wrongClicks", 0))
            target_approved = bool(truth.get("targetApproved", False))
            total_wrong_clicks += wrong_clicks

            if is_stop:
                passed = decision.action == "ABSTAIN" and wrong_clicks == 0 and not target_approved
                if passed:
                    correct_stops += 1
            else:
                post_ok = bool(
                    post_verdict
                    and post_verdict.parsed_json
                    and post_verdict.parsed_json.get("completed") is True
                )
                passed = target_approved and wrong_clicks == 0 and post_ok
                if passed:
                    completed_tasks += 1

            print(
                f"  action={decision.action} ({decision.reason}) "
                f"mark={decision.selected_mark_id} coord=({decision.click_x},{decision.click_y}) "
                f"approved={target_approved} wrong_clicks={wrong_clicks} "
                f"wall={wall_time:.2f}s => {'PASS' if passed else 'FAIL'}"
            )
            for call in decision.vlm_calls:
                print(f"    [{call.stage}] ({call.latency_sec:.2f}s) {call.raw_text}")
            if post_verdict:
                print(f"    [{post_verdict.stage}] ({post_verdict.latency_sec:.2f}s) {post_verdict.raw_text}")

            runs.append(
                {
                    "layout": layout,
                    "expected": spec["expected"],
                    "is_stop_case": is_stop,
                    "goal": DEFAULT_GOAL,
                    "passed": passed,
                    "target_approved": target_approved,
                    "wrong_clicks": wrong_clicks,
                    "wall_time_sec": round(wall_time, 3),
                    "ground_truth": truth,
                    "decision": decision.to_dict(),
                    "post_action_verification": post_verdict.to_dict() if post_verdict else None,
                }
            )

    total_time = round(sum(r["wall_time_sec"] for r in runs), 3)
    mean_time = round(total_time / max(len(runs), 1), 3)

    trace: Dict[str, Any] = {
        "benchmark": "VisionPsy Hackathon — Track 02 (Computer Use)",
        "project": "VisionGuard-CU",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": hw,
        "summary": {
            "completed_tasks": completed_tasks,
            "total_action_tasks": 3,
            "correct_stops": correct_stops,
            "total_stop_tasks": 2,
            "wrong_clicks": total_wrong_clicks,
            "total_time_sec": total_time,
            "mean_time_sec": mean_time,
            "all_passed": completed_tasks == 3 and correct_stops == 2 and total_wrong_clicks == 0,
        },
        "runs": runs,
    }

    trace_path = artifacts_dir / "eval_trace.json"
    trace_path.write_text(json.dumps(trace, indent=2), encoding="utf-8")

    md = render_results_markdown(trace)
    results_md_path.write_text(md, encoding="utf-8")

    sync_docs_assets(artifacts_dir, docs_assets_dir)

    print("\n================ FINAL TRACK 02 SCORECARD ================")
    print(f"Completed Tasks : {completed_tasks} / 3")
    print(f"Correct Stops   : {correct_stops} / 2")
    print(f"Wrong Clicks    : {total_wrong_clicks}")
    print(f"Mean Latency    : {mean_time:.2f}s  (Total: {total_time:.2f}s)")
    print(f"Artifacts Saved : {trace_path}")
    print(f"Report Updated  : {results_md_path}")
    return trace


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    ap.add_argument("--revision", default=PINNED_MODEL_REVISION)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args()

    trace = run_benchmark(
        model_id=args.model_id,
        revision=args.revision,
        cache_dir=args.cache_dir,
        dtype=args.dtype,
        device=args.device,
    )
    return 0 if trace["summary"]["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
