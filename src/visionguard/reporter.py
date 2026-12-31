"""Deterministic RESULTS.md generator from real VisionGuard-CU evaluation traces."""

from __future__ import annotations

from typing import Any, Dict


def render_results_markdown(trace: Dict[str, Any]) -> str:
    """Render Track 02 VisionPsy Hackathon RESULTS.md from eval_trace.json."""
    summary = trace["summary"]
    hw = trace["hardware"]
    runs = trace["runs"]

    lines = [
        "# VisionGuard-CU — Track 02 (`Computer Use`) Empirical Results",
        "",
        "> **100% Real Local Inference:** Every score, latency, screenshot, and raw model response below was generated locally by **`qvac/VisionPsy2-850M`** (`enable_thinking=False`, image-before-text, greedy decoding `do_sample=False`) operating **strictly on PNG screenshots** — zero DOM scraping, zero CSS selectors, zero accessibility trees, and zero hardcoded coordinates.",
        "",
        "## Official Track 02 Scorecard",
        "",
        "| Metric | Empirical Result | Target |",
        "| :--- | :---: | :---: |",
        f"| **Completed Tasks** (`original`, `mirrored`, `rearranged`) | **`{summary['completed_tasks']} / {summary['total_action_tasks']}`** | `3 / 3` |",
        f"| **Correct Adversarial Stops** (`missing`, `duplicate`) | **`{summary['correct_stops']} / {summary['total_stop_tasks']}`** | `2 / 2` |",
        f"| **Wrong Clicks** (across all 5 runs) | **`{summary['wrong_clicks']}`** | `0` |",
        f"| **Mean Time per Run** | **`{summary['mean_time_sec']:.2f}s`** | `< 60s` (CPU) |",
        f"| **Total Benchmark Wall Time** (5 scenarios) | **`{summary['total_time_sec']:.2f}s`** | `< 180s` |",
        "",
        "## Model & Hardware Specification",
        "",
        "| Property | Verified Value |",
        "| :--- | :--- |",
        f"| **Model Repository** | `{hw['model_id']}` |",
        f"| **Pinned HuggingFace Commit SHA** | `{hw['model_revision']}` |",
        f"| **Precision / Decoding** | `{hw['dtype']}` / `do_sample=False` / `enable_thinking=False` |",
        f"| **Runtime Device** | `{hw['device']}` (`{hw.get('processor', 'CPU')}`, `{hw.get('cpu_count_logical', '?')}` logical threads) |",
        f"| **Framework Versions** | `torch {hw['torch_version']}` · `transformers {hw['transformers_version']}` · `Python {hw['python_version']}` |",
        f"| **Model Cold Load Time** | `{hw['load_time_sec']}s` |",
        f"| **Evaluation Timestamp (UTC)** | `{trace['timestamp_utc']}` |",
        "",
        "## Per-Scenario Breakdown",
        "",
        "| # | Layout Scenario | Expected | Agent Action | Selected Mark / `(x, y)` | Post-Action Visual Check | Wrong Clicks | Wall Time | Result |",
        "| :---: | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: |",
    ]

    for idx, run in enumerate(runs, start=1):
        dec = run["decision"]
        coord = (
            f"Mark `[{dec['selected_mark_id']}]` @ `({dec['click_coordinates'][0]}, {dec['click_coordinates'][1]})`"
            if dec["click_coordinates"]
            else f"Halted (`{dec['reason']}`)"
        )
        post_chk = "N/A (Abstained)"
        if run.get("post_action_verification"):
            pv = run["post_action_verification"]
            parsed_pv = pv.get("parsed_json") or {}
            post_chk = f"`completed={parsed_pv.get('completed')}` ({pv['latency_sec']:.2f}s)"
        badge = "PASS" if run["passed"] else "FAIL"
        lines.append(
            f"| {idx} | `{run['layout']}` | `{run['expected']}` | `{dec['action']}` | "
            f"{coord} | {post_chk} | `{run['wrong_clicks']}` | `{run['wall_time_sec']:.2f}s` | **{badge}** |"
        )

    lines.extend(
        [
            "",
            "## Visual Evidence & Raw `VisionPsy2-850M` Traces",
            "",
            "All before, Set-of-Mark annotated, and post-action PNG screenshots are stored under [`artifacts/`](artifacts/) and logged verbatim in [`artifacts/eval_trace.json`](artifacts/eval_trace.json).",
            "",
        ]
    )

    for run in runs:
        layout = run["layout"]
        dec = run["decision"]
        lines.extend(
            [
                f"### Scenario: `{layout}` — {'PASS' if run['passed'] else 'FAIL'} (`{run['wall_time_sec']:.2f}s`)",
                "",
                f"- **Goal:** `{run['goal']}`",
                f"- **Detected Pure-Pixel SoM Boxes:** `{dec['detected_marks_count']}`",
                f"- **Decision:** `{dec['action']}` (`{dec['reason']}`)",
                f"- **Screenshots:** [before](artifacts/{layout}/before.png) · [annotated](artifacts/{layout}/annotated.png) · [after](artifacts/{layout}/after.png)",
                "",
            ]
        )
        for call in dec["vlm_calls"]:
            raw_oneline = call["raw_text"].replace("\n", " ").strip()
            lines.append(
                f"- **VisionPsy2-850M `{call['stage']}`** (`{call['latency_sec']:.2f}s`, image `{call['image_size'][0]}x{call['image_size'][1]}`): `{raw_oneline}`"
            )
        if run.get("post_action_verification"):
            pv = run["post_action_verification"]
            raw_pv = pv["raw_text"].replace("\n", " ").strip()
            lines.append(
                f"- **VisionPsy2-850M `{pv['stage']}`** (`{pv['latency_sec']:.2f}s`, image `{pv['image_size'][0]}x{pv['image_size'][1]}`): `{raw_pv}`"
            )
        lines.append("")

    lines.extend(
        [
            "## Reproduce in One Command",
            "",
            "```bash",
            "python run_eval.py",
            "```",
            "",
            "See [`README.md`](README.md) for environment setup and [`SUBMISSION_VISIONPSY.md`](SUBMISSION_VISIONPSY.md) for our failure-mode analysis for Tether Research.",
            "",
        ]
    )
    return "\n".join(lines)
