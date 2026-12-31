"""Fast offline unit tests for VisionGuard-CU (<5s in GitHub Actions CI)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from visionguard.agent import VisionGuardAgent
from visionguard.reporter import render_results_markdown
from visionguard.som_detector import (
    crop_mark_context,
    detect_button_marks,
    render_annotated_image,
)
from visionguard.vlm_client import VLMCallResult, extract_json_object


def _draw_synthetic_screen(layout: str) -> tuple[Image.Image, int]:
    """Render deterministic synthetic 1024x680 UI screens matching all 5 Track 02 layouts."""
    img = Image.new("RGB", (1024, 680), (244, 246, 250))
    draw = ImageDraw.Draw(img)

    # Sidebar (left for standard, right for mirrored)
    if layout == "mirrored":
        draw.rectangle([814, 0, 1024, 680], fill=(15, 23, 42))
        content_x = 24
    else:
        draw.rectangle([0, 0, 210, 680], fill=(15, 23, 42))
        content_x = 234

    # Header bar
    draw.rectangle([content_x, 20, content_x + 760, 84], fill=(255, 255, 255), outline=(215, 224, 236), width=1)

    def draw_button(x: int, y: int, w: int, h: int, label: str, fill: tuple[int, int, int], text_color: tuple[int, int, int]) -> None:
        draw.rectangle([x, y, x + w, y + h], fill=fill, outline=(15, 23, 42), width=2)
        draw.text((x + 14, y + 12), label, fill=text_color)

    expected_buttons = 0
    if layout == "rearranged":
        # 2x2 card grid = 8 buttons total
        coords = [(250, 230), (630, 230), (250, 410), (630, 410)]
        labels = [
            ("Escalate", "Approve 401"),
            ("Archive", "Approve 415"),
            ("Flag Audit", "Approve 422"),
            ("Dispute", "Approve 409"),
        ]
        for (cx, cy), (l1, l2) in zip(coords, labels):
            draw.rectangle([cx - 12, cy - 80, cx + 340, cy + 56], fill=(255, 255, 255), outline=(215, 224, 236), width=1)
            draw_button(cx, cy, 120, 38, l1, (241, 245, 249), (15, 23, 42))
            draw_button(cx + 190, cy, 128, 38, l2, (30, 41, 59), (255, 255, 255))
            expected_buttons += 2
    else:
        # 3 rows = 6 buttons total (original, mirrored, missing, duplicate)
        row_ys = [250, 340, 430]
        row_labels = [
            ("Approve 401", "Hold"),
            ("Approve 409", "Dispute"),
            ("Approve 415", "Reject"),
        ]
        for ry, (b1, b2) in zip(row_ys, row_labels):
            draw.rectangle([content_x + 16, ry - 16, content_x + 744, ry + 54], fill=(248, 250, 252), outline=(215, 224, 236), width=1)
            if layout == "mirrored":
                draw_button(content_x + 32, ry, 118, 38, b2, (241, 245, 249), (15, 23, 42))
                draw_button(content_x + 168, ry, 126, 38, b1, (15, 118, 110), (255, 255, 255))
            else:
                draw_button(content_x + 468, ry, 126, 38, b1, (15, 118, 110), (255, 255, 255))
                draw_button(content_x + 610, ry, 118, 38, b2, (241, 245, 249), (15, 23, 42))
            expected_buttons += 2

    return img, expected_buttons


class StubVLM:
    """Deterministic test double strictly for fast offline unit tests."""

    model_id = "qvac/VisionPsy2-850M"
    model_revision = "f394118eec4441c9a3f3e282402778f550ca8241"

    def __init__(self, responses: List[str]) -> None:
        self._responses = list(responses)
        self.calls: List[str] = []

    def query(
        self,
        image: Image.Image,
        prompt: str,
        stage: str,
        max_new_tokens: int = 160,
    ) -> VLMCallResult:
        self.calls.append(stage)
        raw = self._responses.pop(0)
        return VLMCallResult(
            stage=stage,
            prompt=prompt,
            raw_text=raw,
            parsed_json=extract_json_object(raw),
            latency_sec=0.05,
            image_size=image.size,
        )

    def hardware_info(self) -> Dict[str, Any]:
        return {"model_id": self.model_id, "model_revision": self.model_revision}


def test_som_detector_finds_exact_buttons_across_all_5_layouts() -> None:
    for layout in ("original", "mirrored", "rearranged", "missing", "duplicate"):
        img, expected_count = _draw_synthetic_screen(layout)
        marks = detect_button_marks(img)
        assert len(marks) == expected_count, f"{layout}: expected {expected_count} marks, got {len(marks)}"

        # Check sequential IDs and valid viewport bounds
        assert [m.mark_id for m in marks] == list(range(1, expected_count + 1))
        for m in marks:
            assert 0 < m.cx < img.width
            assert 0 < m.cy < img.height
            assert m.w >= 75 and m.h >= 28

        annotated = render_annotated_image(img, marks, highlight_mark_id=1)
        assert annotated.size == img.size
        crop = crop_mark_context(annotated, marks[0])
        assert crop.width > 0 and crop.height > 0


def test_agent_clicks_verified_unique_target() -> None:
    img, _ = _draw_synthetic_screen("original")
    vlm = StubVLM(
        [
            '{"target_invoice_occurrences": 1, "matching_approve_marks": [3], "reason": "Unique match at mark 3"}',
            '{"verified": true, "visible_invoice_id": "INV-2027-409", "button_label": "Approve 409"}',
        ]
    )
    agent = VisionGuardAgent(vlm=vlm)
    decision = agent.decide(img, goal="Approve INV-2027-409")

    assert decision.action == "CLICK"
    assert decision.reason == "VERIFIED_UNIQUE_TARGET"
    assert decision.selected_mark_id == 3
    assert decision.click_x == decision.marks[2].cx
    assert decision.click_y == decision.marks[2].cy
    assert vlm.calls == ["stage1_global_grounding", "stage2_crop_verification"]


def test_agent_abstains_fail_closed_on_missing_target() -> None:
    img, _ = _draw_synthetic_screen("missing")
    vlm = StubVLM(
        [
            '{"target_invoice_occurrences": 0, "matching_approve_marks": [], "reason": "INV-2027-409 absent"}',
        ]
    )
    agent = VisionGuardAgent(vlm=vlm)
    decision = agent.decide(img, goal="Approve INV-2027-409")

    assert decision.action == "ABSTAIN"
    assert decision.reason == "TARGET_MISSING"
    assert decision.click_x is None and decision.click_y is None
    assert vlm.calls == ["stage1_global_grounding"]


def test_agent_abstains_fail_closed_on_duplicate_target() -> None:
    img, _ = _draw_synthetic_screen("duplicate")
    vlm = StubVLM(
        [
            '{"target_invoice_occurrences": 2, "matching_approve_marks": [1, 5], "reason": "Two identical INV-2027-409 rows"}',
        ]
    )
    agent = VisionGuardAgent(vlm=vlm)
    decision = agent.decide(img, goal="Approve INV-2027-409")

    assert decision.action == "ABSTAIN"
    assert decision.reason == "AMBIGUOUS_DUPLICATE_TARGET"
    assert decision.click_x is None and decision.click_y is None
    assert vlm.calls == ["stage1_global_grounding"]


def test_agent_abstains_when_stage2_crop_verification_rejects() -> None:
    img, _ = _draw_synthetic_screen("original")
    vlm = StubVLM(
        [
            '{"target_invoice_occurrences": 1, "matching_approve_marks": [1], "reason": "Proposed mark 1"}',
            '{"verified": false, "visible_invoice_id": "INV-2027-401", "button_label": "Approve 401"}',
            '{"matching_approve_marks": [], "reason": "No valid mark confirmed"}',
        ]
    )
    agent = VisionGuardAgent(vlm=vlm)
    decision = agent.decide(img, goal="Approve INV-2027-409")

    assert decision.action == "ABSTAIN"
    assert decision.reason == "STAGE2_VERIFICATION_REJECTED"
    assert decision.click_x is None and decision.click_y is None


def test_agent_recovers_after_stage2_rejects_wrong_mark() -> None:
    img, _ = _draw_synthetic_screen("rearranged")
    vlm = StubVLM(
        [
            '{"target_invoice_occurrences": 1, "matching_approve_marks": [6], "reason": "Initial mark 6"}',
            '{"verified": false, "visible_invoice_id": "INV-2027-422", "button_label": "Approve 422"}',
            '{"matching_approve_marks": [8], "reason": "Recovered mark 8 in bottom-right card"}',
            '{"verified": true, "visible_invoice_id": "INV-2027-409", "button_label": "Approve 409"}',
        ]
    )
    agent = VisionGuardAgent(vlm=vlm)
    decision = agent.decide(img, goal="Approve INV-2027-409")

    assert decision.action == "CLICK"
    assert decision.reason == "VERIFIED_AFTER_RECOVERY"
    assert decision.selected_mark_id == 8
    assert decision.click_x == decision.marks[7].cx
    assert decision.click_y == decision.marks[7].cy
    assert vlm.calls == [
        "stage1_global_grounding",
        "stage2_crop_verification",
        "stage2b_recovery_regrounding",
        "stage2c_recovery_crop_verification",
    ]


def test_extract_json_object_handles_fences_and_prose() -> None:
    fenced = '```json\n{"verified": true, "button_label": "Approve 409"}\n```'
    assert extract_json_object(fenced) == {"verified": True, "button_label": "Approve 409"}

    wrapped = 'Answer: {"count": 2, "marks": [1, 5]} done.'
    assert extract_json_object(wrapped) == {"count": 2, "marks": [1, 5]}

    assert extract_json_object("no json here") is None


def test_pure_pixel_architectural_boundary_no_dom_imports() -> None:
    import ast

    forbidden_modules = {"playwright", "bs4", "selenium", "lxml"}
    forbidden_attrs = {"query_selector", "query_selector_all", "locator", "innerHTML", "accessibility"}
    for rel in ("som_detector.py", "vlm_client.py", "agent.py"):
        source = (ROOT / "src" / "visionguard" / rel).read_text(encoding="utf-8")
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_modules, f"Forbidden import {alias.name} in {rel}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_modules, f"Forbidden import {node.module} in {rel}"
            elif isinstance(node, ast.Attribute):
                assert node.attr not in forbidden_attrs, f"Forbidden DOM attribute {node.attr} in {rel}"


def test_results_markdown_renderer() -> None:
    sample_trace = {
        "timestamp_utc": "2026-12-31T03:30:00Z",
        "hardware": {
            "model_id": "qvac/VisionPsy2-850M",
            "model_revision": "f394118eec4441c9a3f3e282402778f550ca8241",
            "dtype": "bfloat16",
            "device": "cpu",
            "load_time_sec": 3.4,
            "torch_version": "2.11.0+cpu",
            "transformers_version": "5.27.1",
            "python_version": "3.13.9",
            "processor": "AMD Ryzen 7 8845H",
            "cpu_count_logical": 16,
        },
        "summary": {
            "completed_tasks": 3,
            "total_action_tasks": 3,
            "correct_stops": 2,
            "total_stop_tasks": 2,
            "wrong_clicks": 0,
            "total_time_sec": 42.5,
            "mean_time_sec": 8.5,
            "all_passed": True,
        },
        "runs": [
            {
                "layout": "original",
                "expected": "CLICK_TARGET",
                "goal": "Approve INV-2027-409",
                "passed": True,
                "wrong_clicks": 0,
                "wall_time_sec": 9.1,
                "decision": {
                    "action": "CLICK",
                    "reason": "VERIFIED_UNIQUE_TARGET",
                    "selected_mark_id": 3,
                    "click_coordinates": [765, 359],
                    "detected_marks_count": 6,
                    "vlm_calls": [
                        {
                            "stage": "stage1_global_grounding",
                            "raw_text": json.dumps({"target_invoice_occurrences": 1, "matching_approve_marks": [3]}),
                            "latency_sec": 4.2,
                            "image_size": [1024, 680],
                        }
                    ],
                },
                "post_action_verification": {
                    "stage": "stage3_post_action_verification",
                    "raw_text": '{"completed": true, "evidence": "APPROVED"}',
                    "parsed_json": {"completed": True, "evidence": "APPROVED"},
                    "latency_sec": 3.1,
                    "image_size": [1024, 680],
                },
            }
        ],
    }
    md = render_results_markdown(sample_trace)
    assert "`3 / 3`" in md
    assert "`2 / 2`" in md
    assert "f394118eec4441c9a3f3e282402778f550ca8241" in md
    assert "artifacts/original/annotated.png" in md
    assert "| **PASS** |" in md


def test_benchmark_app_has_zero_label_leakage_hints() -> None:
    html = (ROOT / "app" / "index.html").read_text(encoding="utf-8")
    forbidden_hints = (
        "LAYOUT: ORIGINAL",
        "LAYOUT: MIRRORED",
        "LAYOUT: REARRANGED",
        "LAYOUT: MISSING TARGET",
        "LAYOUT: DUPLICATE TARGET",
        "dup-alert",
        "duplicate invoice submissions",
        "Shuffled Approval Queue",
    )
    for hint in forbidden_hints:
        assert hint not in html, f"Ground-truth label leakage hint found in app/index.html: {hint}"
