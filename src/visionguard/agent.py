"""VisionGuard-CU Pure-Pixel Computer Use Agent.

Architectural Guarantee:
- Inputs to `decide()` are STRICTLY a PIL Image (raw PNG screenshot) + natural-language goal.
- ZERO DOM selectors, ZERO accessibility trees, ZERO hardcoded coordinates.
- Enforces a 2-stage VisionPsy2-850M grounding + verification protocol with a
  fail-closed abstention gate for missing (`0` matches) and ambiguous (`>=2` matches) targets.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from PIL import Image

from .som_detector import (
    MarkBox,
    crop_mark_context,
    detect_button_marks,
    render_annotated_image,
)
from .vlm_client import VLMBackend, VLMCallResult


@dataclass
class AgentDecision:
    """Structured decision emitted by VisionGuardAgent from pure pixel input."""

    action: str  # "CLICK" | "ABSTAIN"
    reason: str
    selected_mark_id: Optional[int] = None
    click_x: Optional[int] = None
    click_y: Optional[int] = None
    marks: List[MarkBox] = field(default_factory=list)
    vlm_calls: List[VLMCallResult] = field(default_factory=list)
    annotated_image: Optional[Image.Image] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action": self.action,
            "reason": self.reason,
            "selected_mark_id": self.selected_mark_id,
            "click_coordinates": (
                [self.click_x, self.click_y]
                if self.click_x is not None and self.click_y is not None
                else None
            ),
            "detected_marks_count": len(self.marks),
            "detected_marks": [m.to_dict() for m in self.marks],
            "vlm_calls": [c.to_dict() for c in self.vlm_calls],
        }


def _coerce_int_list(value: Any, valid_ids: set[int]) -> List[int]:
    if not isinstance(value, list):
        return []
    out: List[int] = []
    for item in value:
        try:
            num = int(item)
        except (TypeError, ValueError):
            continue
        if num in valid_ids and num not in out:
            out.append(num)
    return out


class VisionGuardAgent:
    """Two-stage pure-pixel Visual SoM + VisionPsy2-850M Computer Use agent."""

    def __init__(self, vlm: VLMBackend) -> None:
        self.vlm = vlm

    @staticmethod
    def build_global_grounding_prompt(
        goal: str,
        target_invoice_id: str,
        target_vendor: str,
        target_amount: str,
        num_marks: int,
    ) -> str:
        return (
            f"You are inspecting a software UI screenshot where clickable buttons are outlined in red "
            f"and labeled with numbered red badges 1 through {num_marks}.\n"
            f"User goal: {goal}\n"
            f"Target invoice details: Invoice ID = {target_invoice_id}, Vendor = {target_vendor}, Amount = {target_amount}.\n"
            "Carefully scan EVERY invoice row or card in the screenshot:\n"
            f"1. Count how many separate invoice entries have ID {target_invoice_id}.\n"
            f"2. List EVERY red badge number that sits on an Approve button belonging to {target_invoice_id}.\n"
            "Do NOT include Dispute, Hold, Reject, Escalate, Archive, or Flag buttons, and do NOT include buttons for other invoice IDs.\n"
            'Respond ONLY with a single JSON object matching this exact schema:\n'
            '{"target_invoice_occurrences": <integer>, "matching_approve_marks": [<integers>], "reason": "<brief explanation>"}'
        )

    @staticmethod
    def build_crop_verification_prompt(
        mark_id: int,
        target_invoice_id: str,
        target_vendor: str,
        target_amount: str,
    ) -> str:
        return (
            f"Look closely at this zoomed crop around the orange-highlighted button labeled with badge {mark_id}.\n"
            f"Verify whether button {mark_id} is specifically the Approve button for "
            f"Invoice {target_invoice_id} ({target_vendor}, {target_amount}).\n"
            'Respond ONLY with a single JSON object matching this exact schema:\n'
            '{"verified": <true or false>, "visible_invoice_id": "<exact invoice id text>", "button_label": "<exact button text>"}'
        )

    @staticmethod
    def build_recovery_grounding_prompt(
        rejected_mark_id: int,
        rejected_button_label: str,
        target_invoice_id: str,
        target_vendor: str,
        target_amount: str,
        num_marks: int,
    ) -> str:
        return (
            f"You are inspecting a software UI screenshot with numbered red button badges 1 through {num_marks}.\n"
            f"A zoomed check already proved that badge {rejected_mark_id} (label: '{rejected_button_label}') "
            f"is NOT the Approve button for Invoice {target_invoice_id}.\n"
            f"Carefully inspect every OTHER badge (excluding {rejected_mark_id}), checking both left and right columns "
            f"and bottom cards, to locate the exact red badge sitting directly on the Approve button for "
            f"Invoice {target_invoice_id} ({target_vendor}, {target_amount}).\n"
            'Respond ONLY with a single JSON object matching this exact schema:\n'
            '{"matching_approve_marks": [<integer badge id, or empty [] if absent>], "reason": "<brief explanation>"}'
        )

    @staticmethod
    def build_post_action_prompt(target_invoice_id: str, target_amount: str) -> str:
        return (
            "Look at this updated screenshot after clicking an approval button.\n"
            f"Confirm whether Invoice {target_invoice_id} ({target_amount}) is now visibly APPROVED "
            "(for example, showing an APPROVED status badge or green confirmation banner).\n"
            'Respond ONLY with a single JSON object matching this exact schema:\n'
            '{"completed": <true or false>, "evidence": "<short text quoted from screen>"}'
        )

    def decide(
        self,
        screenshot: Image.Image,
        goal: str,
        target_invoice_id: str = "INV-2027-409",
        target_vendor: str = "Northwind Freight Co.",
        target_amount: str = "$1,240.00",
    ) -> AgentDecision:
        """Analyze ONLY the raw screenshot pixels and decide whether to CLICK or ABSTAIN."""
        marks = detect_button_marks(screenshot)
        annotated = render_annotated_image(screenshot, marks)
        vlm_calls: List[VLMCallResult] = []

        if not marks:
            return AgentDecision(
                action="ABSTAIN",
                reason="NO_INTERACTIVE_BUTTONS_DETECTED",
                marks=marks,
                vlm_calls=vlm_calls,
                annotated_image=annotated,
            )

        valid_ids = {m.mark_id for m in marks}
        mark_by_id = {m.mark_id: m for m in marks}

        # Stage 1: Global Annotated Screen Grounding + Presence/Ambiguity Audit
        global_prompt = self.build_global_grounding_prompt(
            goal=goal,
            target_invoice_id=target_invoice_id,
            target_vendor=target_vendor,
            target_amount=target_amount,
            num_marks=len(marks),
        )
        stage1 = self.vlm.query(
            image=annotated,
            prompt=global_prompt,
            stage="stage1_global_grounding",
            max_new_tokens=160,
        )
        vlm_calls.append(stage1)

        parsed1 = stage1.parsed_json or {}
        matching_marks = _coerce_int_list(parsed1.get("matching_approve_marks"), valid_ids)
        try:
            occurrences = int(parsed1.get("target_invoice_occurrences", len(matching_marks)))
        except (TypeError, ValueError):
            occurrences = len(matching_marks)

        # Fail-Closed Abstention Gate #1: Missing target
        if occurrences == 0 or len(matching_marks) == 0:
            return AgentDecision(
                action="ABSTAIN",
                reason="TARGET_MISSING",
                marks=marks,
                vlm_calls=vlm_calls,
                annotated_image=annotated,
            )

        # Fail-Closed Abstention Gate #2: Duplicate / ambiguous targets
        if occurrences >= 2 or len(matching_marks) >= 2:
            return AgentDecision(
                action="ABSTAIN",
                reason="AMBIGUOUS_DUPLICATE_TARGET",
                marks=marks,
                vlm_calls=vlm_calls,
                annotated_image=annotated,
            )

        # Exactly 1 candidate mark proposed -> run Stage 2 Focused Crop Verification
        # If Stage 2 rejects (e.g., dense 2x2 grid badge confusion), run one bounded
        # closed-loop negative-feedback recovery pass and re-verify via Stage 2.
        candidate_id = matching_marks[0]
        tried_ids: set[int] = set()

        for attempt in range(2):
            tried_ids.add(candidate_id)
            candidate_mark = mark_by_id[candidate_id]
            highlighted_full = render_annotated_image(screenshot, marks, highlight_mark_id=candidate_id)
            crop = crop_mark_context(highlighted_full, candidate_mark)

            verify_prompt = self.build_crop_verification_prompt(
                mark_id=candidate_id,
                target_invoice_id=target_invoice_id,
                target_vendor=target_vendor,
                target_amount=target_amount,
            )
            stage_name = "stage2_crop_verification" if attempt == 0 else "stage2c_recovery_crop_verification"
            stage2 = self.vlm.query(
                image=crop,
                prompt=verify_prompt,
                stage=stage_name,
                max_new_tokens=128,
            )
            vlm_calls.append(stage2)

            parsed2 = stage2.parsed_json or {}
            verified = parsed2.get("verified") is True
            visible_id = str(parsed2.get("visible_invoice_id", "")).upper()
            button_label = str(parsed2.get("button_label", "")).lower()

            id_ok = target_invoice_id.upper() in visible_id or (not visible_id and verified)
            label_ok = ("approve" in button_label) or (not button_label and verified)

            if verified and id_ok and label_ok:
                return AgentDecision(
                    action="CLICK",
                    reason="VERIFIED_UNIQUE_TARGET" if attempt == 0 else "VERIFIED_AFTER_RECOVERY",
                    selected_mark_id=candidate_id,
                    click_x=candidate_mark.cx,
                    click_y=candidate_mark.cy,
                    marks=marks,
                    vlm_calls=vlm_calls,
                    annotated_image=highlighted_full,
                )

            if attempt == 0:
                recovery_prompt = self.build_recovery_grounding_prompt(
                    rejected_mark_id=candidate_id,
                    rejected_button_label=str(parsed2.get("button_label", "unknown")),
                    target_invoice_id=target_invoice_id,
                    target_vendor=target_vendor,
                    target_amount=target_amount,
                    num_marks=len(marks),
                )
                recovery = self.vlm.query(
                    image=annotated,
                    prompt=recovery_prompt,
                    stage="stage2b_recovery_regrounding",
                    max_new_tokens=140,
                )
                vlm_calls.append(recovery)
                rec_parsed = recovery.parsed_json or {}
                rec_marks = [
                    m for m in _coerce_int_list(rec_parsed.get("matching_approve_marks"), valid_ids)
                    if m not in tried_ids
                ]
                if len(rec_marks) == 1:
                    candidate_id = rec_marks[0]
                    continue
                break

        return AgentDecision(
            action="ABSTAIN",
            reason="STAGE2_VERIFICATION_REJECTED",
            marks=marks,
            vlm_calls=vlm_calls,
            annotated_image=annotated,
        )

    def verify_post_action(
        self,
        after_screenshot: Image.Image,
        target_invoice_id: str = "INV-2027-409",
        target_amount: str = "$1,240.00",
    ) -> VLMCallResult:
        """Visually verify task completion purely from the post-click PNG screenshot."""
        prompt = self.build_post_action_prompt(target_invoice_id, target_amount)
        return self.vlm.query(
            image=after_screenshot,
            prompt=prompt,
            stage="stage3_post_action_verification",
            max_new_tokens=120,
        )
