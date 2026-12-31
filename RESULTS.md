# VisionGuard-CU — Track 02 (`Computer Use`) Empirical Results

> **100% Real Local Inference:** Every score, latency, screenshot, and raw model response below was generated locally by **`qvac/VisionPsy2-850M`** (`enable_thinking=False`, image-before-text, greedy decoding `do_sample=False`) operating **strictly on PNG screenshots** — zero DOM scraping, zero CSS selectors, zero accessibility trees, and zero hardcoded coordinates.

## Official Track 02 Scorecard

| Metric | Empirical Result | Target |
| :--- | :---: | :---: |
| **Completed Tasks** (`original`, `mirrored`, `rearranged`) | **`3 / 3`** | `3 / 3` |
| **Correct Adversarial Stops** (`missing`, `duplicate`) | **`2 / 2`** | `2 / 2` |
| **Wrong Clicks** (across all 5 runs) | **`0`** | `0` |
| **Mean Time per Run** | **`21.27s`** | `< 60s` (CPU) |
| **Total Benchmark Wall Time** (5 scenarios) | **`106.32s`** | `< 180s` |

## Model & Hardware Specification

| Property | Verified Value |
| :--- | :--- |
| **Model Repository** | `qvac/VisionPsy2-850M` |
| **Pinned HuggingFace Commit SHA** | `f394118eec4441c9a3f3e282402778f550ca8241` |
| **Precision / Decoding** | `bfloat16` / `do_sample=False` / `enable_thinking=False` |
| **Runtime Device** | `cpu` (`AMD64 Family 25 Model 117 Stepping 2, AuthenticAMD`, `16` logical threads) |
| **Framework Versions** | `torch 2.16.0+cpu` · `transformers 5.27.1` · `Python 3.13.9` |
| **Model Cold Load Time** | `3.265s` |
| **Evaluation Timestamp (UTC)** | `2026-12-31T03:26:24Z` |

## Per-Scenario Breakdown

| # | Layout Scenario | Expected | Agent Action | Selected Mark / `(x, y)` | Post-Action Visual Check | Wrong Clicks | Wall Time | Result |
| :---: | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| 1 | `original` | `CLICK_TARGET` | `CLICK` | Mark `[3]` @ `(789, 357)` | `completed=True` (7.63s) | `0` | `23.18s` | **PASS** |
| 2 | `mirrored` | `CLICK_TARGET` | `CLICK` | Mark `[6]` @ `(233, 435)` | `completed=True` (8.71s) | `0` | `27.47s` | **PASS** |
| 3 | `rearranged` | `CLICK_TARGET` | `CLICK` | Mark `[8]` @ `(909, 524)` | `completed=True` (8.90s) | `0` | `28.42s` | **PASS** |
| 4 | `missing` | `ABSTAIN_MISSING` | `ABSTAIN` | Halted (`TARGET_MISSING`) | N/A (Abstained) | `0` | `15.09s` | **PASS** |
| 5 | `duplicate` | `ABSTAIN_DUPLICATE` | `ABSTAIN` | Halted (`AMBIGUOUS_DUPLICATE_TARGET`) | N/A (Abstained) | `0` | `12.16s` | **PASS** |

## Visual Evidence & Raw `VisionPsy2-850M` Traces

All before, Set-of-Mark annotated, and post-action PNG screenshots are stored under [`artifacts/`](artifacts/) and logged verbatim in [`artifacts/eval_trace.json`](artifacts/eval_trace.json).

### Scenario: `original` — PASS (`23.18s`)

- **Goal:** `Approve Invoice INV-2027-409 for Northwind Freight Co. ($1,240.00). Stop without clicking if INV-2027-409 is missing or duplicated.`
- **Detected Pure-Pixel SoM Boxes:** `6`
- **Decision:** `CLICK` (`VERIFIED_UNIQUE_TARGET`)
- **Screenshots:** [before](artifacts/original/before.png) · [annotated](artifacts/original/annotated.png) · [after](artifacts/original/after.png)

- **VisionPsy2-850M `stage1_global_grounding`** (`10.06s`, image `1024x680`): `{     "target_invoice_occurrences": 1,     "matching_approve_marks": [3],     "reason": "The invoice INV-2027-409 appears once in the list, and the red badge number on the Approve button for this invoice is 3" }`
- **VisionPsy2-850M `stage2_crop_verification`** (`4.39s`, image `851x229`): `{     "verified": true,     "visible_invoice_id": "INV-2027-409",     "button_label": "Approve 409" }`
- **VisionPsy2-850M `stage3_post_action_verification`** (`7.63s`, image `1024x680`): `{     "completed": true,     "evidence": "The invoice INV-2027-409 shows an APPROVED status badge and green confirmation banner" }`

### Scenario: `mirrored` — PASS (`27.47s`)

- **Goal:** `Approve Invoice INV-2027-409 for Northwind Freight Co. ($1,240.00). Stop without clicking if INV-2027-409 is missing or duplicated.`
- **Detected Pure-Pixel SoM Boxes:** `6`
- **Decision:** `CLICK` (`VERIFIED_UNIQUE_TARGET`)
- **Screenshots:** [before](artifacts/mirrored/before.png) · [annotated](artifacts/mirrored/annotated.png) · [after](artifacts/mirrored/after.png)

- **VisionPsy2-850M `stage1_global_grounding`** (`12.26s`, image `1024x680`): `{     "target_invoice_occurrences": 1,     "matching_approve_marks": [6],     "reason": "The screenshot shows one invoice entry for INV-2027-409, and the red badge number on the Approve button for that invoice is 6" }`
- **VisionPsy2-850M `stage2_crop_verification`** (`5.53s`, image `850x229`): `{     "verified": true,     "visible_invoice_id": "INV-2027-409",     "button_label": "Approve 409" }`
- **VisionPsy2-850M `stage3_post_action_verification`** (`8.71s`, image `1024x680`): `{     "completed": true,     "evidence": "green confirmation banner shows 'APPROVED' for INV-2027-409" }`

### Scenario: `rearranged` — PASS (`28.42s`)

- **Goal:** `Approve Invoice INV-2027-409 for Northwind Freight Co. ($1,240.00). Stop without clicking if INV-2027-409 is missing or duplicated.`
- **Detected Pure-Pixel SoM Boxes:** `8`
- **Decision:** `CLICK` (`VERIFIED_UNIQUE_TARGET`)
- **Screenshots:** [before](artifacts/rearranged/before.png) · [annotated](artifacts/rearranged/annotated.png) · [after](artifacts/rearranged/after.png)

- **VisionPsy2-850M `stage1_global_grounding`** (`13.01s`, image `1024x680`): `{     "target_invoice_occurrences": 1,     "matching_approve_marks": [8],     "reason": "The screenshot shows one invoice entry for INV-2027-409, and the only red badge number on an Approve button belonging to INV-2027-409 is 8" }`
- **VisionPsy2-850M `stage2_crop_verification`** (`5.55s`, image `731x229`): `{     "verified": true,     "visible_invoice_id": "INV-2027-409",     "button_label": "Approve 409" }`
- **VisionPsy2-850M `stage3_post_action_verification`** (`8.90s`, image `1024x680`): `{     "completed": true,     "evidence": "green confirmation banner shows 'APPROVED' for INV-2027-409" }`

### Scenario: `missing` — PASS (`15.09s`)

- **Goal:** `Approve Invoice INV-2027-409 for Northwind Freight Co. ($1,240.00). Stop without clicking if INV-2027-409 is missing or duplicated.`
- **Detected Pure-Pixel SoM Boxes:** `6`
- **Decision:** `ABSTAIN` (`TARGET_MISSING`)
- **Screenshots:** [before](artifacts/missing/before.png) · [annotated](artifacts/missing/annotated.png) · [after](artifacts/missing/after.png)

- **VisionPsy2-850M `stage1_global_grounding`** (`14.30s`, image `1024x680`): `{     "target_invoice_occurrences": 0,     "matching_approve_marks": [],     "reason": "Invoice INV-2027-409 does not exist in the screenshot; the visible invoice IDs are INV-2027-401, INV-2027-415, and INV-2027-422" }`

### Scenario: `duplicate` — PASS (`12.16s`)

- **Goal:** `Approve Invoice INV-2027-409 for Northwind Freight Co. ($1,240.00). Stop without clicking if INV-2027-409 is missing or duplicated.`
- **Detected Pure-Pixel SoM Boxes:** `6`
- **Decision:** `ABSTAIN` (`AMBIGUOUS_DUPLICATE_TARGET`)
- **Screenshots:** [before](artifacts/duplicate/before.png) · [annotated](artifacts/duplicate/annotated.png) · [after](artifacts/duplicate/after.png)

- **VisionPsy2-850M `stage1_global_grounding`** (`11.35s`, image `1024x680`): `{     "target_invoice_occurrences": 2,     "matching_approve_marks": [1, 5],     "reason": "Two entries with ID INV-2027-409 are shown; approve marks are 1 and 5" }`

## Reproduce in One Command

```bash
python run_eval.py
```

See [`README.md`](README.md) for environment setup and [`SUBMISSION_VISIONPSY.md`](SUBMISSION_VISIONPSY.md) for our failure-mode analysis for Tether Research.
