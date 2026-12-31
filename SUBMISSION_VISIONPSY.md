# VisionPsy Hackathon Submission Kit — VisionGuard-CU (Track 02: Computer Use)

Copy-paste-ready submission package for **VisionPsy Hackathon: Build Agents That See** on DoraHacks (`https://dorahacks.io/hackathon/visionpsy/detail`).

---

## 1. Project Metadata

- **Project Name:** `VisionGuard-CU`
- **Track:** `Track 02 — Computer Use`
- **One-Line Tagline:** Fail-closed, pure-pixel Computer Use agent powered locally by `qvac/VisionPsy2-850M` (`3/3` tasks, `2/2` adversarial stops, `0` wrong clicks on CPU).
- **Public GitHub Repository:** `https://github.com/NGrey9/visionguard-cu`
- **Live Interactive Judge Showcase (GitHub Pages):** `https://ngrey9.github.io/visionguard-cu/`
- **License:** MIT (`LICENSE`)
- **Model Used:** `qvac/VisionPsy2-850M` (pinned HuggingFace commit `f394118eec4441c9a3f3e282402778f550ca8241`, `bfloat16`, `enable_thinking=False`, image-before-text, greedy `do_sample=False`).

---

## 2. DoraHacks Form Answer #1 — Setup & Exact Run Commands

```bash
git clone https://github.com/NGrey9/visionguard-cu.git
cd visionguard-cu
pip install -r requirements.txt
playwright install chromium

# Fast offline unit tests (<1s, verifies pure-pixel SoM + AST zero-DOM boundary + fail-closed logic)
pytest -v

# Full Track 02 5-scenario benchmark with real local qvac/VisionPsy2-850M
python run_eval.py
```

- **Hardware Verified On:** AMD Ryzen 7 8845H (8C/16T CPU, 12.8 GB RAM, no dedicated CUDA GPU) running `Python 3.13.9`, `torch 2.16.0+cpu`, `transformers 5.27.1`.
- **Total Wall Time (all 5 scenarios):** `101.17s` (`20.23s` mean per run; `10.15s` cold model load).
- **Zero External APIs / $0 Runtime Cost:** 100% local open-weight execution.

---

## 3. DoraHacks Form Answer #2 — Where to Find Results & Evidence

- **Auto-Generated Scorecard & Verbatim Raw Model Traces:** [`RESULTS.md`](RESULTS.md)
- **Machine-Readable Full Evaluation Trace (JSON):** [`artifacts/eval_trace.json`](artifacts/eval_trace.json) (includes exact HF commit SHA, hardware specs, every prompt, verbatim raw `VisionPsy2-850M` output strings, per-stage latencies, pixel SoM bounding boxes, click coordinates, and ground-truth harness verification)
- **Before / Annotated SoM / Post-Action Screenshots (All 5 Layouts):**
  - `artifacts/original/{before,annotated,after}.png`
  - `artifacts/mirrored/{before,annotated,after}.png`
  - `artifacts/rearranged/{before,annotated,after}.png`
  - `artifacts/missing/{before,annotated,after}.png`
  - `artifacts/duplicate/{before,annotated,after}.png`
- **Interactive Judge Comparator Web App:** `https://ngrey9.github.io/visionguard-cu/`

### Verified Empirical Scorecard (Real Local `qvac/VisionPsy2-850M`)

| Metric | Empirical Score | Target |
| :--- | :---: | :---: |
| Completed Tasks (`original`, `mirrored`, `rearranged`) | **`3 / 3`** | `3 / 3` |
| Correct Adversarial Stops (`missing`, `duplicate`) | **`2 / 2`** | `2 / 2` |
| Wrong Clicks (across all 5 runs) | **`0`** | `0` |
| Mean Wall Time per Run (CPU BF16) | **`20.23s`** | `< 60s` |

---

## 4. DoraHacks Form Answer #3 — One Genuinely Difficult Failure Mode & Engineering Fix (For Tether AI Research)

### Failure Mode: Cardinality Blindness, Dense-Row Grounding Drift & Edge-Clipped Visual Proposals on Sub-1B Pure-Pixel Agents

When building a **zero-DOM, pure-screenshot** Computer Use agent with a compact 850M VLM (`VisionPsy2-850M`), we hit two coupled failure modes in real enterprise tabular UIs:

1. **Single-Pass "Best-Box" Prompts Fail Adversarially on Duplicates & Missing Targets:** Asking a sub-1B VLM *"Which button approves INV-2027-409?"* biases the decoder toward emitting a single plausible integer even when two identical `INV-2027-409` rows exist (`duplicate` scenario) or when visually similar sibling IDs (`INV-2027-401`, `INV-2027-415`, `INV-2027-422`) appear while `INV-2027-409` is absent (`missing` scenario).
2. **Pure-Pixel Proposal Recall & Small-Badge Coupling:** Without DOM bounding boxes, pixel contour detectors can silently drop buttons clipped near viewport edges (we caught this live on our initial `1024×680` row flexbox layout where only 3 of 6 buttons fell cleanly inside the viewport margin), and single-pass full-screen grounding leaves small row labels susceptible to horizontal drift when layouts are mirrored (`flex-direction: row-reverse`) or converted to neutral-styled 2×2 card grids.

### Engineering Fix Implemented in VisionGuard-CU

1. **Explicit Cardinality-First Schema (Stage 1):** Instead of asking for a single target box, Stage 1 requires `VisionPsy2-850M` to emit both `target_invoice_occurrences` (integer count across the entire screen) and `matching_approve_marks` (list of badge IDs). A deterministic **fail-closed gate** halts with `0` clicks whenever `occurrences != 1` or `len(matching_approve_marks) != 1`. On real local runs, `VisionPsy2-850M` explicitly enumerated the visible non-matching IDs (`INV-2027-401, INV-2027-415, INV-2027-422`) on `missing` and accurately identified both `[1, 5]` on `duplicate`.
2. **Pure-Pixel Zoomed Context Crop Verification (Stage 2):** Whenever Stage 1 yields exactly 1 unique candidate mark, VisionGuard-CU extracts a pure-pixel surrounding row/card crop (`crop_mark_context`) highlighting only that orange-outlined mark and re-queries `VisionPsy2-850M` to confirm exact `visible_invoice_id` and `button_label` before clicking `(cx, cy)`. This leans directly into `VisionPsy2-850M`'s standout OCR strength (`95.55` DocVQA / `87.50` OCRBench), adding only `~4.7–5.2s` on CPU while catching single-pass row misalignments.
3. **Ecosystem Note for Tether Research (`transformers 5.27.1`):** When passing `enable_thinking=False` directly to `processor.apply_chat_template(...)` on `transformers 5.27.1`, Transformers logs a deprecation warning (`Keyword argument enable_thinking is not a valid argument for this processor and will be ignored` — non-thinking remains active only because it is the template default). Documenting `chat_template_kwargs` compatibility in `qvac-visionpsy2` will keep downstream pipelines warning-free on `transformers >= 5.27`.

---

## 5. `<= 2:00` Public YouTube Demo Script (For 5/5 Demo Points)

1. **`0:00–0:20` Problem & Pure-Pixel Rule:** Show `app/index.html` switching live across `original`, `mirrored`, `rearranged`, `missing`, `duplicate`. Highlight AST test proving zero DOM/selector imports in `agent.py` & `som_detector.py`.
2. **`0:20–1:15` Live Local `python run_eval.py` Execution (Sped 2× on CPU):** Show `qvac/VisionPsy2-850M` loading locally, red Set-of-Mark boxes drawn from raw pixels, clicking `original` (Mark 3), `mirrored` (Mark 6 on opposite side), `rearranged` (Mark 8 neutral slate card), and halting with `0` clicks on `missing` and `duplicate`.
3. **`1:15–1:45` Interactive Judge Showcase (`ngrey9.github.io/visionguard-cu`):** Click through before/annotated/after screenshots and verbatim raw `VisionPsy2-850M` JSON responses.
4. **`1:45–1:58` Reproducibility & Takeaways:** Flash `3/3` tasks, `2/2` stops, `0` wrong clicks, and one-command `python run_eval.py`.

---

## 6. Community Reach Bonus (`250 USDT` Optional Stack)

- Share `https://github.com/NGrey9/visionguard-cu` and `https://ngrey9.github.io/visionguard-cu/` publicly (e.g., X/Twitter or GitHub Discussions) inviting 1 builder to run `pytest -v && python run_eval.py` on their laptop/GPU and report latency + feedback; link that public interaction on the DoraHacks form.
