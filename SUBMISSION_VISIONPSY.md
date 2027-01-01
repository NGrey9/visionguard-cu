# VisionPsy Hackathon Submission Kit — VisionGuard-CU (Track 02: Computer Use)

Copy-paste-ready submission package for **VisionPsy Hackathon: Build Agents That See** on DoraHacks (`https://dorahacks.io/hackathon/visionpsy/detail`).

---

## 1. Project Metadata

- **Project Name:** `VisionGuard-CU`
- **Track:** `Track 02 — Computer Use`
- **One-Line Tagline:** Fail-closed, pure-pixel Computer Use agent powered locally by `qvac/VisionPsy2-850M` (`3/3` tasks, `2/2` adversarial stops, `0` wrong clicks on CPU).
- **Public GitHub Repository:** `https://github.com/NGrey9/visionguard-cu`
- **Live Interactive Judge Showcase (GitHub Pages):** `https://ngrey9.github.io/visionguard-cu/`
- **Public Demo Video (YouTube):** `https://youtu.be/LGeLhj9c7k4`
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
- **Total Wall Time (all 5 scenarios):** `106.32s` (`21.27s` mean per run; `3.27s` cold model load).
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
| Mean Wall Time per Run (CPU BF16) | **`21.27s`** | `< 60s` |

---

## 4. DoraHacks Form Answer #3 — One Genuinely Difficult Failure Mode & Engineering Fix (For Tether AI Research)

### Failure Mode: Sub-Token Set-of-Mark Badge Aliasing (`22×20px` < `32×32px` Merged Visual Token Stride) & Cardinality Blindness on Dense Grids

When evaluating our **zero-DOM, zero-label-leakage** Computer Use agent locally on `qvac/VisionPsy2-850M`, we empirically encountered and diagnosed a concrete architecture-level failure mode on the dense 8-button `rearranged` 2×2 card grid:

1. **Sub-Token Badge Aliasing (`patch_size=16 × spatial_merge_size=2 = 32×32px`):** `VisionPsy2-850M`'s native Qwen3.5 ViT encoder merges 2×2 patches of 16×16 pixels into `32×32px` visual tokens (`config.json`). When our Set-of-Mark overlay rendered compact `22×20px` red badges (`font=15px`), Stage 1 global grounding on the 1024×680 8-button grid misread bottom-right badge `[8]` (`Approve 409`) as bottom-left badge `[6]` (`Approve 422`) — a real grounding drift that our Stage 2 zoomed-crop verifier caught live (`verified: false, button_label: "Approve 422"`, preventing a wrong click!).
2. **Single-Pass "Best-Box" Prompts Fail Adversarially on Duplicates & Missing Targets:** Asking a sub-1B VLM *"Which button approves INV-2027-409?"* biases greedy decoding toward emitting one plausible mark even when two identical `INV-2027-409` rows exist (`duplicate`) or only visually similar sibling IDs (`401/415/422`) appear (`missing`).

### Engineering Fix Implemented in VisionGuard-CU

1. **Visual-Token-Aligned Set-of-Mark Geometry (`34×26px`, `font=20px`):** Resizing SoM badges in `src/visionguard/som_detector.py` from `22×20px` to `34×26px` with a `2px` white halo aligns every mark digit with `VisionPsy2-850M`'s `32×32px` spatial-merge visual token stride. Immediately upon re-running the exact same zero-leakage `rearranged` screenshot, `VisionPsy2-850M` grounded Mark `[8]` (`Approve 409`) cleanly on Stage 1 (`3/3` tasks, `2/2` stops, `0` wrong clicks).
2. **Explicit Cardinality-First Schema (Stage 1) + Zoomed Context Crop Verification (Stage 2) + Bounded Recovery:** Stage 1 requires both `target_invoice_occurrences` and `matching_approve_marks[]` with a deterministic fail-closed gate (`occurrences != 1` → `ABSTAIN`, `0` clicks). Unique candidates undergo pure-pixel zoomed crop verification (`Stage 2`), leveraging `VisionPsy2-850M`'s `95.55` DocVQA / `87.50` OCRBench strength, with one bounded negative-feedback recovery pass (`Stage 2b`) if Stage 2 ever catches residual drift.
3. **Ecosystem Note for Tether Research (`transformers 5.27.1`):** Passing `enable_thinking=False` directly to `processor.apply_chat_template(...)` on `transformers 5.27.1` emits a warning (`Keyword argument enable_thinking is not a valid argument for this processor and will be ignored` — non-thinking remains active because it is the template default). Documenting `chat_template_kwargs` handling in `qvac-visionpsy2` will keep downstream pipelines warning-free on `transformers >= 5.27`.

---

## 5. `<= 2:00` Public YouTube Demo Script (For 5/5 Demo Points)

1. **`0:00–0:20` Problem & Pure-Pixel Rule:** Show `app/index.html` switching live across `original`, `mirrored`, `rearranged`, `missing`, `duplicate`. Highlight AST test proving zero DOM/selector imports in `agent.py` & `som_detector.py`.
2. **`0:20–1:15` Live Local `python run_eval.py` Execution (Sped 2× on CPU):** Show `qvac/VisionPsy2-850M` loading locally, red Set-of-Mark boxes drawn from raw pixels, clicking `original` (Mark 3), `mirrored` (Mark 6 on opposite side), `rearranged` (Mark 8 neutral slate card), and halting with `0` clicks on `missing` and `duplicate`.
3. **`1:15–1:45` Interactive Judge Showcase (`ngrey9.github.io/visionguard-cu`):** Click through before/annotated/after screenshots and verbatim raw `VisionPsy2-850M` JSON responses.
4. **`1:45–1:58` Reproducibility & Takeaways:** Flash `3/3` tasks, `2/2` stops, `0` wrong clicks, and one-command `python run_eval.py`.

---

## 6. Community Reach Bonus (`250 USDT` Optional Stack)

- Share `https://github.com/NGrey9/visionguard-cu` and `https://ngrey9.github.io/visionguard-cu/` publicly (e.g., X/Twitter or GitHub Discussions) inviting 1 builder to run `pytest -v && python run_eval.py` on their laptop/GPU and report latency + feedback; link that public interaction on the DoraHacks form.
