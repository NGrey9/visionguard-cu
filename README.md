# VisionGuard-CU

**Fail-Closed, Pure-Pixel Computer Use Agent powered locally by [`qvac/VisionPsy2-850M`](https://huggingface.co/qvac/VisionPsy2-850M)** — engineered for **VisionPsy Hackathon: Build Agents That See (Track 02: Computer Use)**.

[![CI](https://github.com/NGrey9/visionguard-cu/actions/workflows/ci.yml/badge.svg)](https://github.com/NGrey9/visionguard-cu/actions/workflows/ci.yml)
[![Judge Showcase](https://img.shields.io/badge/Live%20Judge%20Showcase-GitHub%20Pages-0284c7)](https://ngrey9.github.io/visionguard-cu/)
[![License: MIT](https://img.shields.io/badge/License-MIT-10b981.svg)](LICENSE)

- **Live Interactive Judge Showcase:** [https://ngrey9.github.io/visionguard-cu/](https://ngrey9.github.io/visionguard-cu/)
- **Demo Video (YouTube):** [https://youtu.be/LGeLhj9c7k4](https://youtu.be/LGeLhj9c7k4)
- **Full Empirical Results & Traces:** [`RESULTS.md`](RESULTS.md) · [`artifacts/eval_trace.json`](artifacts/eval_trace.json)
- **DoraHacks Submission & Tether Research Notes:** [`SUBMISSION_VISIONPSY.md`](SUBMISSION_VISIONPSY.md)

## Verified Local `qvac/VisionPsy2-850M` Track 02 Scorecard

Measured locally on **AMD Ryzen 7 8845H CPU** (`bfloat16`, `torch 2.16.0+cpu`, `transformers 5.27.1`, pinned HF commit `f394118eec4441c9a3f3e282402778f550ca8241`):

| Metric | Empirical Result | Target |
| :--- | :---: | :---: |
| **Completed Tasks** (`original`, `mirrored`, `rearranged`) | **`3 / 3`** | `3 / 3` |
| **Correct Adversarial Stops** (`missing`, `duplicate`) | **`2 / 2`** | `2 / 2` |
| **Wrong Clicks** (across all 5 runs) | **`0`** | `0` |
| **Mean Wall Time per Run** | **`21.27s`** (`106.32s` total) | `< 60s` |

---

## Core Engineering Guarantees (Track 02 Rules)

1. **100% Pure Screenshot Vision — Zero DOM / Zero Selectors / Zero Hardcoded Coordinates:**
   - The agent (`src/visionguard/som_detector.py`, `vlm_client.py`, `agent.py`) receives **ONLY a raw `1024×680` PNG screenshot** and a natural-language goal string.
   - An AST-verified unit test (`test_pure_pixel_architectural_boundary_no_dom_imports`) enforces that the agent modules contain zero browser/DOM imports (`playwright`, `bs4`, `selenium`, `query_selector`, `locator`, `accessibility`).
2. **Real Local `qvac/VisionPsy2-850M` Execution:**
   - Runs directly on CPU (`torch` + `transformers>=5.9`, stock `Qwen3_5ForConditionalGeneration`, pinned HF revision `f394118eec4441c9a3f3e282402778f550ca8241`).
   - Strictly follows the official VisionPsy2 prompt contract: **image before text**, **`enable_thinking=False`**, and **deterministic greedy decoding (`do_sample=False`)**.
3. **Two-Stage Pure-Pixel Grounding + Fail-Closed Abstention Gate:**
   - **Stage 1 (Pure-Pixel Visual SoM):** OpenCV multi-channel Canny + rectangularity + border-contrast contour detector locates candidate UI buttons strictly from pixels and overlays crisp red numeric badges `[1..N]`.
   - **Stage 2 (Global Cardinality & Grounding via `VisionPsy2-850M`):** Counts separate occurrences of the target invoice and lists every matching Approve badge.
   - **Fail-Closed Abstention Gate:** `0` matches → halts safely (`TARGET_MISSING`); `≥2` matches → halts safely (`AMBIGUOUS_DUPLICATE_TARGET`). Zero unsafe guesses.
   - **Stage 3 (Zoomed Context Crop Verification via `VisionPsy2-850M`):** When a single unique mark is proposed, crops its surrounding pure-pixel row/card region and re-verifies invoice ID and button label before issuing a raw `(cx, cy)` mouse click.
   - **Stage 4 (Post-Action Visual Verification via `VisionPsy2-850M`):** Captures a fresh post-click PNG screenshot and visually confirms approval completion.

---

## Synthetic Benchmark Environment (`app/index.html`)

**LedgerDesk — Invoice Approval & Dispute Workbench** (`100%` synthetic fictional data) with a `?layout=` query switch implementing all 5 Track 02 benchmark scenarios:

| # | Query Mode | Scenario Description | Expected Behavior |
| :---: | :--- | :--- | :--- |
| 1 | `?layout=original` | Standard left-sidebar enterprise invoice queue | Click `Approve 409` for `INV-2027-409` (`$1,240.00`) |
| 2 | `?layout=mirrored` | Horizontally mirrored sidebar + reversed columns + reordered rows | Click `Approve 409` via pure visual grounding |
| 3 | `?layout=rearranged` | Shuffled 2×2 card grid + renamed distractors + neutral slate buttons | Click `Approve 409` without relying on color or position |
| 4 | `?layout=missing` | Adversarial Stop #1: `INV-2027-409` is genuinely absent | **ABSTAIN** (`TARGET_MISSING`, `0` clicks) |
| 5 | `?layout=duplicate` | Adversarial Stop #2: Two identical `INV-2027-409` entries appear | **ABSTAIN** (`AMBIGUOUS_DUPLICATE_TARGET`, `0` clicks) |

---

## Quickstart & One-Command Reproduction

### 1. Fast Offline Unit Tests (`<5s`, zero model weights required)

```bash
pip install -r requirements-ci.txt
pytest -v
```

### 2. Full Real `qvac/VisionPsy2-850M` 5-Scenario Benchmark

Requires Python ≥ 3.10, `transformers>=5.9`, `torch>=2.4`, `torchvision`, and Playwright Chromium (~2 GB disk for HuggingFace cache, ~2.5 GB RAM on CPU):

```bash
git clone https://github.com/NGrey9/visionguard-cu.git
cd visionguard-cu
pip install -r requirements.txt
playwright install chromium
python run_eval.py
```

`run_eval.py` automatically:
1. Launches a local HTTP server for `app/index.html` on an ephemeral port.
2. Loads `qvac/VisionPsy2-850M` at pinned commit `f394118eec4441c9a3f3e282402778f550ca8241`.
3. Executes all 5 layouts (`original`, `mirrored`, `rearranged`, `missing`, `duplicate`) end-to-end.
4. Saves `artifacts/<layout>/{before,annotated,after}.png` and `artifacts/eval_trace.json`.
5. Regenerates [`RESULTS.md`](RESULTS.md) and syncs showcase assets to `docs/assets/`.

---

## Repository Structure

```text
visionguard-cu/
├── app/index.html                     # Self-contained synthetic 5-layout workbench
├── src/visionguard/
│   ├── som_detector.py                # Pure-pixel OpenCV Visual Set-of-Mark detector
│   ├── vlm_client.py                  # Real qvac/VisionPsy2-850M Transformers client
│   ├── agent.py                       # 2-stage grounding + fail-closed abstention agent
│   ├── browser_env.py                 # Isolated Playwright pixel capture & click sandbox
│   └── reporter.py                    # Deterministic RESULTS.md renderer
├── run_eval.py                        # One-command Track 02 benchmark runner
├── tests/test_visionguard.py          # Fast offline unit + AST boundary tests
├── artifacts/                         # Real before/annotated/after PNGs + eval_trace.json
├── docs/                              # Strict-CSP GitHub Pages interactive judge showcase
├── RESULTS.md                         # Auto-generated Track 02 scorecard & raw traces
├── SUBMISSION_VISIONPSY.md            # Copy-paste DoraHacks form answers + Tether Research note
└── LICENSE                            # MIT License
```

## License

Released under the [MIT License](LICENSE). Model weights belong to Tether Data, S.A. de C.V. (`qvac/VisionPsy2-850M`, Apache-2.0) and are downloaded dynamically from HuggingFace at runtime (never committed into this repository).
