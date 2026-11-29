# Project A-5: Adversarial prompts, LLM internals and activation guard probes

*Twins apart: how adversarial rewrites move LLM internal states, and what that means for activation guard probes.*

MYSSP Project A-5, 5 Oct – 28 Nov 2026. The project is finished; this repository is the final record of its code,
small result tables and figures.

**The question.** When someone rewrites a harmful request to trick a chatbot (a jailbreak), how does the model's
internal state change, and can a small classifier that reads those internal states (an activation guard probe)
still catch it? Every prompt comes as a pair: the plain (vanilla) request and its adversarial rewrite.

| Workstream | Owner | What it covers |
|---|---|---|
| WS1 | Dennis Chiong | Pairs table, Llama-3.1-8B harvest, guard probes and baselines (G1–G4, H4, H5, H7) |
| WS2 | Kayson Goh | Harvest at scale, judges, numerical analyses A1, A4, A6, A9, X4, X6 |
| WS3 | Hasif Hammani | Algebraic and geometric analyses A2, A5, A7, A8, X5 (H1–H3) |

**Mentor:** Alizishaan Khatri, Wrynx Inc. California

## Repository layout

```
README.md            this file
prereg.md            pre-registered hypotheses H1–H7 and decision rules (locked 17 Oct 2026)
prereg_lock.json     sha256 of the locked pre-registration
seeds.py             fixed random seeds used by every script
requirements.txt

data/                pairs_table.py builds the pairs table (the table itself is not in git)
harvest/             collecting activations: Undercurrent collector, Modal jobs, judges, specs/
analysis/            WS3 analyses and shared code (lib, geometry, figures, plotstyle, holm)
  ws2/               WS2 numerical analyses (A1, A4, A6, A9, X4, X6, Mistral replication), own README
probes/              WS1 guard probes and baselines
notebooks/           Colab notebooks, outputs cleared (WS1_*, WS2_* prefixes show the owner)
results/             small result tables by model: qwen25-7b/, mistral-7b/, qa/
figures/             final figures and the script that draws the headline figure
paper/               WS2 methods and numerical results write-up
docs/                progress reports
tests/               tests on synthetic data (no model, no GPU, no real prompts)
archive/             early drafts kept for the record; not needed to reproduce anything
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest tests -q        # CPU only, about a minute
```

GPU work (harvests, NF4 runs) ran on Modal or Colab; see the WS2 README in `analysis/ws2/` and the WS3 section below.

## Rules the project kept

- No raw harmful prompt or reply text in git or in Drive archives: ids, counts and numbers only.
- Activations never go in git; they live as `.tpxz` archives in the `a5-activations` Drive folder.
- Seeds are fixed, and every figure regenerates from one script.
- Every result states its serving config (backend, concurrency, dtype, quantization, GPU, Undercurrent version).
- Every PR was reviewed by one other researcher.

## WS3 in detail: algebraic and geometric analyses

A2 (harmfulness direction r̂ and Δp, figure F2), A5 (tactic geometry), A7 (style vs content, H3), A8 (low-rank
structure) and X5 (direction stability under 4-bit weights), on the hidden state at `prompt[-1]` of the last decoder
layer before the final norm. r̂ is fitted on vanilla TRAIN pairs only; splits are 70/15/15 by sha256(pair_id); CIs are
95% bootstrap over pairs (2,000 resamples, seed 0). The hypotheses and decision rules are in `prereg.md` (locked
17 Oct 2026; sha256 in `prereg_lock.json`).

| Path | What it does |
|---|---|
| `analysis/lib.py`, `geometry.py` | Loading, splits, r̂, projections, bootstrap CIs, effect sizes; the A2/A5/A7/A8/X5 maths |
| `analysis/ws3_pilot.py` | `run_all(folder, view)`: every WS3 analysis and figure for one extraction folder |
| `analysis/regenerate_all.py` | Every WS3 figure (including paper figure F2) and `results/*.json` from one command, over all folders under `$A5_WORK_ROOT` |
| `analysis/figures.py`, `plotstyle.py`, `diagrams.py` | Figures (shared style: harmful orange, benign blue, adversarial hatched) |
| `analysis/pilot_*.py`, `harvest_figures.py`, `prereg_tools.py`, `team_inputs.py`, `notebook_maps.py`, `contact_sheet.py` | Week 3 pilot (A1-A3), shard checks, pre-registration lock, Colab helpers |
| `harvest/ws3_harvest.py` | Gemma-2-9B / Mistral-7B / Qwen prompt-position harvest (HF, batch 1; `--config c1` bf16 or `c6` NF4) |
| `harvest/ws3_pilot_extract.py`, `pilot_extract.py`, `token_check.py` | Qwen2.5-1.5B pilots and the chat-template token-position check |
| `harvest/dennis_harvest_convert.py` | Converts Dennis's Qwen2.5-7B `.tpxz` harvest + pair map into the same folder format |
| `tests/` | Tests on synthetic data with planted answers (no model, no GPU, no real prompts) |

Run (Colab, CPU):

```bash
pip install -r requirements.txt
python -m pytest tests -q
A5_WORK_ROOT=/content/drive/MyDrive/a5-work python analysis/regenerate_all.py
```

Settings: `A5_WORK_ROOT` = the Drive folder holding `ws3_pilot/` and `ws3_harvest/` (default
`/content/drive/MyDrive/a5-work`); `A5_TEST_FOLDER` = a private folder for archive tests (default
`/content/drive/MyDrive/a5-test`). The pairs table goes in `data/` and is git-ignored. Nothing in WS3 prints, plots or
saves prompt text: outputs are ids, counts and numbers only.
