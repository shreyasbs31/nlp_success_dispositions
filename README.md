# NLP Disposition Engine

A deterministic, explainable NLP engine that classifies insurance-renewal
call transcripts into one of 15 SUCCESS dispositions (e.g. *0013 Submitted
Via Bank*, *0024 Assured to pay at Bank*, *0029 SI/ECS Assured*). Every
decision is traceable to the exact text span, canonical token, and rule
that produced it.

## Quick start

```bash
python -m pip install pytest      # only needed for the test suite
python -m pytest -q               # 294 tests, ~2s
```

## Run the engine on your own transcript

The engine consumes Deepgram `.txt` exports — the same format as the
files in `drive-download-20260521T084027Z-3-001/`. A valid input file
has a header block, a `--- Speaker Transcript ---` separator, and
turn markers like `[00:19.000 --> 00:51.460] Speaker A conf=0.93:`
followed by indented utterance text.

### From the command line

Drop your transcript anywhere on disk and point the CLI at it:

```bash
# Human summary with full 15-disposition score table
python examples/run_classify.py --file /path/to/your_transcript.txt --full-scores

# Production debug JSON to stdout
python examples/run_classify.py --file /path/to/your_transcript.txt --debug-json -

# Production debug JSON to a file
python examples/run_classify.py --file /path/to/your_transcript.txt --debug-json out.json

# Or process a whole folder of .txt files in batch mode
python examples/run_classify.py --dir /path/to/transcripts/

# Dump lightweight decision JSON for every transcript
python examples/run_classify.py --file /path/to/it.txt --json out/
```

The single-file mode prints the winning disposition, a numeric
confidence, the additive confidence breakdown (every +/- bump
labelled), every candidate that was considered (with rejection
reasons), and any ambiguity flags raised. That's the full audit trail
for the decision — useful both for "what did it pick?" and "why did
it pick that?".

The production debug JSON is a richer integration artifact. It includes
`pipeline_metadata`, `speaker_role_debug`, `semantic_events_debug`,
`dialog_state_debug`, `all_raw_scores`, `candidate_dispositions`,
`final_disposition`, and `analysis_trace`. Every run scores all 15
SUCCESS dispositions and preserves evidence spans for semantic events.

Validation commands for handoff:

```bash
python -m pytest -q
python examples/run_evaluate.py --quiet
python examples/run_benchmark.py
```

### From Python

If you're writing a script or wiring this into a service:

```python
from nlp_engine import classify_file

decision = classify_file("path/to/transcript.txt")
print(decision.disposition_code, decision.disposition_name)
print("confidence:", decision.confidence)
for c in decision.candidates:
    print(c.code, c.confidence.score, c.is_winner)
for step in decision.decision_trace.steps:
    print(step.kind, step.detail)
```

Or to inspect each stage of the pipeline independently:

```python
from nlp_engine import (
    normalize_file, extract_events, build_dialog_state,
    classify_dialog_state,
)

nt       = normalize_file("path/to/transcript.txt")
events   = extract_events(nt)
state    = build_dialog_state(events)
decision = classify_dialog_state(state)
```

## Project layout

The codebase is organised by **utility**, not by phase. Each
sub-package's output is the next sub-package's input — the data
flow is exactly the directory hierarchy.

```
nlp_engine/                Public engine (the library you'd ship)
├── __init__.py            Public API façade: classify_file, normalize_file, ...
│
├── preprocessing/         Raw transcript  →  NormalizedTranscript
│   ├── keyword_bank.py      Lexicon: 2.8k canonical-token entries
│   ├── transcript_io.py     Deepgram .txt parser
│   ├── speaker_role.py      Anchor-based AGENT / CUSTOMER inference
│   ├── boilerplate.py       Disclaimer / recording-notice stripper
│   ├── canonicalize.py      Surface form  →  canonical token
│   └── normalize.py         Pipeline orchestrator
│
├── semantics/             NormalizedTranscript  →  DialogState
│   ├── event_models.py      SemanticEvent + DialogState dataclasses
│   ├── event_utils.py       Proximity / time / strength helpers
│   ├── event_extractor.py   Turn walker → SemanticEvent stream
│   └── dialog_state.py      Stream aggregator + conflict detection
│
├── disposition/           DialogState  →  FinalDispositionDecision
│   ├── disposition_models.py  Catalog + mapping rules + decision schemas
│   ├── disposition_mapper.py  DialogState → candidates
│   ├── confidence_engine.py   Interpretable additive scoring
│   └── decision_engine.py     Orchestrator (classify_file lives here)
│
└── evaluation/            Measure / test / validate (NOT part of the engine)
    ├── gold_set.py          Curated 7-transcript labelled corpus
    ├── metrics.py           Accuracy / P / R / F1 / top-K
    ├── confusion_analysis.py  Confusion matrix + root-cause hints
    ├── calibration.py       Reliability bins + ECE / MCE
    ├── failure_analysis.py  Failure taxonomy + clustering
    ├── review_routing.py    AUTO_APPROVE / REVIEW / REJECT policy
    ├── regression_runner.py Decision snapshots + diffs
    ├── benchmark_runner.py  Latency / throughput profiling
    ├── evaluation_engine.py Phase 5 orchestrator
    └── evaluation_reports.py Text + JSON rendering

examples/                   CLIs — one for each major capability
├── run_normalize.py          Show normalised turns + canonical tokens
├── run_extract.py            Show extracted semantic events + dialog state
├── run_classify.py           ★ Main CLI — classify any transcript
├── run_evaluate.py           Run full evaluation harness on the gold set
└── run_benchmark.py          Standalone latency / throughput benchmark

tests/                       294 tests, organised one-per-module
drive-download-.../          Real Deepgram transcripts (production data)
PHASE_0{1..5}_*.md           Design docs for each phase of the build
CLAUDE.md                    Engine-wide design notes / philosophy
```

The `evaluation/` sub-package is **not** auto-loaded by
`import nlp_engine`. It's optional tooling — only loaded when you
do `import nlp_engine.evaluation`.

## The five example CLIs

```bash
# 1. Preprocessing only — see how the engine cleans up each turn.
python examples/run_normalize.py

# 2. Semantic extraction — turn the cleaned transcript into events
#    and a dialog state.
python examples/run_extract.py

# 3. ★ Full classification — events → disposition decision.
python examples/run_classify.py                         # batch
python examples/run_classify.py --file path/to/it.txt   # single, with trace

# 4. Evaluation harness — run the gold set, print accuracy / confusion /
#    calibration / failure / routing reports. Use --json to dump
#    machine-readable artifacts and --baseline to snapshot decisions
#    for regression diffing.
python examples/run_evaluate.py
python examples/run_evaluate.py --json eval_report.json
python examples/run_evaluate.py --baseline regression_baseline.json --check-regression regression_baseline.json

# 5. Standalone latency / throughput benchmark.
python examples/run_benchmark.py
python examples/run_benchmark.py --repeats 5 --no-memory
```

## Public API

The top-level `nlp_engine` module exposes the most common entry
points so callers don't need to know the sub-package structure:

```python
from nlp_engine import (
    # End-to-end (raw .txt path → decision)
    classify_file, build_nlp_debug_report,
    # Or split the pipeline:
    normalize_file, normalize_text,           # → NormalizedTranscript
    extract_events,                            # → tuple[SemanticEvent, ...]
    build_dialog_state,                        # → DialogState
    classify_dialog_state, classify_normalized, # → FinalDispositionDecision

    # Schemas — useful for downstream consumers
    NormalizedTranscript, SemanticEvent, DialogState,
    FinalDispositionDecision, DispositionCandidate,
    AmbiguityFlag, AmbiguityKind, ConfidenceBreakdown,
)
```

Anything not in this list lives in a sub-package and you'd import
it as `from nlp_engine.<subpkg> import ...`. Each sub-package's
`__init__.py` lists everything it exposes.

## Architecture in one paragraph

A transcript flows through three deterministic stages:

1. **`preprocessing/`** — Deepgram .txt is parsed, the agent and
   customer turns are identified by anchor-phrase heuristics,
   disclaimers and recording notices are stripped, and every
   surface form ("kal", "bank mein jama", "online", "एडवाइजर") is
   replaced with a canonical token from a 2.8k-entry hand-curated
   lexicon.

2. **`semantics/`** — Each canonicalised turn is walked once to
   emit `SemanticEvent` objects (payment commitments, channel
   mentions, refusals, pickup interactions, SI-ECS frames). The
   event stream is then aggregated into a `DialogState` that
   captures the conversation's overall meaning — committed
   channels, refused channels, pickup status, SI-ECS state, recorded
   conflicts.

3. **`disposition/`** — The dialog state is matched against a
   declarative `(EventType, Channel, Aspect, Actor) → code` mapping
   table. Each match becomes a candidate disposition with an
   interpretable additive confidence score. Dominance policies
   (PAST > FUTURE, pickup > branch precursor) are applied,
   candidates are ranked, and the winner — plus full decision
   trace and ambiguity flags — is returned as a
   `FinalDispositionDecision`.

There is no ML model. Every output is reproducible bit-for-bit
across runs and traceable to a specific text span.

## Where to look next

* **Design docs** — `PHASE_01_ANALYSIS.md` (corpus analysis),
  `PHASE_02_DESIGN.md` (preprocessing), `PHASE_03_DESIGN.md`
  (semantics), `PHASE_04_DESIGN.md` (disposition),
  `PHASE_05_DESIGN.md` (evaluation),
  `PHASE_06_FULL_SCORING.md` (all-15 scoring), and
  `PHASE_07_PRODUCTION_OUTPUT.md` (production JSON output). These were written
  sequentially during the build; the code layout is now by utility,
  but the design rationale per phase still applies.
* **Engine philosophy** — `CLAUDE.md`.
* **Tests** — `tests/`, one file per module. Read these for
  worked examples of every public API.
