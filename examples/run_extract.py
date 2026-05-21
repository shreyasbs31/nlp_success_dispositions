"""Example runner for Phase 3 — extract semantic events + dialog state.

    python examples/run_extract.py
        Print a compact event + dialog-state summary for each transcript.

    python examples/run_extract.py --file <path>
        Process a single transcript and print every event in detail.

    python examples/run_extract.py --json out_dir/
        Write events + dialog state as JSON, one file per transcript.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from nlp_engine.semantics.dialog_state import build_dialog_state
from nlp_engine.semantics.event_extractor import extract_events
from nlp_engine.semantics.event_models import DialogState, EventType, SemanticEvent
from nlp_engine.preprocessing.normalize import normalize_file
from nlp_engine.preprocessing.speaker_role import SpeakerRole


TRANSCRIPT_DIR = os.path.join(REPO_ROOT, "drive-download-20260521T084027Z-3-001")


def _short_name(path: str) -> str:
    return os.path.basename(path).replace("Persistency_calling_", "")[:60]


def _print_summary(
    path: str, events: tuple, state: DialogState
) -> None:
    print("=" * 80)
    print(f"FILE: {_short_name(path)}")
    print(f"EVENTS: {len(events)}")
    by_type: dict = {}
    for e in events:
        by_type.setdefault(e.event_type.value, 0)
        by_type[e.event_type.value] += 1
    for et, count in sorted(by_type.items(), key=lambda kv: -kv[1]):
        print(f"   {count:>3d}  {et}")
    print()
    print("CHANNEL STATES:")
    for ch, cs in sorted(state.channel_states.items()):
        flags = []
        if cs.customer_committed:
            flags.append("committed")
        if cs.customer_completed:
            flags.append("completed")
        if cs.customer_refused:
            flags.append("refused")
        if cs.agent_mentioned and not flags:
            flags.append("agent-mentioned")
        print(
            f"   {ch:30s}  [{', '.join(flags)}]"
            f"   strength={cs.strongest_strength.value}"
            f"   last_commit_turn={cs.latest_commitment_turn}"
        )
    print()
    print("PICKUP:", end=" ")
    print(
        f"offered={state.pickup_state.offered}  "
        f"accepted={state.pickup_state.accepted}  "
        f"address={state.pickup_state.address_exchanged}"
    )
    print("SI-ECS:", end=" ")
    se = state.si_ecs_state
    print(
        f"active={se.active_mentioned}  fund_available={se.fund_available}  "
        f"mandate={se.mandate_mentioned}  bouncing={se.bouncing_mentioned}  "
        f"deduction_past={se.deduction_past}  deduction_future={se.deduction_future}"
    )
    print(f"REFUSED CHANNELS: {list(state.refused_channels) or '(none)'}")
    latest = state.latest_commitment()
    strongest = state.strongest_commitment()
    completed = state.latest_completion()
    print()
    print("LATEST COMMITMENT:", _describe_event(latest))
    print("STRONGEST COMMITMENT:", _describe_event(strongest))
    print("LATEST COMPLETION:", _describe_event(completed))
    if state.conflicts:
        print()
        print(f"CONFLICTS: {len(state.conflicts)}")
        for c in state.conflicts:
            print(f"   {c.kind.value}  -> {c.note}")


def _describe_event(ev) -> str:
    if ev is None:
        return "(none)"
    return (
        f"turn={ev.source_turn_index}  type={ev.event_type.value}  "
        f"channel={ev.channel}  strength={ev.strength.value}  "
        f"aspect={ev.aspect.value}"
    )


def _print_event_detail(events: tuple) -> None:
    print()
    print("--- EVENTS ---")
    for e in events:
        print()
        marker = "C" if e.speaker_role == SpeakerRole.CUSTOMER else "A"
        print(
            f"#{e.event_id:>3d} [t{e.source_turn_index:>3d}] {marker} "
            f"{e.event_type.value:24s} "
            f"channel={e.channel}  strength={e.strength.value}  "
            f"aspect={e.aspect.value}  actor={e.actor.value}"
        )
        if e.time_anchor:
            print(
                f"     time: {e.time_anchor.canonical}  "
                f"surface={e.time_anchor.surface!r}  "
                f"dir={e.time_anchor.direction}"
            )
        if e.instrument:
            print(f"     instrument: {e.instrument}")
        if e.bound_event_ids:
            print(f"     bound_to: {list(e.bound_event_ids)}")
        if e.notes:
            print(f"     note: {e.notes}")
        text = e.source_text
        if len(text) > 160:
            text = text[:160] + " ..."
        print(f"     text: {text}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--file",
        help="process a single transcript and print every event in detail",
    )
    parser.add_argument(
        "--json",
        help="output directory; write events + state as JSON per transcript",
    )
    parser.add_argument(
        "--dir",
        default=TRANSCRIPT_DIR,
        help=f"transcript directory (default: {TRANSCRIPT_DIR})",
    )
    args = parser.parse_args()

    if args.file:
        paths = [args.file]
    else:
        paths = sorted(glob.glob(os.path.join(args.dir, "*.txt")))
        if not paths:
            print(f"no .txt files in {args.dir!r}", file=sys.stderr)
            return 1

    out_dir = args.json
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    for path in paths:
        nt = normalize_file(path)
        events = extract_events(nt)
        state = build_dialog_state(events)
        _print_summary(path, events, state)
        if args.file:
            _print_event_detail(events)
        if out_dir:
            out_name = os.path.basename(path).replace(".txt", ".events.json")
            payload = {
                "source_file": path,
                "events": [e.to_dict() for e in events],
                "dialog_state": state.to_dict(),
            }
            with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fp:
                json.dump(payload, fp, indent=2, ensure_ascii=False)
            print(f"  -> wrote {out_name}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
