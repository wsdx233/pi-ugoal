# UGoal Pi Extension

UGoal turns every normal user message into a durable goal and keeps Pi working on it until an independent verifier agrees the overall goal is complete.

## What it does

When enabled:

- A direct user message becomes the active **Goal**.
- The agent is instructed to operate autonomously and keep making progress instead of stopping at intermediate milestones.
- If the agent stops normally, UGoal launches a separate verifier agent (`pi --mode json -p --no-session`) to decide whether the *overall* goal is truly complete.
- If verification fails, UGoal automatically sends a continuation message with the original goal and verifier feedback.
- If the agent ends with an error, UGoal recovers in this order:
  1. compact context and continue;
  2. if compaction fails or does not recover, switch to a fresh-context run (old transcript hidden from the model, original goal and a compact carry-over brief preserved);
  3. if that still fails, give up and stop.
- While running, UGoal monitors context usage and triggers proactive compaction. After compaction it automatically resumes the goal.

## Install / run

Quick test from this directory:

```bash
pi --no-extensions -e ./index.ts
```

Project-local installation:

```bash
mkdir -p .pi/extensions/ugoal
cp index.ts .pi/extensions/ugoal/index.ts
pi
```

Or install as a pi package from this directory:

```bash
pi install . -l
```

## Commands

- `/ugoal-status` - Show current goal and loop state.
- `/ugoal-stop` - Stop UGoal automation for the current session.

## Flags

- `--ugoal` - Enable UGoal (default: `true`).
- `--ugoal-compact-percent <n>` - Proactive compaction threshold as context-window percent (default: `70`).
- `--ugoal-max-continuations <n>` - Max verifier-driven continuations per goal (default: `50`).
- `--ugoal-max-fresh-runs <n>` - Max fresh-session recoveries per goal (default: `1`).
- `--ugoal-verifier-model <provider/model>` - Optional verifier model. Defaults to the current model.

## Notes

UGoal relies on Pi extension APIs. Event handlers cannot directly call Pi's command-only `newSession()` API, so the extension implements automatic “new run” recovery as a fresh-context run: old messages remain in the session file for auditability, but are hidden from subsequent model context while the original goal and carry-over brief are injected.
