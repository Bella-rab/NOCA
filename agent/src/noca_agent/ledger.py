# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compact, role-specific step ledger rendered from stored step results.

The store keeps every observation and remains the source of truth. Models see a
ledger instead of raw observation dumps: each step's outcome, the state it left,
the facts it recorded and its evidence, with observation payloads shortened or
omitted by role. Executors read full observations with the step_details tool.
"""

from __future__ import annotations

from dataclasses import asdict
import json

BRIEF = 240       # Characters kept from an observation that is not evidence.
EVIDENCE = 2000   # Characters kept from cited evidence of a dependency step.
TAIL = 3          # Latest observations shown for dependencies and unfinished steps.
MAX_COMPACT_LEVEL = 4  # Last compact_ledger level; also the assessor's least detail.

NOTE = ("Results are a compact ledger of earlier steps: outcome, state left, recorded facts and "
        "evidence. Long observation payloads are shortened and others omitted; nothing is lost. "
        "Historical results are not current target state.")


def _text(value, limit: int) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    if len(text) <= limit:
        return text
    return text[:limit] + f"... [{len(text) - limit} more characters]"


def _brief(observation, limit: int) -> dict:
    entry = {"id": observation.id, "tool": observation.tool, "result": _text(observation.result, limit)}
    if observation.arguments:
        entry["arguments"] = _text(observation.arguments, 200)
    return entry


def record(result, step: dict | None, detail: str) -> dict:
    """One ledger entry. detail is "full", "dependency" or "summary"."""
    entry = {"step_id": result.step_id, "profile": result.profile, "status": result.status,
             "error": result.error, "output": result.output.model_dump() if result.output else None}
    if step:
        entry["description"] = step["description"]
        if step.get("skills"):
            entry["skills_assigned"] = list(step["skills"])
    if result.uncertain_call_id:
        entry["uncertain_call_id"] = result.uncertain_call_id
    # Skill instructions are reference text, not target state: list which were loaded, not their text.
    loaded = [o.arguments.get("id") for o in result.observations if o.tool == "load_capability" and o.arguments]
    if loaded:
        entry["skills_loaded"] = list(dict.fromkeys(loaded))
    observations = [o for o in result.observations if o.tool != "load_capability"]
    if detail == "full":
        entry["observations"] = [asdict(o) for o in observations]
        return entry
    evidence = set(result.output.evidence) if result.output else set()
    shown = []
    for index, observation in enumerate(observations):
        # The final observations show the state a dependency or an unfinished step left.
        tail = index >= len(observations) - TAIL and (detail == "dependency" or result.status != "completed")
        if observation.id in evidence:
            shown.append(_brief(observation, EVIDENCE if detail == "dependency" else BRIEF))
        elif tail:
            shown.append(_brief(observation, BRIEF))
    entry["observations"] = shown
    if omitted := len(observations) - len(shown):
        entry["omitted_observations"] = omitted
    return entry


def dependencies(plan, step_id: str) -> set[str]:
    """Transitive dependencies of a step in the current plan."""
    steps = {s.id: s for s in plan.steps} if plan else {}
    found, pending = set(), list(steps[step_id].dependencies) if step_id in steps else []
    while pending:
        current = pending.pop()
        if current not in found:
            found.add(current)
            pending.extend(steps[current].dependencies if current in steps else [])
    return found


def ledger(results, steps: dict[str, dict], *, dependency=(), full=()) -> list[dict]:
    return [record(r, steps.get(r.step_id), "full" if r.step_id in full
                   else "dependency" if r.step_id in dependency else "summary")
            for r in results]


def _shorten(observation: dict, limit: int) -> dict:
    shortened = dict(observation)
    for field, field_limit in (("result", limit), ("arguments", 200)):
        value = observation.get(field)
        if value is None:
            continue
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
        if len(text) > field_limit:
            shortened[field] = text[:field_limit] + f"... [{len(text) - field_limit} more characters]"
    return shortened


def compact_ledger(entries: list[dict], level: int) -> list[dict]:
    """Progressively shorten full assessment observations to fit a token budget.

    Level 0 leaves full observations untouched. Level 1 shortens observations a
    step did not cite while keeping its cited evidence intact. Level 2 shortens
    cited evidence to EVIDENCE and the rest to BRIEF. Level 3 shortens every
    observation to BRIEF. Level 4 keeps every observation ID (so the assessor can
    still cite it), cited evidence briefly, and every other observation as only
    its ID and tool name. Inputs are never modified.
    """
    if level <= 0:
        return entries
    compacted = []
    for original in entries:
        entry = dict(original)
        observations = entry.get("observations")
        if not isinstance(observations, list) or any(not isinstance(o, dict) for o in observations):
            compacted.append(entry)
            continue
        output = entry.get("output") or {}
        cited = set(output.get("evidence") or ())
        if level == 1:
            entry["observations"] = [
                observation if observation.get("id") in cited else _shorten(observation, BRIEF)
                for observation in observations
            ]
        elif level == 2:
            entry["observations"] = [
                _shorten(observation, EVIDENCE if observation.get("id") in cited else BRIEF)
                for observation in observations
            ]
        elif level == 3:
            entry["observations"] = [_shorten(observation, BRIEF) for observation in observations]
        else:
            entry["observations"] = [
                _shorten(observation, BRIEF) if observation.get("id") in cited
                else {"id": observation.get("id"), "tool": observation.get("tool")}
                for observation in observations
            ]
        compacted.append(entry)
    return compacted


def step_details(results: dict, step_id: str, observation_id: str | None = None, offset: int = 0) -> dict:
    """A bounded page of an earlier step's full observations."""
    from pydantic_ai import ModelRetry

    if step_id not in results:
        raise ModelRetry("Unknown step_id. Valid earlier steps: " + json.dumps(sorted(results)))
    observations = results[step_id]
    if observation_id is not None:
        observations = [o for o in observations if o.id == observation_id]
        if not observations:
            raise ModelRetry(f"Step {step_id} has no observation {observation_id}.")
    content = json.dumps([asdict(o) for o in observations], ensure_ascii=False, default=str)
    if not 0 <= offset <= len(content):
        raise ModelRetry("Offset exceeds the content length.")
    end = min(offset + 6000, len(content))
    return {"step_id": step_id, "content": content[offset:end],
            "next_offset": end if end < len(content) else None}
