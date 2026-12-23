"""Offline dispatch and workload bound for A0–A3 and B1–B2 on approved freezes."""
import argparse
import json
from collections import Counter
from pathlib import Path

import httpx2
from typesafe_sdk import TypeSafeError

from scripts.semantic_verification_alternatives import METHODS, build_request, evaluate as evaluate_b
from src.decision_architectures import ARCHITECTURES, evaluate as evaluate_a, prepared_plan
from src.extraction import prepare_fields
from src.field_rules import CONTRACT_VERSION
from src.schemas.extraction_schemas import ExtractionProposal
from src.cases.document_type import DocumentMessage
from src.schemas.document_schemas import field_root
from src.verification import VerificationError

from versions.v32.data_migration import rows
from versions.v32.verdict_binding import bind_request, candidate_digest, json_digest

ALL = (*ARCHITECTURES, *METHODS)
THRESHOLD = .8
SLICES = ("natural", "controlled", "clean")
PROFILES = ("native", "matched")


async def evaluate(method, messages, doc_type, proposal, fields, client, phase, *, profile="native"):
    if CONTRACT_VERSION != "3.2":
        raise ValueError("This study uses v3.2 field semantics")
    if method not in ALL or profile not in PROFILES:
        raise ValueError("Unknown architecture or context profile")
    if method == "A2" and profile == "matched":
        raise ValueError("A2 status questions must remain candidate-blind")
    args = method, messages, doc_type, proposal, fields, client, phase
    if method in ARCHITECTURES:
        return await evaluate_a(*args)
    return await evaluate_b(*args, match_context=profile == "matched")


class BoundDecision:
    """Capture the exact ordered payload at the verifier boundary before sending it."""

    def __init__(self, client, binding):
        self.client, self.binding = client, binding
        self.name = client.name
        self.calls = []

    async def ainvoke(self, state, questions, response_model):
        state_json = state.model_dump(mode="json")
        questions_json = questions.model_dump(mode="json")
        call = {"ordinal": len(self.calls) + 1, **self.binding,
                **bind_request(state_json, questions_json),
                "state": state_json, "questions": questions_json}
        self.calls.append(call)
        response = await self.client.ainvoke(state, questions, response_model)
        data = response.model_dump(mode="json")
        digest = json_digest(data)
        call.update(response=data, response_sha256=digest)
        return response


class ReplayDecision:
    name = "offline replay"

    def __init__(self, calls, binding):
        self.calls, self.binding = calls, binding
        self.index = 0

    async def ainvoke(self, state, questions, response_model):
        if self.index >= len(self.calls):
            raise VerificationError("Missing bound answer")
        call = self.calls[self.index]
        self.index += 1
        state_json, questions_json = state.model_dump(mode="json"), questions.model_dump(mode="json")
        expected = {"ordinal": self.index, **self.binding, **bind_request(state_json, questions_json)}
        if any(call.get(k) != v for k, v in expected.items()) or (
                bind_request(call["state"], call["questions"]) != bind_request(state_json, questions_json)):
            raise VerificationError("Candidate, state or questions do not match bound answer")
        if json_digest(call["response"]) != call["response_sha256"]:
            raise VerificationError("Stored answer was modified")
        return response_model.model_validate(call["response"])


def _binding(candidate_id, method, profile, messages, doc_type, proposal, fields):
    return {"candidate_id": candidate_id, "method": method, "context_profile": profile,
            "candidate_sha256": candidate_digest(messages, doc_type, proposal, fields)}


async def evaluate_bound(candidate_id, method, messages, doc_type, proposal, fields, client, phase, *, profile="native"):
    binding = _binding(candidate_id, method, profile, messages, doc_type, proposal, fields)
    capture = BoundDecision(client, binding)
    try:
        scores, raw = await evaluate(method, messages, doc_type, proposal, fields, capture, phase, profile=profile)
    except (VerificationError, TypeSafeError, httpx2.HTTPError, TimeoutError, ValueError) as error:
        # A bad batch does not create binary outcomes. Preserve completed calls for diagnosis.
        return {**binding, "status": "unavailable", "failure_code": type(error).__name__, "calls": capture.calls}
    return {**binding, "status": "complete", "scores": scores, "raw": raw, "calls": capture.calls}


async def replay_bound(record, candidate_id, method, messages, doc_type, proposal, fields, phase, *, profile="native"):
    binding = _binding(candidate_id, method, profile, messages, doc_type, proposal, fields)
    if any(record.get(k) != v for k, v in binding.items()) or record["status"] != "complete":
        raise VerificationError("Missing, unavailable or misbound verdict")
    client = ReplayDecision(record["calls"], binding)
    scores, _ = await evaluate(method, messages, doc_type, proposal, fields, client, phase, profile=profile)
    if client.index != len(client.calls) or scores != record["scores"]:
        raise VerificationError("Stored verdict does not match replayed stages")
    return scores


def to_root(scores):
    root = {}
    for path, value in scores.items():
        name = field_root(path)
        root[name] = max(root.get(name, 0), value)
    return root


def workload(path, *, profile="native"):
    """Plan a caller-supplied approved bundle. Scoring truth never enters request construction."""
    if CONTRACT_VERSION != "3.2":
        raise ValueError("Run architecture planning in the isolated v3.2 runtime")
    seen = set()
    if profile not in PROFILES:
        raise ValueError("Unknown context profile")
    methods = ALL if profile == "native" else tuple(m for m in ALL if m != "A2")
    counts = {s: {m: Counter() for m in methods} for s in SLICES}
    for row in rows(path):
        sample = row["slice"]
        key = sample, row["candidate_id"]
        if sample not in SLICES or key in seen:
            raise ValueError(f"Unknown or duplicate candidate: {key}")
        seen.add(key)
        for method, counter in counts[sample].items():
            counter["planned"] += 1
            if row.get("proposal") is None or row["document_type"] not in ("invoice_draft", "transfer_draft"):
                counter["unavailable"] += 1
                continue
            messages = [DocumentMessage.model_validate(m) for m in row["messages"]]
            proposal = ExtractionProposal.model_validate(row["proposal"])
            fields = prepare_fields(proposal, messages, row["document_type"])
            args = messages, row["document_type"], proposal, fields
            plan = (prepared_plan(method, *args) if method in ARCHITECTURES else {
                method: build_request(method, *args, match_context=profile == "matched")})
            counter["minimum_calls"] += 1
            counter["maximum_calls"] += len(plan)
            for state, questions in plan.values():
                counter["questions_upper"] += len(questions)
                size = len(json.dumps(state, ensure_ascii=False).encode())
                counter["input_reservation_estimate"] += sum(
                    2 * (size + len(json.dumps({key: q}, ensure_ascii=False).encode())) + 8192
                    for key, q in questions.items()
                )
    return {s: {m: dict(values) for m, values in by_method.items()} for s, by_method in counts.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument("--context-profile", choices=PROFILES, default="native")
    args = p.parse_args()
    print(json.dumps(workload(args.candidates, profile=args.context_profile), indent=2))
