"""B1/B2 research payloads and an offline dev cost estimate."""
import json
from collections import Counter

from archive.scripts.history.run_decision_architectures import RATE, ROOT, datasets, units
from src.verification.architectures import choice_error, choice_state, joined_questions, prepared_plan, state_for
from src.verification.hybrid import JevTypedClient, checked_answers
from src.verification.checks import build_verification_questions
from src.verification.scores import error_probability

METHODS = ("B1", "B2")
ARCHIVE = ROOT / "experiments/jev-decision-architectures-20261205-r1/summary.json"

NLI = {
    "entailment": "The applicable dialogue evidence supports the entire field claim under its contract.",
    "contradiction": "At least one part of the claim is incompatible with applicable evidence, including established "
                     "required content omitted by a claim of completeness.",
    "insufficient_evidence": "The evidence does not establish the entire claim and does not establish an incompatibility.",
}
CLAIM_SCOPE = (
    "Judge only this field path under the supplied rules. Parent and sibling data are context. At a collection path "
    "judge which entries are represented. Evaluate the individual attributes at their own paths. "
    "Where a status exists, it makes a claim about the current evidence and must be interpreted together with the value. "
    "A justified null, invalid status or ambiguity can be correct. Retain the contract's distinction between these cases. "
    "The relevant evidence is the original dialogue. Use the candidate's citations and derivation to interpret its claim. "
    "Preserve the division between Python's mechanical validation and semantic verification."
)
DIRECTIONS = {
    "soundness": (
        "From candidate to dialogue: are all assertions made at this path, including any asserted root status, "
        "supported by the applicable dialogue under the rules? Consider fabricated, incompatible, stale or "
        "misattributed assertions. Do not penalize missing assertions in this direction. A null attribute asserts "
        "no positive value and alone cannot fail this check.",
        "All assertions made at this path are supported.",
        "At least one assertion made at this path lacks applicable support or conflicts with the evidence.",
    ),
    "completeness": (
        "From dialogue to candidate: does the candidate capture every current applicable fact or status distinction "
        "that this field must represent under the rules? Consider omissions even when a value or collection is already "
        "present. Do not penalize extra unsupported content merely for being extra. Do not require unavailable details "
        "or facts that belong to a different path.",
        "Every contract-required, currently supported part of this field is represented.",
        "At least one contract-required, currently supported part is missing or not represented.",
    ),
}


def semantic_contexts(document_type, proposal, fields):
    # Reuse schema paths, meanings, candidate data and contract rules without scanning the dialogue
    # for numeric cues, format candidates or literal-requisite inventories.
    questions = build_verification_questions(
        fields, proposal=proposal, document_type=document_type, architecture="c-split",
    ).model_dump(mode="json")
    for path, joined in joined_questions(questions, diagnostic=False).items():
        context = joined["instructions"]
        yield path, {
            "field": {k: v for k, v in context["field"].items() if k != "format_check"},
            "rules": context["rules"],
        }


def build_request(method, messages, document_type, proposal, fields):
    if method not in METHODS:
        raise ValueError(f"Unknown verification architecture: {method}")
    state = state_for(messages, document_type)
    questions = {}
    if method == "B1":
        state = choice_state(state, "Treat the current applicable dialogue as the premise and the supplied field as the claim.")
        for path, context in semantic_contexts(document_type, proposal, fields):
            instruction = (
                CLAIM_SCOPE + " Interpret the field as a complete claim for its contract. "
                "Select entailment if all required parts are supported. Select contradiction if a material conflict "
                "is established, even if other parts lack evidence. Otherwise select insufficient_evidence. "
                "An unsupported value alone does not establish a conflict. "
                + json.dumps(context, ensure_ascii=False)
            )
            questions[path] = {"type": "choice", "instructions": instruction, "criteria": NLI}
    else:
        for path, context in semantic_contexts(document_type, proposal, fields):
            for direction, (question, yes, no) in DIRECTIONS.items():
                questions[f"{path}::{direction}"] = {
                    "type": "noul",
                    "instructions": {"question": CLAIM_SCOPE + " " + question, **context},
                    "criteria": {"true": yes, "false": no},
                }
    return state, questions


async def evaluate(method, messages, document_type, proposal, fields, client, phase):
    state, questions = build_request(method, messages, document_type, proposal, fields)
    with phase(method):
        answers = checked_answers(questions, await JevTypedClient(client).evaluate(state, questions))
    if method == "B1":
        scores = {path: choice_error(answer, "entailment") for path, answer in answers.items()}
    else:
        scores = {}
        for key, answer in answers.items():
            path = key.split("::", 1)[0]
            scores[path] = max(scores.get(path, 0.), error_probability(answer["noul"]))
    return scores, {method: {"state": state, "questions": questions, "answers": answers}}


def estimate():
    """Scale observed same-candidate A3 Choice and A1 Noul usage without calling any API."""
    bundles, _ = datasets()
    history = json.loads(ARCHIVE.read_text(encoding="utf-8"))["1"]
    anchor = {"B1": "A3", "B2": "A1"}
    result = {}
    for sample, (candidates, _, _) in bundles.items():
        sizes, counts = Counter(), Counter()
        for job, dt, proposal, fields in candidates:
            args = job.case.messages, dt, proposal, fields
            for method in set(anchor.values()):
                (state, questions), = prepared_plan(method, *args).values()
                sizes[method] += units(state, questions)
            for method in METHODS:
                state, questions = build_request(method, *args)
                sizes[method] += units(state, questions)
                counts[method] += len(questions)
        result[sample] = {}
        for method, baseline in anchor.items():
            observed = history[sample][baseline]["usage"]
            tokens = round(observed["input_tokens"] * sizes[method] / sizes[baseline])
            result[sample][method] = {
                "requests": len(candidates), "questions": counts[method],
                "input_tokens_estimate": tokens, "estimated_usd": float(tokens * RATE),
                "usd_at_anchor_tokens_per_question": float(
                    round(observed["input_tokens"] * counts[method] / observed["questions"]) * RATE),
                "anchor": baseline,
            }
    return result


if __name__ == "__main__":
    print(json.dumps(estimate(), indent=2))
