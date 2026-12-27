"""Bindings and positive Noul scoring for the isolated v3.2 runtime."""
import hashlib
import json

from src.verifier_scores import NOUL_SEMANTICS, error_probability


def json_digest(value):
    # Preserve object order, including question order and the order of Choice options.
    raw = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def candidate_digest(messages, doc_type, proposal, fields):
    return json_digest({
        "messages": [m.model_dump(mode="json") for m in messages],
        "document_type": doc_type, "proposal": proposal.model_dump(mode="json"),
        "prepared": fields.model_dump(mode="json"),
    })


def bind_request(state, questions):
    return {"state_sha256": json_digest(state), "questions_sha256": json_digest(questions)}


def positive_path_scores(questions, answers):
    if not questions or questions.keys() != answers.keys():
        raise ValueError("Incomplete question/answer set")
    scores = {}
    for key in questions:
        question = questions[key]
        path, sep, _ = key.partition("::")
        if not sep or question["type"] != "noul":
            raise ValueError("Expected a C-split Noul check")
        score = error_probability(answers[key]["noul"], NOUL_SEMANTICS)
        scores[path] = max(score, scores.get(path, 0.))
    return scores
