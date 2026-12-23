"""Mock Exam service — provider-chain JSON mode, mirroring the quiz service's shape.

Two LLM entry points, each a SINGLE bounded chain call (plus the shared JSON repair/re-sample):

  * ``generate_exam``            — build a mixed MCQ + short-answer paper from the selected PDFs' text.
  * ``generate_exam_from_topic`` — the same paper about a free topic (no documents).

Submitted papers are graded by ``backend.services.grading``. Every model payload is validated here; malformed
questions are dropped rather than raised on, and an exam with zero usable
questions is the router's 502.
"""
from backend.services import _gen

# Hard caps from the feature contract.
MAX_MCQ: int = 10
MAX_SHORT: int = 4
DEFAULT_MCQ: int = 6
DEFAULT_SHORT: int = 2
MCQ_OPTIONS: int = 4
_MAX_EXPECTED_POINTS: int = 6
_VALID_DIFFICULTIES: tuple[str, ...] = ("easy", "medium", "hard")

# Output (completion) caps — sized to the JSON we expect back, with headroom for reasoning models.
_GEN_TOKENS_PER_MCQ: int = 170
_GEN_TOKENS_PER_SHORT: int = 160
_GEN_MIN_OUTPUT: int = 2048
_GEN_MAX_OUTPUT: int = 5000

# Student answers are untrusted free text, sent to the grader in full (provider-aware trimming lives in llm_chain).
_MAX_QUESTION_CHARS: int = 1500
_MAX_VALIDATED: int = (MAX_MCQ + MAX_SHORT) * 2   # client-supplied papers are untrusted: bound them

_EXAM_SYSTEM = "You are an examiner writing a fair mock exam from course material."
_EXAM_TOPIC_SYSTEM = "You are an examiner writing a fair mock exam from your own subject knowledge."


def _level(difficulty: str | None) -> str:
    value = (difficulty or "").strip().lower()
    return value if value in _VALID_DIFFICULTIES else "medium"


class ExamError(Exception):
    """Raised when an exam cannot be generated or parsed from model output."""


# ---------------------------------------------------------------------------
# Question validation — shared by generation and (re-)validation before grading.
# ---------------------------------------------------------------------------
def _clean_topic(value: object) -> str:
    return value.strip()[:80] if isinstance(value, str) and value.strip() else "General"


def _normalise_mcq(raw: dict) -> dict | None:
    """Coerce a raw model/client item into a valid MCQ dict, or None."""
    question = raw.get("question")
    options = raw.get("options")
    answer = raw.get("answer_index")
    if not isinstance(question, str) or not question.strip():
        return None
    if not isinstance(options, list):
        return None
    opts = [o.strip()[:400] for o in options if isinstance(o, str) and o.strip()]
    if len(opts) != MCQ_OPTIONS:
        return None
    if isinstance(answer, bool):
        return None
    if isinstance(answer, str) and answer.strip().lstrip("-").isdigit():
        answer = int(answer.strip())
    if isinstance(answer, float) and answer.is_integer():
        answer = int(answer)
    if not isinstance(answer, int) or not 0 <= answer < MCQ_OPTIONS:
        return None
    return {
        "type": "mcq",
        "question": question.strip()[:_MAX_QUESTION_CHARS],
        "options": opts,
        "answer_index": answer,
        "topic": _clean_topic(raw.get("topic")),
    }


def _normalise_short(raw: dict) -> dict | None:
    """Coerce a raw model/client item into a valid short-answer dict, or None."""
    question = raw.get("question")
    points = raw.get("expected_points")
    if not isinstance(question, str) or not question.strip():
        return None
    if not isinstance(points, list):
        return None
    cleaned = [p.strip()[:400] for p in points if isinstance(p, str) and p.strip()]
    if not cleaned:
        return None
    return {
        "type": "short",
        "question": question.strip()[:_MAX_QUESTION_CHARS],
        "expected_points": cleaned[:_MAX_EXPECTED_POINTS],
        "topic": _clean_topic(raw.get("topic")),
    }


def validate_questions(items: object) -> list[dict]:
    """Validate a raw questions list; drop malformed items; ensure unique ids.

    A valid client-supplied id is preserved (grading keys answers by id);
    anything else gets a fresh sequential ``q<n>`` that never collides.
    """
    out: list[dict] = []
    seen: set[str] = set()
    for raw in (items[:_MAX_VALIDATED] if isinstance(items, list) else []):
        if not isinstance(raw, dict):
            continue
        kind = raw.get("type")
        if kind == "mcq":
            q = _normalise_mcq(raw)
        elif kind == "short":
            q = _normalise_short(raw)
        else:  # no/unknown type tag — accept whichever shape the item satisfies
            q = _normalise_mcq(raw) or _normalise_short(raw)
        if q is None:
            continue
        rid = raw.get("id")
        rid = rid.strip()[:40] if isinstance(rid, str) and rid.strip() else ""
        if not rid or rid in seen:
            n = len(out) + 1
            rid = f"q{n}"
            while rid in seen:
                n += 1
                rid = f"q{n}"
        seen.add(rid)
        q["id"] = rid
        out.append(q)
    return out


# ---------------------------------------------------------------------------
# Generation.
# ---------------------------------------------------------------------------
def _build_exam_prompt(content: str, num_mcq: int, num_short: int, difficulty: str = "medium") -> str:
    return (
        f"Create a mock exam from the study content below at a {difficulty} difficulty level: "
        f"exactly {num_mcq} multiple choice questions and exactly {num_short} short-answer questions.\n\n"
        "Content:\n"
        f"{content}\n\n"
        "Rules:\n"
        f"- Produce EXACTLY {num_mcq} MCQ and EXACTLY {num_short} short-answer questions — no more, no fewer.\n"
        f"- Calibrate the questions to a {difficulty} difficulty level.\n"
        "- Questions must test understanding of the content, not rote memorisation.\n"
        "- Tag every question with a short topic label drawn from the content.\n"
        "- Each MCQ has exactly 4 options and one correct option (answer_index 0-3).\n"
        "- Each short-answer question lists 2-4 expected_points a good answer covers.\n"
        "- Output ONLY one minified JSON object — no markdown fences, no commentary, nothing after the final brace.\n\n"
        "Return ONLY a JSON object with this exact structure:\n"
        "{\n"
        '  "questions": [\n'
        '    {"type": "mcq", "question": "...", "options": ["...", "...", "...", "..."],'
        ' "answer_index": 0, "topic": "..."},\n'
        '    {"type": "short", "question": "...", "expected_points": ["...", "..."],'
        ' "topic": "..."}\n'
        "  ]\n"
        "}"
    )


def _build_exam_topic_prompt(topic: str, num_mcq: int, num_short: int, difficulty: str = "medium") -> str:
    """Build an exam prompt for a free topic (no document — uses the model's own
    knowledge); the word JSON keeps provider JSON modes happy."""
    return (
        f'Create a mock exam about the topic: "{topic}" at a {difficulty} difficulty level — exactly '
        f"{num_mcq} multiple choice questions and exactly {num_short} short-answer questions.\n\n"
        "Rules:\n"
        f"- Produce EXACTLY {num_mcq} MCQ and EXACTLY {num_short} short-answer questions — no more, no fewer.\n"
        "- Questions must test understanding of the topic, not rote memorisation.\n"
        "- Tag every question with a short topic label (a sub-area of the topic).\n"
        "- Each MCQ has exactly 4 options and one correct option (answer_index 0-3).\n"
        "- Each short-answer question lists 2-4 expected_points a good answer covers.\n\n"
        "Return ONLY a JSON object with this exact structure:\n"
        "{\n"
        '  "questions": [\n'
        '    {"type": "mcq", "question": "...", "options": ["...", "...", "...", "..."],'
        ' "answer_index": 0, "topic": "..."},\n'
        '    {"type": "short", "question": "...", "expected_points": ["...", "..."],'
        ' "topic": "..."}\n'
        "  ]\n"
        "}"
    )


def _gen_output_tokens(num_mcq: int, num_short: int) -> int:
    budget = num_mcq * _GEN_TOKENS_PER_MCQ + num_short * _GEN_TOKENS_PER_SHORT + 512
    return max(_GEN_MIN_OUTPUT, min(_GEN_MAX_OUTPUT, budget))


def _shape_exam_output(data: object, mcq: int, short: int) -> dict:
    """Validate a raw model payload and cap each question type to what was asked."""
    raw = data.get("questions") if isinstance(data, dict) else data
    questions = validate_questions(raw)
    mcqs = [q for q in questions if q["type"] == "mcq"][:mcq]
    shorts = [q for q in questions if q["type"] == "short"][:short]
    return {"questions": mcqs + shorts}


def _counts(num_mcq: int, num_short: int) -> tuple[int, int]:
    mcq = max(0, min(MAX_MCQ, int(num_mcq)))
    short = max(0, min(MAX_SHORT, int(num_short)))
    if mcq + short == 0:
        raise ExamError("An exam needs at least one question.")
    return mcq, short


def _run_generation(system: str, prompt: str, mcq: int, short: int) -> dict:
    def shape(data: object) -> dict | None:
        out = _shape_exam_output(data, mcq, short)
        return out if out["questions"] else None

    shaped, res = _gen.generate_json(
        system, prompt, shape=shape,
        max_tokens=_gen_output_tokens(mcq, short), error_cls=ExamError, what="exam",
        temperature=0.4, effort="low")
    shaped["llm"] = _gen.public(res)
    return shaped


def generate_exam(content: str, num_mcq: int = DEFAULT_MCQ, num_short: int = DEFAULT_SHORT,
                  difficulty: str = "medium", model: str | None = None) -> dict:
    """Build the exam paper from document text in ONE bounded chain call.

    Returns ``{"questions": [...], "llm": {...}}`` with server-validated questions (each given a
    unique id). Malformed items are dropped, never raised on. ``model`` is ignored (the chain picks).
    """
    if not content or not content.strip():
        raise ExamError("No content was supplied to build an exam from.")
    mcq, short = _counts(num_mcq, num_short)
    snippet = content
    return _run_generation(_EXAM_SYSTEM, _build_exam_prompt(snippet, mcq, short, _level(difficulty)), mcq, short)


def generate_exam_from_topic(topic: str, num_mcq: int = DEFAULT_MCQ, num_short: int = DEFAULT_SHORT,
                             model: str | None = None, difficulty: str = "medium") -> dict:
    """Build an exam paper about a free topic, using the model's own knowledge (same shape as generate_exam)."""
    topic = _gen.clean_topic(topic)
    if not topic:
        raise ExamError("No topic was supplied to build an exam from.")
    mcq, short = _counts(num_mcq, num_short)
    return _run_generation(_EXAM_TOPIC_SYSTEM, _build_exam_topic_prompt(topic, mcq, short, _level(difficulty)),
                           mcq, short)
