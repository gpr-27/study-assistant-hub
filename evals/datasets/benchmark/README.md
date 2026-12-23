# RAG benchmark, version 1.0.0

120 questions over the bundled Mathematics (matrices, probability) and Operating System lecture PDFs.

| Split | File | Questions | Answerable | Easy / medium / hard | Use |
|---|---|---|---|---|---|
| Development | `development.json` | 40 | 32 | 11 / 19 / 10 | tune freely, read failures |
| Validation | `validation.json` | 20 | 16 | 5 / 10 / 5 | choose between candidate settings |
| Held out | `held_out.json` | 60 | 48 | 12 / 30 / 18 | report only |

Each subject has 60 questions: six in each of ten categories, split 2 / 1 / 3.

| Category | What it tests | Answerable |
|---|---|---|
| `single` | one fact | yes |
| `multi` | facts from more than one place | yes |
| `compare` | a difference between two things | yes |
| `followup` | needs `history` to be understood | yes |
| `ambiguous` | short or unclear wording, sometimes with several meanings | yes |
| `numeric` | a number or calculation | yes |
| `false_premise` | the question assumes something the notes contradict | yes, by correcting it |
| `multilingual` | Hindi or Telugu, in native script or romanized, mostly mixed with English | yes |
| `near_miss` | same field, but not in these notes | no |
| `out_of_scope` | a different field | no |

## Freeze rule

**`held_out.json` is never used for tuning.** Do not change prompts, thresholds, retrieval settings or code
because of a held-out question, and do not read its failures one by one while tuning. If that happens, say so next to
the score and write a new held-out set. Any edit to a split needs a new version and new hashes in `manifest.json`;
scores from different versions are not comparable.

## How the labels were made

- An AI assistant read the full text of both subjects, then wrote the questions, answers and gold pages.
  **No teacher or student has reviewed them**, and the questions are not real student messages.
- `evidence[i]` is a verbatim quote for `gold[i]`. It is a locator, not always the whole proof: the rest of the
  answer is nearby on the gold pages. Some quotes keep the broken spacing of the PDF text.
- `pages` are 1-based PDF pages, inclusive. The index joins short slides and records only the first page, so a range
  runs from that page to the page with the quote. Numbers printed on slides can differ from PDF page numbers.
- For unanswerable questions, `absent_terms` in the manifest lists words confirmed missing from the subject's text;
  slides with figures were also looked at.
- Worked numeric answers are recomputed in the test.
- Answers use the notes. These combine a textbook exercise that has no printed answer with the notes' own rules:
  `math-multi-3`, `math-numeric-5`, `math-numeric-6`. These apply a stated rule to new numbers or cases:
  `math-multi-4`, `math-followup-1`, `math-followup-4`, `os-numeric-1`, `os-numeric-4`, `os-numeric-5`, `os-numeric-6`.

## Limits

- Gold lists the main place for each fact, not every place that repeats it, so a hit rate can be slightly low.
- `ambiguous` answers list the likely meanings. Asking which one is meant should also be accepted.
- With 60 held-out questions, one question is 1.7 points, and a single category has only six. Report an interval.

`tests/test_benchmark_data.py` checks hashes, counts, quotes, missing terms, arithmetic and overlap between splits and
with the older sets. Word overlap cannot catch every paraphrase; the splits were also compared by reading.
