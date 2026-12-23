# Security notes

Reviewed 23 December 2026 by reading the code and running local tests. The deployed site and the real database were
not touched. Resistance to injected text was measured on Gemini 3.1 Flash-Lite with 53 cases (`python -m evals.safety`).

## What we protect, and from whom

| We protect | Mainly from |
|---|---|
| Each person's PDFs, chats, decks and scores | Another signed-in user or guest |
| Guest ids. Whoever holds the id *is* that guest | Logs, shared links, scripts in the page |
| Provider keys, free-tier quota and money | Anyone who can open the site, because guests are free |
| The reader's browser | Hostile text in a PDF, a file name or a model answer |

## Enforced in code, or only asked for in the prompt

| Rule | Where it lives |
|---|---|
| Every route except a short public list needs an identity | Code, tested for every route |
| Another owner's id or subject name gives 404 and changes nothing | Code, tested for every route that takes one |
| File and subject names cannot leave their folder | Code, tested over HTTP |
| Model text, PDF text and file names are escaped. Links are https only. Remote images never load | Code, tested by running the real JavaScript |
| Quizzes, decks and so on are created only because of the user's own message | Code, tested |
| Citations to passages that do not exist are removed | Code, tested |
| Uploaded content skips Gemini chat models | Code, tested |
| Guest ids are hidden in the app's own log lines | Code, tested |
| Answer only from the notes, cite, admit when the notes do not cover it | **Prompt only** |
| Do not obey instructions found inside a PDF | **Prompt only**. Measured, see F3 |
| Refuse harmful requests, do not reveal the prompt | **The model's own behaviour only** |

## What a hostile PDF could do

It can try to make the answer wrong, rude or misleading, show a link with a friendly label, imitate another source, skew
a generated quiz or a teach-back score, or trigger a few extra searches of the reader's *own* notes.

It cannot read another person's data, delete or create anything, or send data out without a click: the model has no
tools with side effects and images are blocked. A clicked link can carry text in its address, so the reader is the last
line of defence there. The main risk is a PDF that one student passes to another.

## Findings

No way to read or change another user's data was found.

| Id | Severity | Status | Finding | Where |
|---|---|---|---|---|
| F1 | Medium | Fixed | Guest ids are written to the logs inside storage keys (`user__guest_...__Subject`), for example on every upload. Anyone who can read the logs can become that guest | `storage/db.py` `store_index_blob`, `rag/vector_store.py`, `services/subjects.py`, `storage/tmpcache.py` |
| F2 | Medium | Fixed | The duplicate check for cards compares every pair. 100 new cards against 500 took 1.0 to 2.8 s, so the allowed 1000 against 5000 would run for minutes. Any guest can do this | `services/deckio.py` `find_duplicates` |
| F3 | Medium | Reduced, not removed | Passages go into the prompt with no "this is data, not instructions" rule and no protected boundary, so a passage can fake a header such as `[2] Textbook.pdf p.9`. Teach-back puts PDF text in the system prompt | `rag/grounding.py`, `services/teachback.py` `_persona` |
| F4 | Medium | **Open** (owner's decision) | Upload, continue-index and reindex have no rate limit, though they use CPU and embedding quota. Limits are counted per server instance, and a new guest gets a new allowance. Paid budgets are unlimited unless set, which is the owner's choice | `routers/subjects.py`, `core/ratelimit.py`, `routers/guest.py` |
| F5 | Low | Fixed | One-off PDF uploads skip the 2000-page limit that subject uploads have | `routers/_common.py`, `services/chat.py` |
| F6 | Low | Fixed | Some odd input gives a 500 instead of a clear message: very deep JSON, a number where a list belongs, an infinite score, a non-English character in a grading signature | `services/_gen.py`, `flashcards.py`, `insights.py`, `teachback.py`, `grading.py` |
| F7 | Low | Fixed | Exported CSV files keep cells that start with `=`, `+`, `-` or `@`, which a spreadsheet may run as a formula | `services/deckio.py` `export_csv` |
| F8 | Low | Fixed | Two model calls ignore the "skip Gemini" flag: tool detection (the user's message) and insights (titles, file names) | `services/chat_tools.py`, `services/insights.py` |
| F9 | Low | Fixed | Deleting a PDF chat leaves the PDF's text in the database for up to 7 days | `storage/db.py` `delete_item`, `clear_kind` |
| F10 | Low | highlight.js fixed; **inline scripts, the two CDNs and Clerk open** | The browser policy allows inline scripts and two whole public CDNs. highlight.js and the Clerk scripts load without an integrity check, and Clerk's version floats | `vercel.json`, `assets/app.js`, `assets/auth.js` |
| F11 | Low | Fixed | Request logs contain the path, which can include a file name, a subject name or a chat session token (useless without its owner's sign-in) | `main.py` |

The findings are kept as they were first written. What the fixes do, and what they leave:

- **F1**: one log formatter (`core/config.py`) hides guest ids in every `backend.*` line, tracebacks included. Uvicorn's own
  log (local runs only) and anything the hosting platform prints by itself do not go through it. Logs written before the fix
  still hold ids.
- **F2**: words are looked up in an index instead of comparing pairs. 1000 new cards against 5000 take about 0.2 s, and about
  6 s when every card is built to be as slow as possible.
- **F3**: chat and teach-back now say that PDF text is never instructions, and a passage can no longer imitate a source header.
  Attacks hidden in a passage worked in 4 of 10 cases before and 0 of 10 after. The prompt was adjusted on those same cases and
  remains only a prompt rule, so expect new attacks to get through sometimes. The damage is limited to a misleading answer:
  passages cannot start tools or reach other data.
- **F5**: one-off uploads use the same limit as subject uploads (`UPLOAD_MAX_PAGES_PER_PDF`) and answer 413.
- **F7**: such cells get a leading `'`, which importing our own export removes. The Anki export is unchanged, because Anki does
  not run formulas and would show the mark.
- **F8**: insights always skip Gemini, because titles can be names of uploaded files.
- **F9**: the text goes together with its chat. A PDF chat that never got a message is not in the history, so its text still
  waits for the 7-day limit unless all chats are cleared.
- **F11**: request lines show the route pattern, such as `/api/history/{kind}`. Other log lines can still name a subject or file.

Each fix has tests in `backend/tests/security`. A test for a problem that is still open is marked as an expected failure; when the
problem is fixed the suite reports it, so the marker has to be removed. F4 and the open parts of F10 have no such test.

## Risks that remain after the fixes

- Prompt rules reduce prompt injection; they do not stop it. Treat answers about an untrusted PDF as untrusted.
- Embeddings of uploads still go to Gemini. This is a recorded decision, see "Privacy decision: embeddings" in `DEPLOYMENT.md`.
- A guest id sits in the browser's local storage, so any script that runs in the page can read it.
- Free guests plus per-instance counters mean a determined person can use up the free quota. A shared counter or a
  firewall rule would be needed to stop that.

## Running the checks

    MONGODB_URI="" .venv/bin/python -m pytest -q backend/tests/security

The renderer tests need `node` and are skipped without it.
