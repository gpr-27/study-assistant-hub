# 0001: Evaluation and tracing frameworks

Status: accepted, 2026-12-23. The Ragas check is `evals/ragas_check.py`, red teaming is `evals/safety.py` and tracing is
`backend/core/trace.py`. First Ragas result: docs/EVALUATION.md.

## Context

`evals/` is our own small package. Its weak point is that we wrote both the judge and the code that scores it.
We want an independent check of the faithfulness score, and a view on red teaming and tracing.

Constraints: Python 3.12, a small Vercel bundle, no paid services, student text should not go to new parties, and
free quotas. Groq's free plan allows 100 requests a day, 10 a minute and 8,000 tokens a minute for each chat model we
use [1].

Our judge calls a claim unsupported when the passages do not contain it, even if it is true. A cross-check is only
useful if it uses the same rule.

## Options

Versions and licences come from PyPI, npm and GitHub on 2026-12-23. "Tested" means run against a local stub server
with canned replies and all other network access blocked. No real model was called.

| Option | Version, licence | Python / weight | Account, data sent by default | Calls per faithfulness score | Fit |
|---|---|---|---|---|---|
| **Ragas** [2] | 0.4.4 (2026-11-14), Apache-2.0 | 3.9+; 92 packages, 429 MB | No account. Usage events on; `RAGAS_DO_NOT_TRACK=true` stops them (tested) | 2 (tested) | Same rule as our judge: a statement must be directly inferable from the context |
| DeepEval [3] | 4.3.7 (2026-12-01), Apache-2.0 | 3.10+; 81 packages, 131 MB | No account. PostHog events on; `DEEPEVAL_TELEMETRY_OPT_OUT=1` stops them (tested). Loads `.env` files unless `DEEPEVAL_DISABLE_DOTENV=1` | 4, or 3 without the reason (tested) | By default only contradictions lower the score. `penalize_ambiguous_claims=True` brings it close to our rule |
| Phoenix evals [4] | 5.1.2 (2026-12-18), Elastic-2.0 | 3.11+; 19 packages, 82 MB | No account; no outside connection seen (tested) | 1 (tested) | One faithful/unfaithful label per answer, no claim list |
| Phoenix server [4] | 23.2.0 (2026-12-19), Elastic-2.0 | 3.11+; 54 direct dependencies | Self-hosted. Web analytics on, no trace data [5] | n/a | Good local trace viewer, but another service to run |
| Promptfoo [6] | 0.128.0 (2026-12-13), MIT | Node 22.22+/24.15+/26+; 73 direct dependencies | No account to run evals. Telemetry on. Red-team attack generation uses Promptfoo's servers by default [7] | Not measured | Strongest red-team tool here. Without its servers some plugins do not run, and its docs warn of weaker attacks |
| MLflow [8] | 3.19.0 (2026-12-21), Apache-2.0 | 3.11+; 20 direct dependencies, including Flask, pandas and scikit-learn | Self-hosted. Telemetry on, opt-out available | Not measured | Built around experiment tracking, which we do not need |
| LangSmith [9] | SDK 0.18.2 (2026-12-21), MIT | 3.11+; 14 direct dependencies | Hosted service: needs an account and receives the traces. Free plan has 5,000 traces a month | n/a | Sends student text to a new party |
| OpenAI Evals [10] | 3.0.1.post1 (2024-05-01) | 3.9+; 43 direct dependencies | Expects an OpenAI key | n/a | Last PyPI release is over two years old. OpenAI's separate hosted Evals product closed on 2026-11-30, with Promptfoo named as the replacement [11] |
| OpenTelemetry GenAI conventions [12] / OpenInference [13] | v0.1.0 (2026-11-21) / 0.1.48, Apache-2.0 | Naming standards, not tools | Nothing is sent without an exporter | 0 | The OpenTelemetry inference conventions are still marked "Development" |

## Decision

1. **Add Ragas as an optional tool for the faithfulness cross-check only**, pinned in `requirements-eval.txt`. It uses
   the same rule as our judge and lists the claims it rejects. Its calls go through our own `llm_chain`, so there is no
   second key setup and no hidden retry.
2. **Use scikit-learn to check the arithmetic.** On 300 random cases our weighted kappa and micro precision, recall and
   F1 matched it to within 1e-15. This needs no model calls.
3. **Do not install a red-team framework now.** Write attack cases as a normal suite in `evals/`. Reconsider Promptfoo
   if we accept its hosted attack generator or have quota to generate attacks ourselves.
4. **Do not add a tracing framework now.** If we log model calls, use the OpenTelemetry `gen_ai.*` names so a viewer can
   be added later, and expect some names to change.

## Consequences

- Production requirements and CI do not change. Ragas needs its own environment.
- A full cross-check costs about 70 calls: 18 judge-calibration claims and 17 answers with claims to check, 2 calls each.
  Run it by hand after changing the judge, not on every push.
- Where possible, check each answer with a provider that did not write it. The saved live run does not fully do this:
  the judge was Gemini, and Gemini also wrote some of the answers.
- Agreement is evidence, not proof. The prompts and scoring differ, but the model may be the same and share its blind
  spots. Human labels are still the stronger check.
- Ragas has no "disclosed" label. It counts openly general knowledge as unsupported, so it will score those answers
  lower than our judge. Compare the rejected claims, not only the averages.
- Ragas had no stable release between 2026-01-13 and 2026-11-14. If it stalls or breaks, delete the adapter and
  `requirements-eval.txt`; nothing else depends on them.

## Sources

1. https://console.groq.com/docs/rate-limits
2. https://pypi.org/project/ragas/, https://github.com/vibrantlabsai/ragas
3. https://pypi.org/project/deepeval/, https://deepeval.com/docs/metrics-faithfulness, https://deepeval.com/docs/environment-variables
4. https://pypi.org/project/arize-phoenix-evals/, https://pypi.org/project/arize-phoenix/
5. https://arize.com/docs/phoenix/self-hosting/security/privacy
6. https://www.npmjs.com/package/promptfoo, https://github.com/promptfoo/promptfoo/blob/main/site/docs/configuration/telemetry.md
7. https://github.com/promptfoo/promptfoo/blob/main/site/docs/red-team/configuration.md, https://www.promptfoo.dev/docs/red-team/plugins/
8. https://pypi.org/project/mlflow/, https://mlflow.org/docs/latest/community/usage-tracking.html
9. https://pypi.org/project/langsmith/, https://www.langchain.com/pricing-langsmith
10. https://pypi.org/project/evals/, https://github.com/openai/evals
11. https://developers.openai.com/api/docs/deprecations
12. https://github.com/open-telemetry/semantic-conventions-genai
13. https://pypi.org/project/openinference-semantic-conventions/
