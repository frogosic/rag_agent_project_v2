# Held-out study report

This is a small local study on one corpus snapshot. The targets below are project gates, not industry standards. Development questions in `retrieval_eval.yaml` were used only as smoke tests. Held-out questions were written before scoring and were not used to retune retrieval or prompts.

## Setup

| Item | Value |
|---|---|
| Sample | 30 questions: 10 technical, 8 HR, 6 support, 6 unsupported |
| Answerable scored | 24 |
| Index build | `fb4396b045be8006` |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Answer model | Claude Haiku 5.5 (`claude-haiku-5-5`) |
| Retrieval for answers | dense, `top_k=5` |
| Hardware | Apple M2 Pro, Darwin arm64 |
| Grades | `data/eval/held_out_grades.yaml` |
| Retrieval baseline | `data/eval/baselines/held_out_retrieval.json` |

Warm retrieval latency is reported separately from answer time. Answer time includes retrieval plus generation.

## Targets

| Gate | Target | Result |
|---|---|---|
| Evidence in top 5 | at least 21/24 | 24/24 on the any-label Hit@5 check |
| Correct and sufficiently cited answers | at least 20/24 | 21/24 |
| Correct abstentions | at least 5/6 | 6/6 |
| Citations to passages that were not retrieved | 0 | 0 |

The Hit@5 gate passed, but that check is weaker than the answer check. Two support labels only required the ticket ID, so header chunks counted as hits.

## Retrieval

Dense remains the default. Hybrid modes did not improve held-out coverage enough to justify the extra latency.

| Mode | Hit@1 | Hit@5 | MRR@5 | All labels in top 5 | Median warm retrieval |
|---|---|---|---|---|---|
| dense | 18/24 | 24/24 | 0.8382 | 23/24 | 11.26 ms |
| lexical | 12/24 | 21/24 | 0.6472 | 20/24 | 0.51 ms |
| hybrid_rrf | 17/24 | 24/24 | 0.8229 | 23/24 | 25.33 ms |
| hybrid_rrf_rerank | 18/24 | 23/24 | 0.8403 | 23/24 | 51.24 ms |

Dense Hit@5 by category: technical 10/10, HR 8/8, support 6/6. Dense all-label coverage: technical 10/10, HR 7/8, support 6/6.

Unsupported questions still returned five passages. Retrieval hits are not abstentions.

## Answers

Manual review graded the answer text, not the API `status` field.

| Category | Correct and sufficiently cited |
|---|---|
| technical | 10/10 |
| HR | 7/8 |
| support | 4/6 |
| overall answerable | 21/24 |
| unsupported abstentions | 6/6 |

Median answer time on this run was 1475.73 ms.

## Misses

1. `held_hr_06_parental_vs_medical_tenure`. Dense retrieved the medical-leave eligibility passage at rank 2, but not the parental-leave six-month rule. The model reported the medical-leave requirement and refused to guess the parental rule. The comparison is incomplete.
2. `held_sup_02_sup_1156`. The query was the ticket ID. Dense returned SUP-1156 status, date, ID, and category chunks. The Redis eviction write-up was not in the top five. The model listed the headers and said the description was missing.
3. `held_sup_06_sup_1042_id_only`. Same header-only pattern. The model did not identify SUP-1042 as the password-reset login failure.

The two identifier lookups were scored as retrieval hits because the labels only required `text_contains` of the ticket ID.

## Limitations

- Ticket files are chunked into tiny header sections, so an exact ID lookup can fill top 5 with metadata and miss the incident body.
- Multi-passage Hit@5 can pass when only one of two required labels is present. `all_labels_at_5` is the stricter retrieval count.
- Abstention currently requires the exact sentence `I do not have enough retrieved context to answer this question reliably.` All 30 held-out answers were marked `answered`, including the six refusals.
- Citation checks reject passage numbers that were not retrieved. They do not prove that a cited passage actually supports the claim. That was judged by hand.
- Some held-out questions overlap development topics such as refresh and eligibility, even though the query strings differ.
- This is one run on one machine, one build, and one answer model.

## Decision

Keep dense retrieval as the default. Do not retune on these held-out questions. The three misses and the abstention-status limit should stay visible.
