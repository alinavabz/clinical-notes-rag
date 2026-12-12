| Chunk size | Hit rate@5 | Exact match | LLM-judge accuracy | Questions |
|---|---|---|---|---|
| 250 | 100% | 80% | 93% | 15 |
| 500 | 100% | 93% | 100% | 15 |

| Method | Diagnosis | Procedure | Medications (F1) | Body part | Overall |
|---|---|---|---|---|---|
| Rules + LLM | 80% | 50% | 70% | 60% | 65% |
| LLM only | 90% | 60% | 79% | 80% | 77% |
| spaCy baseline | 30% | 40% | 69% | 30% | 42% |

- LLM calls saved by rules: 5.0% (10 of 200 notes); fields filled by rules: 36.4%
- Entities redacted: 420; drug mentions surviving redaction: 58.3% before fix, 100.0% after; identifiers leaked: 1
