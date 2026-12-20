# 5-minute system demo script

## 0:00–0:30 — Task
Explain that Sub-track 1a is temporal retrieval: retrieve documents that are both topically relevant and aligned with the query's time constraints. State that evaluation is performed on the 13 domains.

## 0:30–1:15 — Data and reproducibility
Show the notebook configuration. Point out the dataset version, fixed random seed, domain selection, and the distinction between the smoke test and the full 13-domain run.

## 1:15–2:00 — Retrieval components
Show the BM25s lexical path and the fine-tuned MiniLM bi-encoder. Explain that they retrieve candidates independently.

## 2:00–2:45 — Hybrid and temporal reranking
Show the RRF fusion step, then the explicit-year temporal feature. Be clear that this is a lightweight heuristic, not a full temporal reasoner.

## 2:45–4:00 — Evaluation
Open the actual generated macro metrics, per-domain metrics, and ablation CSVs. Compare BM25s, dense, RRF, and RRF+temporal using the official scorer. If the organizer baseline ran, show its status and result separately. Never display placeholder values as measured results.

## 4:00–5:00 — Error analysis and limitations
Open low-scoring queries and show one topical mismatch and one temporal mismatch. Explain one limitation and a concrete next improvement.

**Demo rule:** Use the completed run archive. If the full run or official baseline failed, state that plainly rather than presenting an unverified result.
