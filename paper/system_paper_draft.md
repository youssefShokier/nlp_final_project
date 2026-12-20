# RETECO SemEval-2027: A Hybrid Dense–Lexical Retrieval System with Lightweight Temporal Reranking for Sub-track 1a

**Youssef, Rojeh, Tarek, Ahmed**  
[Department / University / Course affiliation]  
[Contact email]

> **Manuscript status:** The technical narrative and team roles are prepared. Insert the verified experiment outputs, full author names/affiliations, and final submission details before submission.

## Abstract

Temporal information needs require retrieval systems to identify evidence that is both topically relevant and aligned with the time constraints expressed in a query. This paper describes our system for RETECO SemEval-2027 Track 1, Sub-track 1a (Temporal Retrieval). We investigate a hybrid retrieval pipeline combining lexical matching, a fine-tuned dense bi-encoder, reciprocal-rank fusion (RRF), and a lightweight temporal reranking feature based on explicit year expressions. We use the official RETECO training and development data across the 13 Track 1 domains. The lexical component is implemented with BM25s, while the dense component initializes from `sentence-transformers/all-MiniLM-L6-v2` and is fine-tuned on query–relevant-document pairs with an in-batch contrastive objective. The fused candidate ranking is optionally adjusted using temporal constraints detected in the query and years extracted from candidate documents. We evaluate with the organizers' scorer, using macro-averaged nDCG@10 as the primary metric and temporal diagnostic measures for analysis. **[TO COMPLETE: Insert the actual macro development scores, official-baseline comparison, and the principal finding after running the complete 13-domain experiment.]** We also report controlled ablations and qualitative error analysis to identify when lexical, semantic, and temporal signals help or fail.

**Keywords:** temporal information retrieval, dense retrieval, BM25, reciprocal-rank fusion, temporal reranking, RETECO, SemEval-2027.

## 1 Introduction

Search requests often contain temporal requirements that cannot be satisfied by topical similarity alone. A document may discuss the correct entity or event but describe the wrong period, an outdated version, or only one part of a multi-period information need. This challenge is important for evidence-based question answering and retrieval-augmented generation, where retrieved passages must support claims within the temporal scope of the question.

RETECO (Reasoning-Oriented Retrieval) studies retrieval under temporal grounding and reasoning-intensive conversational conditions. We focus on Track 1, Sub-track 1a, where a system receives a temporally grounded query and a domain-specific corpus and must return a ranked list of relevant documents. The official ranking measure is nDCG@10, macro-averaged across the evaluated domains. The task additionally reports temporal diagnostics, including temporal precision, temporal relevance, temporal coverage, and nDCG on queries with full temporal coverage [1].

Our system tests a practical hypothesis: combining lexical retrieval with semantic dense retrieval can improve candidate recall, while a transparent temporal feature may help promote documents whose explicit years agree with query-side temporal expressions. We compare four variants: (i) BM25s, (ii) a fine-tuned dense bi-encoder, (iii) reciprocal-rank fusion of the first two systems, and (iv) the hybrid ranking followed by temporal reranking. The goal is not to assume that the heuristic is beneficial, but to measure its effect under the official scorer and inspect its failure cases.

Our contributions are: (1) a reproducible multi-domain retrieval pipeline for RETECO Sub-track 1a; (2) a controlled comparison of lexical, dense, and hybrid retrieval; (3) an interpretable temporal reranking ablation; and (4) quantitative and qualitative analysis of retrieval errors. The empirical ranking of the four variants and any improvement over the organizers’ reference baseline are reported only after the full development run has been verified.

## 2 Task and Dataset

### 2.1 Task definition

For each query q and domain corpus D, the system produces an ordered list of documents. A document is relevant only when it satisfies the topical information need and the temporal alignment required by the query. The system is evaluated on the organizers' query-level judgments. We address only Sub-track 1a; we do not generate step-wise rankings for Sub-track 1b or conversational retrieval outputs for Track 2.

### 2.2 Data

We use the public RETECO Hugging Face release, `DataScience-UIBK/RETECO-SemEval2027`, and the Track 1 temporal data files. Track 1 covers 13 domains: bitcoin, cardano, economics, genealogy, history, hsm, iota, law, monero, politics, quant, travel, and workplace. The release provides query examples, qrels, and a domain corpus shared between train and development queries [1,2].

The notebook downloads the official files and checks JSONL parsing, identifier consistency, empty text, document/query counts, and relevance-judgment availability. Preprocessing is deliberately conservative: whitespace is normalized, but punctuation, years, dates, numbers, and version strings are retained because they may encode temporal meaning. Query and document identifiers are preserved without remapping.

**[TO COMPLETE: Insert the actual number of train/dev queries and documents per domain from the generated dataset-statistics table. Include any observed missing/duplicate records and how they were handled.]**

### 2.3 Data separation

Training uses only training queries and their positive qrels. The development split is held out for model selection and evaluation. The public development set is not the hidden SemEval evaluation set. We do not inspect, infer, or reconstruct hidden test labels. The full domain corpus is searched for both train and development queries, following the task's data organization.

## 3 System Description

### 3.1 Lexical retrieval: BM25s

The lexical baseline indexes the domain corpus and retrieves candidates using BM25 through the `bm25s` implementation. Text is whitespace-normalized while temporal tokens are preserved. This is a local BM25 baseline and is not represented as the organizers' Lucene/Pyserini reference implementation. The organizers' reference baseline is run separately when its Java/Pyserini environment is available.

### 3.2 Dense bi-encoder

The semantic retriever initializes from `sentence-transformers/all-MiniLM-L6-v2`. A shared encoder maps queries and documents into a common vector space. Training examples are constructed from training queries and documents with positive relevance judgments. Where a query has multiple positive documents, one positive is sampled for the training pair. Query identifiers are partitioned into training and validation groups when the sample count permits, preventing the same query from appearing in both groups.

For a mini-batch of B matched query–document pairs, the bi-encoder maps each query q_i and its paired relevant document p_i into L2-normalized embedding vectors. Let Q and P denote the matrices containing the query and document embeddings, respectively. Because the embeddings are normalized, their dot product is equivalent to cosine similarity. We compute the batch similarity matrix as S = QP^T, then divide each score by the temperature parameter τ to control the sharpness of the resulting probability distribution. For query q_i, the diagonal entry S_ii is the score of its paired relevant document p_i and is used as the positive target; the remaining entries S_ij (j ≠ i) correspond to the other documents in the same mini-batch and are treated as in-batch negatives. The model is optimized with the following cross-entropy objective:

\[
L=-\frac{1}{B}\sum_{i=1}^{B}\log\frac{\exp(s(q_i,p_i)/\tau)}{\sum_{j=1}^{B}\exp(s(q_i,p_j)/\tau)},
\]

where s is cosine similarity and the implementation uses a fixed logit scale corresponding to the chosen temperature. We optimize with AdamW, gradient clipping, and weight decay. Training and validation losses are monitored; the best validation checkpoint is retained and early stopping is applied when a validation split is available. For very small smoke-test subsets, validation may be unavailable; such runs are debugging runs and are not used as final experimental evidence.

### 3.3 Hybrid retrieval with reciprocal-rank fusion

The lexical and dense systems independently return ranked candidate lists. We combine them with reciprocal-rank fusion:

\[
\mathrm{RRF}(d)=\sum_{r\in\{\mathrm{BM25},\mathrm{Dense}\}}\frac{1}{k_0+\mathrm{rank}_r(d)},
\]

where k0 is the fusion constant. RRF combines rank positions rather than raw scores, avoiding the need to calibrate the score scales of the two retrieval models.

### 3.4 Temporal feature reranking

The final variant applies a lightweight, interpretable temporal heuristic to the fused candidate set. The query parser detects explicit year expressions and a limited set of operators, including before, after, since, until, during, and between. Candidate documents are scanned for four-digit years. A binary or fractional compatibility feature is added to the base ranking score with a configurable weight.

This component has important limitations. It primarily recognizes explicit years and a small set of English temporal operators; it does not fully resolve relative dates, implicit time references, intervals expressed in other formats, event chronology, or document-level validity periods. A year mention may also be incidental rather than temporally relevant. Therefore, this method is treated as an ablation and diagnostic feature, not as a comprehensive temporal reasoning solution.

## 4 Experimental Setup

### 4.1 Systems and ablations

We compare four variants under identical query sets, corpus versions, and scoring procedures:

| ID | System | Change relative to previous variant |
|---|---|---|
| A | BM25s | Lexical baseline |
| B | Fine-tuned dense bi-encoder | Semantic retrieval model |
| C | BM25s + dense (RRF) | Adds rank fusion |
| D | RRF + temporal reranking | Adds explicit temporal feature |

The organizers' Lucene/Pyserini BM25 is reported as a separate reference baseline when it runs successfully. It must not be conflated with BM25s.

### 4.2 Implementation details

The notebook records the random seed, dataset repository and revision, encoder checkpoint, maximum sequence length, optimizer, learning rate, weight decay, batch size, epoch limit, early-stopping patience, candidate depth, RRF constant, temporal feature weight, runtime device, and package environment. **[TO COMPLETE: Verify and report the final values from `experiment_config.json` and `environment.txt`, not merely the notebook defaults.]**

### 4.3 Metrics

The primary metric is official nDCG@10, macro-averaged over the 13 Track 1 domains. We also report the organizers' temporal diagnostic metrics when supported by the scorer: Temporal Precision@10, Temporal Relevance@10, Temporal Coverage@10, and NDCG|FC@10. We report per-domain values as well as the macro average. Diagnostic measures are interpreted separately and are not substituted for the official ranking metric [1].

### 4.4 Reproducibility protocol

The full experiment is run with `RUN_SCOPE="all"` and no corpus cap. The `smoke` configuration is used only to check that downloading, parsing, training, indexing, retrieval, and scoring work end-to-end on a small domain subset. Final development runs use fixed seeds and save TREC-format rankings, metrics, training history, configuration, and environment information. Where practical, additional seeds are run and summarized with mean and standard deviation.

## 5 Results

**This section must be populated from the actual Kaggle output archive. Do not submit the paper with placeholders.**

### 5.1 Main development results

| System | Macro nDCG@10 | Temporal Precision@10 | Temporal Relevance@10 | Temporal Coverage@10 | NDCG\|FC@10 |
|---|---:|---:|---:|---:|---:|
| BM25s | [TO COMPLETE] | [TO COMPLETE] | [TO COMPLETE] | [TO COMPLETE] | [TO COMPLETE] |
| Dense fine-tuned | [TO COMPLETE] | [TO COMPLETE] | [TO COMPLETE] | [TO COMPLETE] | [TO COMPLETE] |
| Hybrid RRF | [TO COMPLETE] | [TO COMPLETE] | [TO COMPLETE] | [TO COMPLETE] | [TO COMPLETE] |
| Hybrid + temporal | [TO COMPLETE] | [TO COMPLETE] | [TO COMPLETE] | [TO COMPLETE] | [TO COMPLETE] |
| Official Lucene BM25 | [TO COMPLETE / NOT AVAILABLE] | — | — | — | — |

**[TO COMPLETE: Explain which system is best, the absolute and relative improvement over the official reference baseline, and whether the improvement is consistent across domains. If the official baseline did not run, state this limitation and do not claim a baseline win.]**

### 5.2 Per-domain results

**[TO COMPLETE: Insert a 13-domain table from the generated per-domain metrics CSV. Discuss domains where the hybrid system helps and domains where it hurts.]**

### 5.3 Ablation analysis

**[TO COMPLETE: Use the actual ablation summary to quantify the effect of dense retrieval, RRF fusion, and temporal reranking. Avoid attributing an improvement to a component unless the comparison changes only that component.]**

## 6 Error Analysis and Discussion

The pipeline exports low-scoring development queries, their rankings, and selected gold/retrieved document previews. We recommend categorizing a manually inspected sample into: (i) topical mismatch, where the retrieved document concerns the wrong subject; (ii) temporal mismatch, where the subject is correct but the time scope is wrong; (iii) incomplete temporal coverage, where only some required periods are represented; (iv) ranking failure, where relevant documents are retrieved but placed below rank 10; and (v) annotation or corpus limitations.

**[TO COMPLETE: Report the number of inspected queries in each category, give at least two concrete query-level examples with anonymized/document IDs and short evidence excerpts, and explain how the failure patterns differ among BM25s, dense retrieval, RRF, and temporal reranking.]**

A key question is whether the temporal feature improves the official metric or merely changes rankings based on superficial year overlap. If a document mentions a year incidentally, the heuristic may promote it despite lacking the correct temporal scope. Conversely, relevant documents may express time through dates, named eras, version numbers, or implicit chronology and receive no temporal boost. These cases should be explicitly checked in the qualitative analysis.

## 7 Limitations, Ethics, and Responsible Use

Our temporal reranker is intentionally lightweight and rule-based. It recognizes only a restricted set of explicit year patterns and temporal operators, and it may not generalize to all temporal expressions or domain-specific conventions. In-batch negatives may include unjudged relevant documents, and training data may be sparse or uneven across domains. The dense model's performance also depends on corpus truncation, encoder capacity, and training sample diversity. The public development set is not a substitute for the hidden evaluation set.

We use the organizer-provided corpus and judgments for the stated task. We do not augment official retrieval with external document collections or attempt to infer hidden judgments. Dataset and benchmark attribution and licensing notices must be retained. All external models, libraries, and code are disclosed. AI assistance was used to scaffold/debug code and draft documentation; the authors remain responsible for validating every implementation detail, result, citation, and claim. **[TO COMPLETE: Confirm the exact AI-use disclosure required by the course and the task organizers.]**

## 8 Conclusion and Future Work

We presented a reproducible hybrid retrieval pipeline for RETECO SemEval-2027 Track 1, Sub-track 1a. The system compares lexical BM25s, a fine-tuned dense bi-encoder, RRF fusion, and a temporal-year reranking feature using the official scorer. The final conclusion must be based on the full 13-domain development results and a separate official baseline comparison. Future work includes richer temporal expression normalization, interval-aware representations, temporal cross-encoders, hard-negative mining, and more robust multi-seed evaluation.

**[TO COMPLETE: Replace this paragraph with the actual empirical conclusion and the official hidden-test/leaderboard outcome when available.]**

## References

[1] Abdelrahman Abdallah, Mohammed Ali, Muhammad Abdul-Mageed, Kevin Duh, and Adam Jatowt. 2026. *RETECO: A SemEval-2027 Shared Task on Reasoning-Oriented Retrieval*. Task proposal and official task resources. https://datascienceuibk.github.io/RETECO/

[2] Abdelrahman Abdallah, Mohammed Ali, Muhammad Abdul-Mageed, and Adam Jatowt. 2026. *TEMPO: A Realistic Multi-Domain Benchmark for Temporal Reasoning-Intensive Retrieval*. Proceedings of EMNLP 2026. https://aclanthology.org/2026.emnlp-main.291/

[3] Nils Reimers and Iryna Gurevych. 2019. Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. In *Proceedings of EMNLP-IJCNLP 2019*.

[4] Stephen Robertson and Hugo Zaragoza. 2009. The Probabilistic Relevance Framework: BM25 and Beyond. *Foundations and Trends in Information Retrieval*, 3(4):333–389.

[5] Gordon V. Cormack, Charles L. A. Clarke, and Stefan Büttcher. 2009. Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods. In *Proceedings of SIGIR 2009*.

[6] Jeff Johnson, Matthijs Douze, and Hervé Jégou. 2019. Billion-scale similarity search with GPUs. *IEEE Transactions on Big Data*.

[7] RETECO organizers. 2026. *RETECO SemEval-2027 Dataset, version 1.1*. Hugging Face dataset repository. https://huggingface.co/datasets/DataScience-UIBK/RETECO-SemEval2027


## Appendix A: Individual Contributions

The following allocation assigns each author a substantive role in system development and experimental optimization. The team should adjust this statement if the actual work allocation differs.

- **Youssef:** Dense bi-encoder implementation and fine-tuning; hyperparameter experiments covering learning rate, batch size, and negative-sampling behavior; checkpoint selection and training diagnostics.
- **Rojeh:** BM25 lexical retrieval implementation; corpus indexing and preprocessing; retrieval-depth and tokenization experiments; execution and validation of the lexical baseline.
- **Tarek:** Hybrid retrieval and Reciprocal Rank Fusion implementation; temporal feature extraction and reranking; controlled experiments isolating fusion and temporal-reranking effects.
- **Ahmed:** Evaluation pipeline integration across all 13 domains; official-metric computation and run-format validation; ablation orchestration, per-domain error analysis, and reproducibility checks.

All four authors contribute to experimental design and interpretation through joint review of the comparative results.
