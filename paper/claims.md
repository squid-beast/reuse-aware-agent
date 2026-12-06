# Claims

Every result number (this repo's own measurements) in the paper is listed here with the runs it comes from and the script (module and function) that computes it, in the order the paper shows them: the abstract's headline, the results table, R01's line and the Discussion. `make report` writes the table from `results/`; nobody types a number by hand.

<!-- claims:start -->

| claim | number | run_id | script |
| --- | --- | --- | --- |
| Abstract: mean reuse recall, baseline | 0.72 | baseline-v1 | eval.analysis.headline |
| Abstract: mean reuse recall, embedding list | 0.65 | embeddings-v1 | eval.analysis.headline |
| Abstract: near-duplicates, baseline | 0 | baseline-v1 | eval.analysis.headline |
| Abstract: near-duplicates, embedding list | 0 | embeddings-v1 | eval.analysis.headline |
| Abstract: resolved rate, baseline | 60.0% | baseline-v1 | eval.analysis.headline |
| Abstract: resolved rate, embedding list | 56.7% | embeddings-v1 | eval.analysis.headline |
| Abstract: extra input tokens per task, embedding list | 14,070 | embeddings-v1, baseline-v1 | eval.analysis.headline |
| Abstract: extra USD per task, embedding list | 0.0006 | embeddings-v1, baseline-v1 | eval.analysis.headline |
| Results table: Tasks | 30 | baseline-v1 | eval.report.results_table |
| Results table: Resolved % | 60.0 | baseline-v1 | eval.report.results_table |
| Results table: Reuse recall | 0.72 | baseline-v1 | eval.report.results_table |
| Results table: Strict recall | 0.68 | baseline-v1 | eval.report.results_table |
| Results table: Near-duplicates | 0 | baseline-v1 | eval.report.results_table |
| Results table: Steps | 9.1 | baseline-v1 | eval.report.results_table |
| Results table: Tokens in | 70,448 | baseline-v1 | eval.report.results_table |
| Results table: Tokens out | 3,921 | baseline-v1 | eval.report.results_table |
| Results table: Cost (USD) | 0.11 | baseline-v1 | eval.report.results_table |
| Results table: Latency p50 (ms) | 1375 | baseline-v1 | eval.report.results_table |
| Results table: Tasks | 30 | baseline-v2 | eval.report.results_table |
| Results table: Resolved % | 60.0 | baseline-v2 | eval.report.results_table |
| Results table: Reuse recall | 0.70 | baseline-v2 | eval.report.results_table |
| Results table: Strict recall | 0.59 | baseline-v2 | eval.report.results_table |
| Results table: Near-duplicates | 0 | baseline-v2 | eval.report.results_table |
| Results table: Steps | 9.6 | baseline-v2 | eval.report.results_table |
| Results table: Tokens in | 80,490 | baseline-v2 | eval.report.results_table |
| Results table: Tokens out | 4,533 | baseline-v2 | eval.report.results_table |
| Results table: Cost (USD) | 0.13 | baseline-v2 | eval.report.results_table |
| Results table: Latency p50 (ms) | 1401 | baseline-v2 | eval.report.results_table |
| Results table: Tasks | 30 | embeddings-v1 | eval.report.results_table |
| Results table: Resolved % | 56.7 | embeddings-v1 | eval.report.results_table |
| Results table: Reuse recall | 0.65 | embeddings-v1 | eval.report.results_table |
| Results table: Strict recall | 0.56 | embeddings-v1 | eval.report.results_table |
| Results table: Near-duplicates | 0 | embeddings-v1 | eval.report.results_table |
| Results table: Steps | 9.4 | embeddings-v1 | eval.report.results_table |
| Results table: Tokens in | 84,518 | embeddings-v1 | eval.report.results_table |
| Results table: Tokens out | 4,394 | embeddings-v1 | eval.report.results_table |
| Results table: Cost (USD) | 0.13 | embeddings-v1 | eval.report.results_table |
| Results table: Latency p50 (ms) | 1528 | embeddings-v1 | eval.report.results_table |
| Results table: Tasks | 30 | oracle-v1 | eval.report.results_table |
| Results table: Resolved % | 56.7 | oracle-v1 | eval.report.results_table |
| Results table: Reuse recall | 0.66 | oracle-v1 | eval.report.results_table |
| Results table: Strict recall | 0.56 | oracle-v1 | eval.report.results_table |
| Results table: Near-duplicates | 0 | oracle-v1 | eval.report.results_table |
| Results table: Steps | 9.4 | oracle-v1 | eval.report.results_table |
| Results table: Tokens in | 84,005 | oracle-v1 | eval.report.results_table |
| Results table: Tokens out | 4,459 | oracle-v1 | eval.report.results_table |
| Results table: Cost (USD) | 0.13 | oracle-v1 | eval.report.results_table |
| Results table: Latency p50 (ms) | 1188 | oracle-v1 | eval.report.results_table |
| Results table: Tasks | 10 | planted-v1 | eval.report.results_table |
| Results table: Resolved % | 60.0 | planted-v1 | eval.report.results_table |
| Results table: Reuse recall | 0.53 | planted-v1 | eval.report.results_table |
| Results table: Strict recall | 0.58 | planted-v1 | eval.report.results_table |
| Results table: Near-duplicates | 0 | planted-v1 | eval.report.results_table |
| Results table: Steps | 8.9 | planted-v1 | eval.report.results_table |
| Results table: Tokens in | 80,438 | planted-v1 | eval.report.results_table |
| Results table: Tokens out | 3,922 | planted-v1 | eval.report.results_table |
| Results table: Cost (USD) | 0.04 | planted-v1 | eval.report.results_table |
| Results table: Latency p50 (ms) | 1058 | planted-v1 | eval.report.results_table |
| Results table: Tasks | 30 | tfidf-v1 | eval.report.results_table |
| Results table: Resolved % | 66.7 | tfidf-v1 | eval.report.results_table |
| Results table: Reuse recall | 0.69 | tfidf-v1 | eval.report.results_table |
| Results table: Strict recall | 0.56 | tfidf-v1 | eval.report.results_table |
| Results table: Near-duplicates | 0 | tfidf-v1 | eval.report.results_table |
| Results table: Steps | 9.6 | tfidf-v1 | eval.report.results_table |
| Results table: Tokens in | 89,592 | tfidf-v1 | eval.report.results_table |
| Results table: Tokens out | 4,586 | tfidf-v1 | eval.report.results_table |
| Results table: Cost (USD) | 0.14 | tfidf-v1 | eval.report.results_table |
| Results table: Latency p50 (ms) | 1570 | tfidf-v1 | eval.report.results_table |
| Results, R01: resolved tasks, baseline | 4 | r01-baseline-1 | eval.analysis.spread_line |
| Results, R01: resolved tasks, baseline | 4 | r01-baseline-2 | eval.analysis.spread_line |
| Results, R01: resolved tasks, baseline | 2 | r01-baseline-3 | eval.analysis.spread_line |
| Results, R01: lowest mean reuse recall, baseline | 0.32 | r01-baseline-1, r01-baseline-2, r01-baseline-3 | eval.analysis.spread_line |
| Results, R01: highest mean reuse recall, baseline | 0.72 | r01-baseline-1, r01-baseline-2, r01-baseline-3 | eval.analysis.spread_line |
| Results, R01: resolved tasks, TF-IDF | 4 | r01-tfidf-1 | eval.analysis.spread_line |
| Results, R01: resolved tasks, TF-IDF | 3 | r01-tfidf-2 | eval.analysis.spread_line |
| Results, R01: resolved tasks, TF-IDF | 3 | r01-tfidf-3 | eval.analysis.spread_line |
| Results, R01: lowest mean reuse recall, TF-IDF | 0.60 | r01-tfidf-1, r01-tfidf-2, r01-tfidf-3 | eval.analysis.spread_line |
| Results, R01: highest mean reuse recall, TF-IDF | 0.68 | r01-tfidf-1, r01-tfidf-2, r01-tfidf-3 | eval.analysis.spread_line |
| Results, R01: resolved tasks, embeddings | 4 | r01-embeddings-1 | eval.analysis.spread_line |
| Results, R01: resolved tasks, embeddings | 4 | r01-embeddings-2 | eval.analysis.spread_line |
| Results, R01: resolved tasks, embeddings | 4 | r01-embeddings-3 | eval.analysis.spread_line |
| Results, R01: lowest mean reuse recall, embeddings | 0.72 | r01-embeddings-1, r01-embeddings-2, r01-embeddings-3 | eval.analysis.spread_line |
| Results, R01: highest mean reuse recall, embeddings | 0.72 | r01-embeddings-1, r01-embeddings-2, r01-embeddings-3 | eval.analysis.spread_line |
| Results: tasks whose reuse recall rose, embedding list | 1 | embeddings-v1, baseline-v1 | eval.analysis.tests_line |
| Results: tasks whose reuse recall fell, embedding list | 3 | embeddings-v1, baseline-v1 | eval.analysis.tests_line |
| Results: tasks whose reuse recall stayed, embedding list | 26 | embeddings-v1, baseline-v1 | eval.analysis.tests_line |
| Results: tasks with a reuse recall in both runs | 30 | embeddings-v1, baseline-v1 | eval.analysis.tests_line |
| Results: sign test p, embedding list | 0.625 | embeddings-v1, baseline-v1 | eval.analysis.tests_line |
| Results: tasks whose reuse recall changed, embedding list | 4 | embeddings-v1, baseline-v1 | eval.analysis.tests_line |
| Results: smallest sign test p possible | 0.125 | embeddings-v1, baseline-v1 | eval.analysis.tests_line |
| Results: tasks in the paired comparison | 30 | embeddings-v1, baseline-v1 | eval.analysis.tests_line |
| Results: tasks both runs resolved | 17 | embeddings-v1, baseline-v1 | eval.analysis.tests_line |
| Results: tasks only the baseline resolved | 1 | embeddings-v1, baseline-v1 | eval.analysis.tests_line |
| Results: tasks only the embedding run resolved | 0 | embeddings-v1, baseline-v1 | eval.analysis.tests_line |
| Results: tasks neither run resolved | 12 | embeddings-v1, baseline-v1 | eval.analysis.tests_line |
| Results: McNemar exact p, embedding list | 1.000 | embeddings-v1, baseline-v1 | eval.analysis.tests_line |
| Results: tasks with a reuse recall, baseline-v1 | 30 | baseline-v1 | eval.analysis.tests_line |
| Results: tasks with a reuse recall, tfidf-v1 | 30 | tfidf-v1 | eval.analysis.tests_line |
| Results: tasks with a reuse recall, embeddings-v1 | 30 | embeddings-v1 | eval.analysis.tests_line |
| Results: tasks with a reuse recall, planted-v1 | 10 | planted-v1 | eval.analysis.tests_line |
| Results: tasks with a reuse recall, oracle-v1 | 30 | oracle-v1 | eval.analysis.tests_line |
| Results: tasks with a reuse recall, baseline-v2 | 30 | baseline-v2 | eval.analysis.tests_line |
| Results: tasks both runs resolved, TF-IDF list | 18 | tfidf-v1, baseline-v1 | eval.analysis.tests_line |
| Results: tasks only the baseline resolved, TF-IDF list | 0 | tfidf-v1, baseline-v1 | eval.analysis.tests_line |
| Results: tasks only the TF-IDF run resolved | 2 | tfidf-v1, baseline-v1 | eval.analysis.tests_line |
| Results: tasks neither run resolved, TF-IDF list | 10 | tfidf-v1, baseline-v1 | eval.analysis.tests_line |
| Results: McNemar exact p, TF-IDF list | 0.500 | tfidf-v1, baseline-v1 | eval.analysis.tests_line |
| Discussion: golden functions the oracle list held | 53 | oracle-v1, baseline-v1 | eval.analysis.discussion |
| Discussion: of those, called by the oracle run | 33 | oracle-v1 | eval.analysis.discussion |
| Discussion: of those, called by the baseline | 35 | baseline-v1 | eval.analysis.discussion |
| Discussion: of those, missed by the baseline | 18 | baseline-v1 | eval.analysis.discussion |
| Discussion: of the missed, called by the oracle run | 2 | oracle-v1, baseline-v1 | eval.analysis.discussion |
| Discussion: tasks both baseline runs cover | 30 | baseline-v2, baseline-v1 | eval.analysis.discussion |
| Discussion: tasks whose resolved outcome changed, second baseline | 2 | baseline-v2, baseline-v1 | eval.analysis.discussion |
| Discussion: tasks whose reuse recall changed, second baseline | 4 | baseline-v2, baseline-v1 | eval.analysis.discussion |
| Discussion: tasks whose resolved outcome changed, embedding list | 1 | embeddings-v1, baseline-v1 | eval.analysis.discussion |
| Discussion: tasks whose reuse recall changed, embedding list | 4 | embeddings-v1, baseline-v1 | eval.analysis.discussion |
| Discussion: tasks whose resolved outcome changed, TF-IDF list | 2 | tfidf-v1, baseline-v1 | eval.analysis.discussion |
| Discussion: tasks whose reuse recall changed, TF-IDF list | 6 | tfidf-v1, baseline-v1 | eval.analysis.discussion |
| Discussion: tasks whose resolved outcome changed, oracle list | 3 | oracle-v1, baseline-v1 | eval.analysis.discussion |
| Discussion: tasks whose reuse recall changed, oracle list | 6 | oracle-v1, baseline-v1 | eval.analysis.discussion |

<!-- claims:end -->
