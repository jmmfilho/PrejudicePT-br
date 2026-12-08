# Analysis for the ICEIS 2027 paper

Scripts and results behind the statistical analysis, the error analysis and the
time-versus-F1 figure of the paper *Automatic Detection of Prejudice in Instant
Messaging Applications: Classical Machine Learning versus Language Models*.

All scripts read the datasets, the dictionary and the LLM predictions from
`../Experimentos/` and write to `resultados/`.

| Script | What it does | Outputs |
|---|---|---|
| `run_cv.py <wpp\|telegram>` | Re-runs the best classical configurations on the same 5 stratified folds used for the fine-tuned BERT models (`StratifiedKFold(shuffle=True, random_state=42)`, vectorizers fitted on the training folds only), and trains each one on the 2,400 messages outside the LLM test set to predict the 600 test messages. | `cv_folds_*.csv`, `oof_*.csv`, `llmset_classical_*.csv` |
| `stats.py` | Friedman + Nemenyi tests and corrected resampled t-test (Nadeau and Bengio) with Holm's correction over the 5 folds (classical + fine-tuned BERT); exact McNemar tests between the best classical model and every LLM configuration, and between few-shot and the other prompting strategies. | `cv_f1_matrix_*.csv`, `nemenyi_*.csv`, `llmset_scores_*.csv`, `mcnemar_*.csv`, `summary.json` |
| `errors.py` | Error analysis: recall on messages with and without PrejudicePT-br words, false positive rates, recall per category, and the errors of the classical model and of the best LLM on the test set. | `errors_*.csv`, `errors_summary.json` |
| `fig_time_vs_f1.py` | F1-score versus running time figure (values taken from the paper's tables). | `time_vs_f1.pdf`, `time_vs_f1.png` |

Run order: `python run_cv.py wpp`, `python run_cv.py telegram`, `python stats.py`,
`python errors.py`. The fine-tuned BERT fold scores are read from
`../Experimentos/Bert/<dataset>/resultados/`.

Requirements: Python 3, pandas, numpy, scipy, scikit-learn, scikit-posthocs, emoji,
matplotlib.
