# Prompt for AI Writer: Cholera Paper

Use the file `MASTER_PAPER_WRITING_GUIDE.md` as the primary source for writing the full research paper.

## Instructions

1. Write a complete academic paper in clear formal prose.
2. Preserve all metrics, rankings, and direct-answer statements exactly as given in the master guide.
3. Do not invent stronger performance or additional data sources.
4. Treat feature importance as predictive explanation, not causal proof.
5. Frame the model as a high-sensitivity early-warning framework with moderate discrimination.
6. Use the recommended figures and tables from the master guide.
7. Keep the structure aligned to:
   - Title
   - Abstract
   - Keywords
   - Introduction
   - Background and Justification
   - Problem Statement
   - Aim and Objectives
   - Research Questions
   - Materials and Methods
   - Results
   - Discussion
   - Policy Relevance
   - Limitations
   - Conclusion
8. If there is any conflict between older files and the master guide, follow `MASTER_PAPER_WRITING_GUIDE.md`.

## Required Source Files

- `docs/research_outputs/paper_2018_2025/MASTER_PAPER_WRITING_GUIDE.md`
- `docs/research_outputs/paper_2018_2025/model_performance_comparison_table.md`
- `docs/research_outputs/paper_2018_2025/main_research_question_answers.csv`
- `docs/research_outputs/paper_2018_2025/subquestion_answers.csv`
- `docs/research_outputs/paper_2018_2025/objective_evidence_matrix.csv`

## Non-Negotiable Reporting Rules

1. Do not call the results high-accuracy.
2. Do not claim national deployment readiness.
3. Do not exaggerate the gains from lagged climate or vulnerability-only feature blocks.
4. Do not replace the final ensemble results with older baseline results.
5. State clearly that the final ensemble comparison found:
   - best F1: CatBoost, 0.556
   - best ROC-AUC: Random Forest, 0.677
   - best average precision: Logistic Regression, 0.611
6. State clearly that the latest alert output contains:
   - 30 CRITICAL states
   - 6 ELEVATED states
   - 1 LOW state
