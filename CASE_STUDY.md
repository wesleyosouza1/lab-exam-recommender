# The real project

This page describes the project that inspired this repository. Names of people,
companies, systems and contacts were left out on purpose. The results in the README
belong to the fictional version, not to this project.

## Context

A diagnostics company processes exams for partner laboratories across Brazil. The
sales team needed to know which new exams to offer to each partner and how much
volume to expect. I led the project: I made the technical decisions and directed the
work of the people who helped build it. It is in use.

## Architecture

The pipeline runs every month on a cloud data platform, with Spark for processing and
MLflow for model versions.

```mermaid
flowchart LR
  A[Order history] --> B[Preparation]
  B --> C[Segments] --> D[Association rules] --> E[Recommendations]
  B --> F[Volume forecast]
  E --> F
  F --> G[CRM leads] --> H[Sales team]
```

- **Segments:** K-means, with a separate model for each of two types of contract.
- **Association rules:** FP-Growth on the exams of each order, inside each segment.
- **Volume:** gradient boosting (XGBoost) with past months, moving averages and
  season, for the next three months.
- **Delivery:** the list reaches the sales team as leads in the CRM.

## Decisions that mattered

- **Segment before looking for rules.** A rule that holds for one type of laboratory
  may not make sense for another.
- **Recommend only what the partner is not buying.** Winning back a lost exam is a
  different problem from offering a new one.
- **Leave out who cannot choose.** Public contracts have a fixed list of exams, so
  those partners do not receive suggestions.
- **Keep a person in the decision.** The list goes to a salesperson, who decides
  whether to offer the exam.

## The hard part

Genetic exams are rare. With the same minimum frequency used for common exams, they
hardly ever form a rule. They needed a separate path:

| | Common exams | Genetic exams |
|---|---|---|
| History used | 12 months | 24 months |
| Orders analyzed | all | only those with a genetic exam |
| Minimum frequency | fixed share of the orders | adjusted to the size of the segment |

## What this repository does differently

- It estimates volume for each laboratory. The original forecast works by exam, state
  and type of contract.
- It uses one simple formula for volume instead of gradient boosting.
- It has a single type of contract and no separate path for genetic exams.
- It runs on a laptop, without Spark, MLflow or a CRM.
