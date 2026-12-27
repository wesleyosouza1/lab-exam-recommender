# Lab exam recommender

[![Tests](https://github.com/wesleyosouza1/lab-exam-recommender/actions/workflows/tests.yml/badge.svg)](https://github.com/wesleyosouza1/lab-exam-recommender/actions/workflows/tests.yml)

Suggests new exams to partner laboratories of a diagnostics company, explains why,
and estimates how many orders each one would bring.

> **Fictional data.** This repository is a small version, built from scratch, of a
> real project. The data is invented, and the results below are **not** the
> company's.

**[Open the live demo](https://wesleyosouza1.github.io/lab-exam-recommender/)** |
**[Read about the real project](CASE_STUDY.md)**

**[Open the interactive project map](https://wesleyosouza1.github.io/lab-exam-recommender/docs/)**: every file, what it
does and what it connects to, with a 6-step guided tour.

![Demo](demo.png)

## Problem

Small laboratories send part of their exams to a larger one. The sales team knows
what each partner already buys, but not what else would make sense to offer. Without
a list, every partner tends to hear about the same popular exams.

## Solution

1. **Segment.** Group laboratories by the exam families they buy (K-means).
2. **Find rules.** In each segment, find exams that appear in the same orders, such
   as "orders with TSH often include Free T4".
3. **Recommend.** Suggest up to five exams that the laboratory has not bought in the
   last 12 months, starting with the ones that fit most of its current orders.
4. **Estimate volume.** Multiply the laboratory's own number of orders by the typical
   share of that exam among similar buyers.

```mermaid
flowchart LR
  A[Past orders] --> B[Segments] --> C[Association rules] --> D[Top 5 exams]
  A --> E[Lab size] --> F[Expected volume]
  B --> F
  D --> G[List with reason and volume]
  F --> G
```

## Results

The last three months were hidden. The program used only the months before them, and
each suggestion counts as a hit if the laboratory bought that exam in the hidden
months.

| Method | Suggestions bought | New purchases found |
|---|---|---|
| Most popular exams | 5.0% | 24.2% |
| Most popular exams in the segment | 5.2% | 25.0% |
| **This project** | 5.6% | 26.2% |

| Expected volume of the new exams | Error (WMAPE, lower is better) |
|---|---|
| Average volume of current buyers | 116.1% |
| **This project** | **75.3%** |

What these numbers say:

- **Choosing exams: no proven gain.** This project had 65 hits and the popular list
  of the segment had 62. The 95% interval for the difference goes from 12 fewer to
  17 more, so it may be chance.
- **Volume: a clear gain.** Using the size of each laboratory cut the error by about
  a third. It is still high.
- **The rules add a reason.** Each suggestion comes with one that a salesperson can
  use, which a popularity list does not offer.

The settings were chosen on an earlier period (hidden months July to September 2024).
The final months (October to December 2024) were measured once, after that choice.
The full output is in [`results.json`](results.json).

## How to run

```bash
pip install -r requirements.txt
python evaluate.py          # results above
python evaluate.py --dev    # comparison used to choose the settings
python -m pytest
python build_demo.py        # refreshes the data of the demo
python scripts/build_map.py # refreshes the map after code changes
```

| Path | Contents |
|---|---|
| `exam_recommender/segments.py` | groups of similar laboratories |
| `exam_recommender/rules.py` | association rules |
| `exam_recommender/recommend.py` | recommendations and the popular-exam baseline |
| `exam_recommender/volume.py` | expected orders per month |
| `exam_recommender/synthetic.py` | creates the fictional data |
| `data/` | 240 laboratories, 57 exams and 93,265 orders, all fictional |
| `evaluate.py` | hides the last months and measures the results |
| `tests/` | future data never leaks, no exam is repeated, numbers match the README |
| `index.html`, `demo_data.js` | demo with results calculated in advance |
| `docs/` and `scripts/` | interactive map and the script that builds it from the code |

## Limitations

- **Most suggestions are not bought.** For example, the program suggested HIV to
  LAB-238, because it already buys Toxoplasma IgG, and expected 14.5 orders per
  month. The laboratory bought none in the hidden months.
- **Volume is overestimated by 41%.** One reason is that a new exam may start in the
  middle of the three months, while the estimate assumes full months.
- **No genetic exam was suggested.** They are rare, and more common exams always
  ranked higher. A separate list for them would be the next step.
- **Not bought does not mean a bad suggestion.** In the hidden months nobody offered
  these exams. Only a test with a sales team could measure the effect of the list.
- **The data is simpler than reality.** It has no prices, distances, contracts or
  competitors, and the generator itself assumes that some exams are ordered together.

## Author

**Wesley Oliveira de Souza**, Data Scientist.

I led the real project through the full cycle: data preparation, technical
decision-making, end-to-end development and CRM integration.
