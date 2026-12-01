**1. Project Overview**
---------------------------------------------------------------------------
This repository contains the implementation and evaluation of recommendation algorithms using the MovieLens 1M dataset.

- **Part1 (Baselines):** A time-based train/validation/test split, and baseline recommenders (most-popular and item-based nearest neighbours).
- **Part2 (Models and analysis):** User-based nearest neighbours, matrix factorisation and a content-based model, with hyperparameter tuning, a training-data sparsity study, paired bootstrap confidence intervals, and results broken down by user activity and movie popularity.
- **Part3 (Diversity and popularity bias - Track A):** Maximal Marginal Relevance re-ranking on top of the best Part 2 model, with genre vectors as the item representation. The trade-off parameter is swept to produce an accuracy–diversity frontier, and we report intra-list diversity, catalogue coverage, the Gini coefficient and calibration error.

The whole project, Parts 1 to 3, is reproduced with a single command: run_all.py runs notebooks/part_3.ipynb, which contains the complete project, and writes all figures and tables to Results/.

**2. Environment and Requirements**
---------------------------------------------------------------------------
Python 3.11 or newer is required. All experiments were run with the following package versions:

Package	Version
numpy	2.3.5
pandas	2.2.3
scipy	1.17.0
scikit-learn	1.8.0
matplotlib	3.10.8
