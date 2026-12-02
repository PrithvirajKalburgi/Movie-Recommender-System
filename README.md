**1. Project Overview**
---------------------------------------------------------------------------
This repository contains the implementation and evaluation of recommendation algorithms using the MovieLens 1M dataset.

- **Part1 (Baselines):** A time-based train/validation/test split, and baseline recommenders (most-popular and item-based nearest neighbours).
- **Part2 (Models and analysis):** User-based nearest neighbours, matrix factorisation and a content-based model, with hyperparameter tuning, a training-data sparsity study, paired bootstrap confidence intervals, and results broken down by user activity and movie popularity.
- **Part3 (Diversity and popularity bias - Track A):** Maximal Marginal Relevance re-ranking on top of the best Part 2 model, with genre vectors as the item representation. The trade-off parameter is swept to produce an accuracy–diversity frontier, and we report intra-list diversity, catalogue coverage, the Gini coefficient and calibration error.

The whole project, Parts 1 to 3, is reproduced with a single command: run_all.py executes part1/part1.py, part2/part2.py and part3/part3.py sequentially, and writes all figures and tables to part1_results/, part2_results/ and part3_results/.

The whole project, Parts 1 to 3, is reproduced with a single command: run_all.py runs notebooks/part_3.ipynb, which contains the complete project, and writes all figures and tables to Results/.

**2. Environment and Requirements**
---------------------------------------------------------------------------
The project was tested successfully using Python 3.14. All experiments were run with the following package versions:

| Package       | Version       |
| ------------- | ------------- |
| numpy         | 2.5.4         |
| pandas        | 3.1.1         |
| scipy         | 1.18.1        |
| sci-kit learn | 1.9.1         |
| matplotlib    | 3.11.2        |


**3. Installation**
---------------------------------------------------------------------------
Create a virtual environmet and install the dependencies from requirement.txt:

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate.ps1
pip install -r requirements.txt
```

**4. Dataset Configuration**
---------------------------------------------------------------------------
The project uses the MovieLens 1M dataset provided by GroupLens. Download and extract MovieLens 1M before running the experiments:

Dataset page: https://grouplens.org/datasets/movielens/1m/

Direct download: https://files.grouplens.org/datasets/movielens/ml-1m.zip

The extracted dataset directory must contain:
- ratings.dat
- movies.dat
- users.dat

**4.1 Configure the dataset path**

Create a `data` folder in the project root directory and extract the MovieLens 1M dataset into `data/ml-1m`.

The dataset directory should contain:

```text
data/
└── ml-1m/
    ├── ratings.dat
    ├── movies.dat
    └── users.dat
```

The main experiment script supports an explicit dataset path:

```bash
python run_all.py --data-dir data/ml-1m
```

If the dataset is stored in another location, replace the example path with the actual location of the extracted dataset. For example, on Windows:

```bash
python run_all.py --data-dir "C:/Users/YourName/Datasets/ml-1m"
```

The script executes Parts 1, 2 and 3 sequentially and saves the generated results in `part1_results/`, `part2_results/` and `part3_results/`.

No source code needs to be edited to run the project on another computer.

