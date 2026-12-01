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

| Package       | Version       |
| ------------- | ------------- |
| numpy         | 2.3.5         |
| pandas        | 2.2.3         |
| scipy         | 1.17.0        |
| sci-kit learn | 1.8.0         |
| matplotlib    | 3.10.8        |


**3. Installation**
---------------------------------------------------------------------------
Create a virtual environmet and install the dependencies from requirement.txt:

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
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
Create a .env file in the project root directory, not inside src. Add the following variable:

DATA_PATH="path/to/ml-1m"

Replace the example path with the actual location of the extracted dataset. For example, on Windows:

DATA_PATH="C:/Users/YourName/Datasets/ml-1m"

The dataset path can also be configured using the DATA_PATH environment variable. The main experiment script additionally supports an explicit dataset path:

```
python run_all.py --data-path "path/to/ml-1m"
```

If the path is given in more than one way, the order of priority is:

1. the --data-path argument,
2. the DATA_PATH environment variable,
3. the DATA_PATH entry in the .env file,
4. the data/ folder of the project, if it contains the three .dat files.

No source code needs to be edited to run the project on another computer.

