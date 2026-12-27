
# Machine Learning Analysis of Socioeconomic Determinants of Inclusive Growth Across Georgia Communities Before and After COVID-19

## Project Overview

This research project investigates socioeconomic determinants of inclusive growth across communities in the state of Georgia before and after the COVID-19 pandemic.

The study combines supervised machine learning, unsupervised learning, and geographic analysis to examine socioeconomic patterns, identify key determinants of inclusive growth, and investigate changes in community-level conditions between 2019 and 2021.

## Dataset

The research utilizes Mastercard Inclusive Growth Score (IGS) data for 2019 and 2021, covering approximately 2,791 matched census tracts across Georgia's 159 counties.

## Research Objectives

- Identify socioeconomic determinants associated with inclusive growth.
- Evaluate machine learning models for predicting Inclusive Growth Scores.
- Investigate changes in socioeconomic conditions between 2019 and 2021.
- Identify distinct socioeconomic community profiles through unsupervised learning.
- Examine transitions between socioeconomic clusters.
- Explore geographic patterns and spatial disparities in inclusive growth.

## Research Components

### 1. Supervised Learning

- Random Forest
- XGBoost
- Model performance evaluation
- Temporal prediction and generalization
- Feature importance and SHAP analysis

### 2. Unsupervised Learning

- Socioeconomic clustering
- Cluster characterization and profiling
- Cluster transition analysis
- Analysis of changes in Inclusive Growth Scores
- Statistical analysis and robustness evaluation

### 3. Geographic Analysis

- Census tract and county-level analysis
- Geographic visualization of Inclusive Growth Scores
- Spatial distribution of socioeconomic profiles
- Geographic patterns of socioeconomic changes

## Repository Structure

```text
Georgia-IGS-COVID19/
├── supervised/
├── unsupervised/
├── geographic/
├── .gitignore
├── README.md
└── requirements.txt
```

## Technologies

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- SHAP
- Matplotlib
- Seaborn

## Research Collaboration

This repository supports a collaborative research project led by Professor Olabisi Ojo.

It serves as a centralized environment for research code, experiments, methodological documentation, and reproducible analysis.

## Project Status

Research in progress.

The repository is actively maintained as part of an ongoing manuscript development effort. Methods, experiments, and results are subject to further review and refinement.

## Data Availability

Access to the original datasets is subject to the respective data providers' terms and conditions.

## License

Licensing and public release arrangements will be determined upon completion of the research and approval by the research team.



## Installation

Clone the repository:

```bash
git clone https://github.com/AlexeyKresin/Georgia-IGS-COVID19.git
cd Georgia-IGS-COVID19
```

Install the required Python dependencies:

```bash
pip install -r requirements.txt
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

