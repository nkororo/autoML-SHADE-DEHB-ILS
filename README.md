# AutoML Framework Based on SHADE-DEHB-ILS

The proposed system is an Automated Machine Learning (AutoML) framework designed to efficiently solve the Combined Algorithm Selection and Hyperparameter Optimization (CASH) problem under severe computational budget constraints.

The primary scientific and software contribution consists of extending and hybridizing the multi-fidelity evolutionary algorithm **DEHB (Differential Evolution Hyperband)**. Specific contributions include:

- **Extending DEHB for the CASH Problem:** Transforming an optimizer dedicated exclusively to Hyperparameter Optimization (HPO) into a system capable of simultaneously selecting the optimal algorithm and its configuration by treating decisions hierarchically.
- **Modeling an Extended Search Space (Scikit-Learn):** Configuring a complex, hierarchical search space using `ConfigSpace`. It integrates 11 classification algorithms and 16 regression algorithms from the Scikit-Learn library, along with their mathematical constraints and parameter conditionings.
- **Hybrid SHADE-DEHB-ILS Architecture:**
  - **SHADE Component:** Integrating an adaptive historical memory for dynamically tuning the scale factor ($F$) and crossover rate ($CR$).
  - **ILS (Iterated Local Search) Component:** Introducing an intensive local search mechanism (based on the MTS algorithm) automatically triggered upon detecting population stagnation to escape local optima.
- **Comparative Analysis:** Evaluating the performance of DEHB, SHADE-DEHB-ILS, and BO-SMAC on a benchmark consisting of 10 datasets.

---

## 1. Project Structure

```text
project/
├── src/
│   ├── .streamlit/                 # Visual configuration for the dashboard
│   ├── experiments/                # Scripts for running benchmarks and analyzing data
│   │   ├── rulari_dehb_shade.csv   # Run results for DEHB, SHADE-DEHB-ILS, and BO-SMAC across datasets
│   │   └── analiza_results.py      # Script for generating statistics and tables from results
│   ├── shade_ils.py                # Implementation of the SHADE-DEHB-ILS hybrid
│   ├── worker.py                   # Extends DEHB capabilities for the CASH problem
│   ├── frontend.py                 # Graphical user interface built with Streamlit
│   └── config.py                   # Definition of the hierarchical CASH search space
├── meta_knowledge.csv              # History and archive of prior runs
└── requirements.txt                # Complete list of software dependencies
```

## 2. Installation and Setup

### a. Create and activate a virtual environment

```bash
# Create virtual environment
python -m venv .venv

# Activate virtual environment (Windows)
.venv\Scripts\activate

# Activate virtual environment (Linux / macOS)
# source .venv/bin/activate
```

### b. Install software dependencies
```bash
pip install -r requirements.txt
```

## 3. Running Instructions

To launch the AutoML framework's graphical interface, run the following command from the root directory of the project:

```bash
streamlit run src/frontend.py
```