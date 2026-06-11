# A/B Test Analyzer: Landing Page Experiment Audit

[![CI](https://github.com/andreyloskutov/ab-test-analyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/andreyloskutov/ab-test-analyzer/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/spaces/andreyloskutov/ab-test-analyzer)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Author:** Andrey Loskutov  
**Portfolio Project:** A/B test analyzer with experiment design, statistical inference, power analysis, and decision recommendations  
**Target Roles:** Product / Experimentation Data Scientist / Product Analyst / Analytics Engineer  
**Live Demo:** [Hugging Face Space](https://huggingface.co/spaces/andreyloskutov/ab-test-analyzer)

One-sentence business value proposition: this project evaluates a landing-page A/B test with statistical tests, confidence intervals, effect sizes, power analysis, and a Streamlit analyzer so product teams can separate observed lift from decision-ready evidence.

This is the experimentation and product analytics project in a 5-project data portfolio. Unlike the predictive ML projects in the portfolio, this repository focuses on experiment design, statistical interpretation, and product decision support.

## Reviewer Snapshot

For recruiters and hiring managers, this project is meant to show three capabilities in one compact workflow: statistical experimentation, product decision framing, and deployable analytics tooling.

| What to review | Where to look | Signal |
|---|---|---|
| Business outcome | Key results and product decision sections | Converts statistical output into a guarded rollout recommendation |
| Statistical depth | Notebook figures and reusable utilities | Uses hypothesis tests, confidence intervals, effect sizes, Bayesian cross-checks, and power analysis |
| Engineering quality | `src/`, `tests/`, `.github/workflows/ci.yml`, `Dockerfile` | Reproducible project with tests, linting, notebook execution, and deployable Streamlit app |
| User-facing delivery | Hugging Face Space screenshots and live demo | Turns notebook analysis into an interactive decision-support tool |

## Project Scope

The repository includes an executed analysis notebook, reusable statistical utilities, automated tests, a CI workflow, and a Streamlit app for interactive A/B test analysis. The notebook is the source of truth for the reported experiment metrics.

## Live App Preview

The deployed Hugging Face Space wraps the notebook logic in a Streamlit interface so reviewers can inspect the experiment result, adjust configuration, and translate the observed lift into business scenarios.

![Streamlit A/B test results view](screenshots/streamlit_ab_test_results.png)

The main results view detects the binary conversion metric, runs a two-proportion Z-test, reports conversion rates for control and treatment, and displays the confidence interval and plain-English decision text.

![Streamlit ROI planner view](screenshots/streamlit_roi_planner.png)

The ROI planner is intentionally labeled as scenario planning, not experiment proof. It helps a product or growth stakeholder translate the observed lift into projected subscribers, incremental revenue, and sensitivity to conservative assumptions.

## Key Results

Source of truth: `notebooks/01_abtest_landing_page_analysis.ipynb` executed outputs.

| Analysis | Control / Baseline | Treatment / Comparison | Effect | p-value | Interval / Effect size | Executed notebook decision | Status |
|---|---:|---:|---:|---:|---|---|---|
| Data validation | 100 rows x 6 columns | 0 missing, 0 duplicate user IDs | N/A | N/A | N/A | Passed | Traceable |
| Group balance | n=50 control | n=50 treatment | 50/50 split | N/A | Language distribution matches by group | Balanced | Traceable |
| H1: time on page | 4.532 min | 6.223 min | +1.691 min (+37.3%) | 0.000139 | 95% CI: [0.8035, 2.5781]; Cohen's d=0.7574 | Reject H0 | Short-term engagement lift |
| H2: conversion rate | 21/50 (42.0%) | 33/50 (66.0%) | +24.0 pp (+57.1% relative) | 0.008026 | 95% CI: [0.0447, 0.4112] | Reject H0 | Short-term conversion lift |
| H3: language vs conversion | All users | English/French/Spanish | N/A | 0.212989 | Cramer's V=0.1759 | Fail to reject H0 | Traceable |
| H4: time by language on new page | Treatment users only | English/French/Spanish | N/A | 0.432041 | eta-squared=0.0351 | Fail to reject H0 | Traceable |
| Bayesian conversion check | Posterior mean=0.423 | Posterior mean=0.654 | Expected lift=+0.231 | N/A | P(treatment > control)=0.991; 95% credible interval [0.042, 0.411] | Supports positive treatment lift | Cross-check, not a guardrail substitute |

Holm-adjusted p-values across H1-H4: H1 = 0.000556, H2 = 0.024078, H3 = 0.425978, H4 = 0.432041.

## Visual Evidence

These notebook-generated figures are included to make the project quick to evaluate without opening the notebook first.

![Distribution of time on page and conversion rate by experiment group](reports/figures/eda_group_comparison.png)

The treatment group shows a right-shifted time-on-page distribution and a higher observed conversion rate: 66.0% for treatment versus 42.0% for control.

![Confidence intervals by hypothesis](reports/figures/ci_comparison.png)

The confidence interval view highlights the two primary positive findings: treatment improved mean time-on-page and conversion lift, with intervals above zero in the executed analysis.

![Bayesian beta-binomial posterior comparison](reports/figures/bayesian_posteriors.png)

The Bayesian cross-check estimates a higher treatment conversion posterior, with `P(treatment > control) = 0.991`. This supports the frequentist result while still being framed as a cross-check rather than a rollout guardrail.

![Language segment exploratory analysis](reports/figures/eda_language_analysis.png)

The language analysis is kept exploratory. It checks whether engagement or conversion patterns differ by preferred language, but the README recommendation avoids strong personalization claims because segment sizes are small.

## Baseline vs Final Method Comparison

| Layer | Baseline | Final method used in repository | Current finding |
|---|---|---|---|
| Product variant | Existing landing page (`control`, `old`) | Redesigned landing page (`treatment`, `new`) | Treatment has higher observed time-on-page and conversion |
| Engagement evaluation | Raw mean comparison | Welch two-sample t-test with confidence interval and Cohen's d | Treatment has statistically higher time-on-page |
| Conversion evaluation | Raw conversion-rate comparison | Two-proportion z-test, confidence interval, relative lift, Bayesian beta-binomial check | Treatment has statistically higher short-term conversion |
| Segment analysis | Descriptive language counts | Chi-square test for language/conversion and ANOVA for time by language | No statistically significant language association in executed outputs |
| Experiment planning | Observed sample size | Power analysis and required sample-size utilities | Pre-experiment MDE calculation is not fully documented for the +5 pp claim |

## Business Problem

E-News Express, an online news portal, tested whether a redesigned landing page could improve user engagement and subscription conversion. The business question is whether the new page provides enough evidence to support rollout, further testing, or iteration.

## Dataset

| Item | Description |
|---|---|
| File | `data/raw/abtest.csv` |
| Rows / columns | 100 rows, 6 columns |
| Unit of analysis | Individual visitor |
| Control group | Existing landing page, 50 users |
| Treatment group | Redesigned landing page, 50 users |
| Columns | `user_id`, `group`, `landing_page`, `time_spent_on_the_page`, `converted`, `language_preferred` |
| Data quality | Notebook validation reports 0 missing values and 0 duplicate user IDs |
| Source | E-News Express illustrative teaching dataset, commonly associated with MIT-IDSS / Great Learning coursework; described in `data/README.md` |
| Dataset license | Original dataset license not verified; project MIT license applies to code only |
| PII | `data/README.md` states the dataset is illustrative and does not contain personally identifiable information |

## Methodology

The notebook analyzes four experiment questions:

1. Do users spend more time on the new landing page?
2. Is the conversion rate higher for the new page?
3. Is conversion associated with preferred language?
4. Does time-on-page differ across language groups on the new page?

Implemented methods:

| Question | Method | Supporting outputs |
|---|---|---|
| H1: continuous engagement metric | Welch two-sample t-test | Mean difference, p-value, 95% CI, Cohen's d, Shapiro-Wilk, Levene test |
| H2: binary conversion metric | Two-proportion z-test | Conversion rates, absolute lift, relative lift, p-value, 95% CI |
| H3: categorical association | Pearson chi-square test | p-value, expected cell frequencies, Cramer's V |
| H4: language-group time differences | One-way ANOVA | p-value, eta-squared, normality and variance checks |
| Conversion cross-check | Bayesian beta-binomial model | Posterior means, probability treatment beats control, expected lift, credible interval |
| Multiple testing | Holm correction across H1-H4 | Adjusted p-values for the four frequentist hypothesis tests |
| Planning | Power analysis | Observed power and required sample size by effect size |

## Statistical Interpretation

The observed treatment group has higher time-on-page and conversion than the control group. After rerunning the notebook with the current source code, the one-sided frequentist tests reject H0 for both H1 and H2. A Holm correction across H1-H4 keeps H1 and H2 significant while H3 and H4 remain non-significant. The Bayesian conversion check also supports a positive treatment lift.

Conservative interpretation: the redesigned page is statistically promising for short-term engagement and conversion in this illustrative dataset. It is not full rollout-ready evidence by itself because the dataset does not measure retention, revenue, page performance, unsubscribe behavior, or novelty-effect decay.

## Product Decision and Guardrails

Product decision from available data: **continue to a guarded rollout or larger validation experiment, not unconditional launch**.

Before using this as a production decision template, define these guardrails before the experiment starts:

| Guardrail | Why it matters |
|---|---|
| Retention | A page can increase initial conversion while attracting lower-quality subscribers who churn quickly. |
| Revenue per subscriber | Conversion lift is not enough if downstream subscriber value declines. |
| Page load time | A slower page can hurt user experience and distort time-on-page interpretation. |
| Bounce / unsubscribe | A treatment should not increase immediate exits or later opt-outs. |
| Novelty effect monitoring | Early engagement lift can decay after users become familiar with the new design. |

Pre-defined rollout rule:

1. Primary metric is conversion rate.
2. Ship only if the notebook/CI execution passes and the primary metric rejects H0 at alpha = 0.05.
3. Require the conversion confidence interval to clear the pre-defined business MDE, not just be positive.
4. Require all guardrails to be neutral or better against pre-defined thresholds.
5. Roll out gradually with post-launch monitoring for novelty-effect decay and downstream retention/revenue.

## Business Recommendations

1. Treat the redesigned landing page as statistically promising in this illustrative experiment.
2. Do not claim production rollout readiness without guardrail data and a pre-defined rollout rule.
3. Treat language findings as exploratory because treatment-language segment sizes are small: English n=16, French n=17, Spanish n=17.
4. Define a primary product metric before running the next version of the experiment. For subscription growth, conversion should likely be primary and time-on-page should be secondary or diagnostic.
5. Add retention, revenue per subscriber, page load time, bounce/unsubscribe, and novelty-effect monitoring before using the analysis for a real rollout decision.

## Limitations

- Small sample size: 100 total users and 50 per arm.
- Synthetic or illustrative dataset; results should not be interpreted as production traffic.
- Original dataset URL and license are not verified; the included CSV is treated as an illustrative teaching dataset, not as newly licensed data.
- Holm correction is applied across the four frequentist hypothesis tests; H1 and H2 remain significant after adjustment.
- Language segmentation is underpowered for strong personalization conclusions.
- Current repository does not include guardrail metrics or long-term retention/revenue outcomes.

## Reproducibility

| Item | Status |
|---|---|
| Data file | Present at `data/raw/abtest.csv` |
| Notebook | Present at `notebooks/01_abtest_landing_page_analysis.ipynb` |
| Source utilities | Present under `src/` |
| App | Present at `app/streamlit_app.py` |
| Tests | Present under `tests/` |
| CI | Present at `.github/workflows/ci.yml`; runs compile, tests, notebook execution, and lint |
| Python version metadata | `pyproject.toml` requires Python >=3.10 |
| Runtime dependencies | Listed in `requirements.txt` and `pyproject.toml` |
| Dev dependency extras | Listed in `pyproject.toml` optional `dev` extras |
| Notebook execution check | CI executes `notebooks/01_abtest_landing_page_analysis.ipynb` with `nbconvert` into a temporary output notebook |

## Repository Structure

```text
.
|-- .github/
|   `-- workflows/
|       `-- ci.yml
|-- app/
|   |-- __init__.py
|   |-- app_utils.py
|   `-- streamlit_app.py
|-- data/
|   |-- README.md
|   `-- raw/
|       `-- abtest.csv
|-- notebooks/
|   `-- 01_abtest_landing_page_analysis.ipynb
|-- reports/
|   `-- figures/
|       |-- bayesian_posteriors.png
|       |-- ci_comparison.png
|       |-- eda_group_comparison.png
|       `-- eda_language_analysis.png
|-- screenshots/
|   |-- streamlit_ab_test_results.png
|   `-- streamlit_roi_planner.png
|-- src/
|   |-- __init__.py
|   |-- abtest_utils.py
|   |-- config.py
|   |-- data_validation.py
|   `-- visualization.py
|-- tests/
|   |-- __init__.py
|   |-- test_abtest_utils.py
|   |-- test_app_import.py
|   |-- test_data_schema.py
|   |-- test_data_validation.py
|   |-- test_inference_sample.py
|   |-- test_model_artifact.py
|   |-- test_reproducibility.py
|   `-- test_requirements_imports.py
|-- .gitignore
|-- app.py
|-- LICENSE
|-- models/
|   `-- model_metadata.json
|-- Makefile
|-- pyproject.toml
|-- README.md
`-- requirements.txt
```

Note: `app.py` is a compatibility wrapper. The primary app entry point is `app/streamlit_app.py`.

## How to Run Locally

### 1. Create an environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\activate
```

macOS / Linux:

```bash
source .venv/bin/activate
```

### 2. Install runtime dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Install development dependencies

Install these before running tests, linting, or notebook execution:

```bash
python -m pip install -e ".[dev]"
```

### 4. Run the Streamlit app

```bash
python -m streamlit run app/streamlit_app.py
```

### 5. Run the notebook

```bash
python -m notebook notebooks/01_abtest_landing_page_analysis.ipynb
```

### 6. Execute the notebook non-interactively

```bash
python -m nbconvert \
  --to notebook \
  --execute notebooks/01_abtest_landing_page_analysis.ipynb \
  --ExecutePreprocessor.timeout=180 \
  --output 01_abtest_landing_page_analysis.executed.ipynb \
  --output-dir archive/generated_caches/notebook_execution_local
```

### 7. Run tests

```bash
python -m pytest
```

## License and Dataset Attribution

Project code license: MIT, see `LICENSE`.

Dataset attribution: the repository describes `data/raw/abtest.csv` as an E-News Express illustrative teaching dataset commonly associated with MIT-IDSS / Great Learning coursework. The original dataset URL and license are not verified in this repository, so the data should be treated as educational/demo material. The MIT license covers the project code, not third-party dataset rights.

## Author and Links

Created by **Andrey Loskutov** as part of a professional Data Science / ML / AI / Analytics portfolio.

- GitHub: [andreyloskutov](https://github.com/andreyloskutov)
- LinkedIn: [Andrey Loskutov](https://www.linkedin.com/in/andreyloskutov/) 
- Website: [Website](https://www.andreyloskutov.com)
- Live Demo: [A/B Test Analyzer](https://huggingface.co/spaces/andreyloskutov/ab-test-analyzer)
- Repository: [A/B Test Analyzer](https://github.com/andreyloskutov/ab-test-analyzer)
