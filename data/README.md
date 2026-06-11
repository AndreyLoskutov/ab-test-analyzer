# Data

## Expected file

Place the A/B test dataset at:

```
data/raw/abtest.csv
```

## Expected columns

| Column | Type | Description |
|---|---|---|
| `user_id` | int | Unique visitor identifier |
| `group` | str | `control` (old page) or `treatment` (new page) |
| `landing_page` | str | `old` or `new` - mirrors group assignment |
| `time_spent_on_the_page` | float | Minutes spent on the landing page |
| `converted` | str | `yes` if user subscribed, `no` otherwise |
| `language_preferred` | str | `English`, `French`, or `Spanish` |

## Source

E-News Express dataset - an illustrative A/B testing teaching dataset commonly
associated with MIT-IDSS / Great Learning coursework.

The original source URL and dataset license are not verified in this repository.
The project MIT license covers the code, not third-party dataset rights.

This data is used for educational and portfolio demonstration purposes.
It does not contain any personally identifiable information.

## How to use

**Notebook:**
```bash
# Reads from data/raw/abtest.csv
python -m notebook notebooks/01_abtest_landing_page_analysis.ipynb
```

**Streamlit app:**
```bash
# Reads from data/raw/abtest.csv by default, or upload your own CSV
streamlit run app/streamlit_app.py
```

## Data directory structure

```
data/
|-- README.md          # this file
`-- raw/
    `-- abtest.csv     # place the dataset here
```

Raw data files (*.csv) are excluded from git by default via `.gitignore`.
The demo dataset `abtest.csv` is included as an exception because it is
a small illustrative dataset used for this educational analysis workflow.
