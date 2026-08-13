
# 6G Smart Factory Analytics — Submission Project

## 1. Project goal
Build a diagnostic intelligence layer for a 6G-enabled smart factory before predictive AI or optimization.

The dashboard answers:
- Which machines are healthy or need attention?
- Where are production losses occurring?
- How do quality, errors, network conditions and machine signals behave?
- Which machines or operation modes have higher low-efficiency exposure?

## 2. Folder structure
```text
6G_Smart_Factory_Analytics/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   └── manufacturing_data.csv
├── docs/
│   ├── research_paper.md
│   └── executive_summary.md
└── notebooks/
    └── 01_eda_plan.md
```

## 3. Run on Windows
Open Command Prompt in this folder:

```bat
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Then open the local Streamlit address shown in the terminal.

## 4. Important methodology note
The supplied dataset is 100,000 rows covering 50 machines from 2025-01-01 to 2025-03-10.
The dashboard deliberately separates:
- descriptive analytics,
- transparent diagnostic scoring,
- and predictive AI.

Do not claim that the current dashboard predicts failures. It is a pre-AI diagnostic layer.

The Machine Health Index uses P05–P95 reference bands from the supplied dataset for temperature, vibration and power. These are analytical reference bands, not safety specifications.

## 5. Recommended internship story
1. Validate the raw IIoT data.
2. Establish machine-health visibility.
3. Diagnose production and quality losses.
4. Benchmark machines and operation modes.
5. Identify actionable attention areas.
6. Recommend the next phase: predictive maintenance / forecasting / optimization.

## 6. What to show in the final demo
- Factory overview
- Machine ranking
- One machine trend investigation
- Production vs defect relationship
- Efficiency by operation mode
- Cross-metric analysis
- Clear statement of limitations and next steps
