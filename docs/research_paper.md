
# Manufacturing Process Health and Operational Efficiency Analysis in 6G-Enabled Smart Factories

## Abstract
Modern smart factories generate high-frequency industrial IoT data from machines, production processes and communication networks. However, large data volumes do not automatically provide operational intelligence. This project develops a diagnostic analytics layer that validates manufacturing data and provides visibility into machine health, production performance, quality losses, operational errors and efficiency status. The supplied dataset contains 100,000 records from 50 machines, with temperature, vibration, power consumption, network latency, packet loss, defect rate, production speed, predictive-maintenance score, error rate and efficiency status. A transparent Machine Health Index is introduced using data-driven reference bands for temperature, vibration and power. The resulting Streamlit dashboard enables machine, operation-mode and date-range investigation. The approach is intentionally positioned before predictive AI: it establishes trustworthy baselines and identifies where predictive models would be most valuable.

## 1. Introduction
6G-enabled smart factories are expected to connect large numbers of industrial assets with low-latency communication and continuous sensing. In such environments, operational leaders need a unified view of equipment condition and production performance before deploying advanced prediction or optimization.

The project therefore focuses on diagnostic intelligence rather than claiming predictive capability.

## 2. Dataset
The supplied dataset contains 100,000 observations, 50 unique machines and three operation modes: Active, Idle and Maintenance. The observation period runs from 1 January 2025 to 10 March 2025.

Variables cover:
- machine and time identifiers,
- operating mode,
- machine sensor signals,
- 6G/network indicators,
- quality,
- production,
- maintenance readiness,
- operational error rate,
- efficiency status.

## 3. Data Validation
The initial validation found no missing values in the supplied 100,000-row file. Date and timestamp fields were combined into a single DateTime field. Numeric sensor and production fields were converted to numeric types. Machine identifiers and operation modes were standardized for analysis.

A complete submission should additionally document duplicate checks, outlier review, timestamp continuity and domain validation.

## 4. Analytical Method
### 4.1 Machine Health Index
The dashboard calculates three transparent component scores for temperature, vibration and power. For each metric, the 5th and 95th percentiles of the dataset define a diagnostic reference band. Values inside the band receive 100 for that component; values outside the band receive a decreasing score based on distance from the band. The three component scores are averaged to produce a 0–100 Machine Health Index.

This index is an analytical benchmark, not an engineering safety threshold.

### 4.2 Production and Quality
Production speed is examined against defect rate. Error-rate distributions and daily trends are used to identify periods or groups with weaker operational performance.

### 4.3 Efficiency Diagnostics
Efficiency Status is compared across machines and operation modes. Low-efficiency exposure is used as an operational prioritization measure.

### 4.4 Cross-Metric Diagnostics
Temperature versus defect rate, vibration versus error rate, power versus health, and network latency versus packet loss are investigated using scatter plots and correlation analysis.

## 5. Results and Interpretation
The supplied data show a strongly imbalanced efficiency-status distribution, with Low representing the majority of records. The dashboard therefore emphasizes exposure and benchmarking rather than simply reporting a single overall efficiency percentage.

The supplied sensor variables have weak pairwise linear correlations in the raw dataset. This is an important finding: it indicates that the dataset should not be presented as evidence of strong causal relationships between individual sensors and efficiency. Instead, the project demonstrates the diagnostic workflow and identifies where richer time-series features, machine-specific baselines and validated engineering thresholds would be needed.

## 6. Recommendations
1. Establish machine-specific normal operating envelopes.
2. Add validated engineering thresholds from equipment documentation.
3. Create rolling features such as 5-minute, 30-minute and 2-hour means and standard deviations.
4. Add shift, product, batch and downtime information if available.
5. Investigate class imbalance before predictive modeling.
6. Develop anomaly detection as the next phase.
7. Only after validation, build predictive maintenance and efficiency forecasting models.

## 7. Limitations
The dataset is observational and appears highly synthetic/randomized in several fields. Therefore, correlations must not be interpreted as causal relationships. The current health index is a transparent diagnostic score, not a certified maintenance or safety model.

## 8. Conclusion
The project provides the first intelligence layer required for a smart-factory analytics program: trustworthy data preparation, machine health visibility, production and quality diagnostics, efficiency benchmarking and cross-metric investigation. This creates a defensible foundation for future predictive and optimization systems.
