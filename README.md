# Centrifugal Pump Fault Detection and Diagnosis Using Machine Learning
**Live app:** https://pump-fault-diagnosis.streamlit.app/

I used vibration signals from a laboratory centrifugal pump to identify the condition of its impeller and bearing. It diagnoses the current condition. It does not predict when a pump will fail.

## Why I did it
A maintenance engineer needs to know the type of fault, not only that something is wrong, to decide what to inspect and which part to replace.

## Data
Centrifugal Pump Multi-Fault Vibration Dataset under Long-Tailed Distributions, Version 2, by Lizhe Jiang, Mendeley Data, DOI [10.17632/63gjxpn7s6.2](https://data.mendeley.com/datasets/63gjxpn7s6/2), CC BY 4.0.

Related paper: Jiang, L., Du, H., Bu, Y., Zhao, C., Lu, H. and Yan, J. (2024). Deep learning-based multilabel compound-fault diagnosis in centrifugal pumps. Ocean Engineering, 314, 119697.

- 24 recordings at 2,000 Hz: 4 impeller conditions x 6 bearing conditions
- No missing values and no duplicate recordings

## Method
1. Cut each recording into windows of 2,048 readings (706 in total).
2. Calculated time and frequency features such as RMS, kurtosis and band energies.
3. Split each recording by time: 425 train, 120 validation, 113 test and 48 gap windows.
4. Compared a baseline, logistic regression, SVM and random forest, with separate models for bearing and impeller.

My success rule was a test macro-F1 of at least 0.80 and better than the baseline, plus beating the baseline on unseen fault combinations.

## Results (SVM)
| Test (macro-F1) | Bearing | Impeller |
|---|---|---|
| Baseline, time-block test | 0.05 | 0.11 |
| SVM, time-block test | 0.94 | 0.96 |
| SVM, unseen combinations | 0.27 | 0.40 |
| Rough level of random guessing | 0.17 | 0.25 |

The baseline scores 0 on unseen combinations because of how that test is set up, so random guessing is the more useful comparison there.

I first ran the test with random forest (0.91 bearing, 0.97 impeller; 0.21 and 0.35 on unseen combinations). I then switched to SVM because it scored highest on validation. This was after I had seen the random forest test results.

## What this means
The model does well on later parts of recordings it has already learnt from, but poorly on fault pairings it has not seen. The high scores should not be read as real-world fault diagnosis.

## Limitations
- One recording per combination, so the model may learn quirks of a recording instead of the fault.
- Laboratory test rig, not an industrial pump.
- Only the listed conditions can be recognised.
- Not suitable for maintenance decisions.

## Next steps
Get several recordings per condition at different speeds and loads, and try features tied to bearing fault frequencies.

## Files
- `01_data_audit.ipynb`, `02_features.ipynb`, `03_modelling.ipynb`
- `app.py`, `features.py`, `pump_models.joblib`, `requirements.txt`
