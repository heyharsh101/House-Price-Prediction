# HouseXAI product requirements

BT0144 • Galgotias University • B.Tech Computer Science

**Official title**  
Explainable Machine Learning for Reliable House Price Prediction

Build a local Streamlit tool that accepts residential property attributes, estimates historical sale price in USD, displays a 90% split-conformal interval, and explains the individual prediction with signed SHAP values. Allow users to leave supported fields unknown and show the evaluation context for the chosen model.

The research deliverable compares Linear Regression, Random Forest and XGBoost on full Ames Housing data using random and unseen-neighbourhood protocols. It reports accuracy, SHAP importance and repeat-fit stability, interval coverage and width, missing-input robustness and neighbourhood errors. Persist metrics, figures, fitted pipelines and calibration artifacts.

Run offline after setup on a Windows CPU with 16 GB RAM. Keep the application local and single-process. Historical Ames results support an applied evaluation of established methods.
