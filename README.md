# AI Dynamic Ad Placement & Paywall Optimization Engine (`ai-dynamic-ad-paywall-optimizer`)

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end **Real-Time AI Personalization Engine** designed for mobile gaming (e.g. Rollic, Zynga, AppNation) and subscription apps.

It uses a **LinUCB Contextual Bandit Algorithm** (Reinforcement Learning) to dynamically optimize in-game ad triggers and subscription paywalls based on real-time user session context, balancing cumulative **Monetary Revenue ($)** against **Player Churn Risk (%)**.

---

## 🎯 Problem & AI Solution

| Challenge | Traditional Fixed Rules | AI LinUCB Policy |
| :--- | :--- | :--- |
| **Ad Placement** | Shows interstitial ads every 3 levels regardless of user frustration. | Predicts user churn risk. Suppresses ads during high-loss streaks ($>3$) and triggers reward video ads instead. |
| **Paywall Triggers** | Shows static paywalls at fixed level intervals. | Evaluates purchase intent score and user context to present paywalls when conversion probability is highest. |
| **Optimization Goal** | Single-minded ad impressions (high churn). | Multi-objective scalar utility: $R = \text{Revenue}_{IAP} + \text{Revenue}_{Ad} - \text{Penalty}_{Churn}$. |

---

## 🏗️ System Architecture

```
+-----------------------------------------------------------------------------------+
|                        Mobile App / Game Client Context                           |
|      (Loss Streak, Level Number, Time in Session, Payer Intent Score, History)    |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v  POST /predict-action
+-----------------------------------------+-----------------------------------------+
|                    FastAPI Real-Time REST Microservice                            |
|                    - LinUCB Contextual Bandit Model Engine                        |
|                    - Action Selection: NO_ACTION / AD / REWARD_AD / PAYWALL        |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v  POST /log-reward
+-----------------------------------------+-----------------------------------------+
|                  Multi-Objective Reward & Matrix Feedback                        |
|                  - Evaluates Net Utility: R = Revenue - Penalty_Churn             |
|                  - Updates Action Weights Matrix: A_a & b_a                        |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------+-----------------------------------------+
|                  Streamlit Interactive Analytics Dashboard                        |
|                  - Cumulative Revenue ($) vs Player Retention (%) A/B Test        |
|                  - Real-Time Action Predictor & Model Parameter Weights           |
+-----------------------------------------------------------------------------------+
```

---

## 🚀 Quickstart Guide

### 1. Installation

```bash
git clone https://github.com/tncyavci/ai-dynamic-ad-paywall-optimizer.git
cd ai-dynamic-ad-paywall-optimizer
pip install -r requirements.txt
```

### 2. Run Automated Unit Tests

```bash
python3 -m pytest
```

### 3. Run CLI Batch Simulation

```bash
python3 main.py --sessions 500 --alpha 0.5
```

### 4. Launch FastAPI REST Service

```bash
python3 -m uvicorn api.main:app --reload --port 8000
```

### 5. Launch Streamlit Visual Dashboard

```bash
python3 -m streamlit run dashboard/app.py
```

---

## 📄 License

Distributed under the MIT License.
