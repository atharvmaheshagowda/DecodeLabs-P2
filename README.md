# Data Classification Using AI (Supervised Learning) 🌸

This repository contains **Project 2** from the Artificial Intelligence Engineering track at **Decode Labs**. 

Following the construction of a deterministic logic engine in Project 1, this project marks the transition into **Supervised Learning**. Instead of hard-coding heuristic rules, this pipeline feeds historical data into a machine learning algorithm, allowing the system to derive its own mathematical decision boundaries for classification.

## 🚀 Key Features & Architectural Choices

*   **Supervised Learning Pipeline:** Implements a strict Input-Process-Output (IPO) architecture using the classic Iris dataset.
*   **Algorithmic Engine (KNN):** Utilizes the K-Nearest Neighbors algorithm to classify data points based on spatial Euclidean distance calculations in a multi-dimensional feature space.
*   **Data Integrity Protocol:** Enforces strict train-test splits (`test_size=0.2`) with randomized shuffling to eliminate sequential order bias and prevent data leakage during model evaluation.
*   **Matrix Normalization:** Applies `StandardScaler` to normalize feature variances, ensuring that all dimensions contribute equally to the distance calculations.
*   **Rigorous Evaluation:** Evaluates the model beyond simple accuracy by utilizing a Confusion Matrix and the **F1 Score** (the harmonic mean of Precision and Recall) to analyze structural trade-offs.

## 🛠️ Tech Stack

*   **Language:** Python 3.x
*   **Libraries:** `scikit-learn` (for optimized pipeline components), `NumPy` (under the hood for matrix operations).

## 💻 How to Run

1. Clone this repository to your local machine:
   ```bash
   git clone [https://github.com/atharvmaheshagowda/DecodeLabs-P2.git](https://github.com/atharvmaheshagowda/DecodeLabs-P2.git)
