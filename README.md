# 🚗 Car Price Prediction MLOps Pipeline & Production System

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)
![DVC](https://img.shields.io/badge/DVC-Pipeline%20Versioning-945DD6?style=flat&logo=dvc&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-Experiment%20Tracking-0194E2?style=flat&logo=mlflow&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=flat&logo=docker&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![CI/CD](https://img.shields.io/badge/GitHub%20Actions-CI%2FCD-2088FF?style=flat&logo=github-actions&logoColor=white)
![Pytest](https://img.shields.io/badge/Pytest-Testing-0A9EDC?style=flat&logo=pytest&logoColor=white)

An end-to-end Machine Learning Operations (MLOps) system for predicting automobile MSRP (Manufacturer's Suggested Retail Price). This project demonstrates a reproducible machine learning workflow involving data preprocessing, feature engineering, multi-model benchmarking, model evaluation, DVC pipeline versioning, automated testing, Docker deployment, CI/CD automation, and data drift monitoring.

---

## 🏛️ System Architecture

The project follows a modular machine learning architecture designed to automate model training, evaluation, deployment, and monitoring.
## 🏛️ System Architecture

![Car Price Prediction MLOps Architecture](Architecture.png)

## 📁 Repository Directory Structure

```text
Car_Price_Prediction_Docker/
├── .dvc/                               # DVC internal configuration
├── .github/
│   └── workflows/
│       ├── main.yaml                    # CI workflow
│       └── scheduled_drift_retrain.yaml # Drift monitoring and retraining workflow
├── Data/
│   └── car_data.csv                    # Original vehicle dataset
├── models/
│   ├── final_car_price_model.pkl        # Selected champion model
│   └── all_car_price_models.pkl         # Trained model collection
├── reports/
│   ├── car_price_model_comparison.csv   # Model performance comparison
│   ├── car_price_overfitting_check.csv  # Train/test generalization analysis
│   └── model_selection.csv              # Model selection results
├── src/
│   ├── __init__.py
│   ├── data_ingestion.py                # Dataset loading and inspection
│   ├── data_preprocessing.py             # Data splitting and preprocessing
│   ├── feature_engineering.py            # Data cleaning and feature preparation
│   ├── model_building.py                 # Model training
│   ├── model_evaluation.py               # Evaluation and model selection
│   └── monitor_drift.py                  # Data drift monitoring
├── tests/
│   ├── conftest.py                      # Pytest fixtures
│   ├── test_data.py                     # Data validation tests
│   ├── test_model.py                    # Model tests
│   └── test_monitoring.py                # Monitoring tests
├── app.py                               # Streamlit prediction application
├── train.py                             # Training pipeline orchestrator
├── params.yaml                          # Pipeline parameters
├── dvc.yaml                             # DVC pipeline definition
├── dvc.lock                             # DVC execution lock file
├── requirements.txt                     # Dependencies
├── Dockerfile                           # Docker container configuration
├── .dockerignore                        # Docker build exclusions
├── .dvcignore                           # DVC exclusions
└── .gitignore                           # Git exclusions
```

---

## ⚡ Core MLOps Pillars in this Project

### 1. Data & Pipeline Versioning (DVC)

The project uses Data Version Control (DVC) to manage and reproduce machine learning pipeline stages.

The pipeline is orchestrated using:

```bash
dvc repro
```

DVC tracks pipeline dependencies, outputs, and execution changes through `dvc.yaml` and `dvc.lock`.

Benefits:

- Reproducible model training.
- Pipeline dependency tracking.
- Versioned pipeline outputs.
- Reduced unnecessary pipeline execution through caching.

---

### 2. Data Preprocessing & Feature Engineering

The original vehicle dataset contains vehicle specifications and MSRP information.

**Target Variable:**

`MSRP (Manufacturer's suggested retail Price)`

**Data preprocessing includes:**

- Missing-value handling.
- Duplicate removal.
- Target validation.
- Numerical feature preprocessing.
- Categorical feature encoding.
- Feature scaling.
- Ordinal encoding of Vehicle Size.
- Train/test splitting.

**Numerical Features:**

- Year
- Engine HP
- Engine Cylinders
- Number of Doors
- Highway MPG
- City MPG
- Popularity

**Categorical Features:**

- Make
- Model
- Engine Fuel Type
- Transmission Type
- Driven Wheels
- Vehicle Style
- Market Category

**Ordinal Feature:**

- Vehicle Size

Vehicle Size is encoded according to the following order:

`Compact → Midsize → Large`

The preprocessing workflow uses Scikit-learn pipelines and ColumnTransformer to maintain consistent preprocessing during model training and prediction.

---

### 3. Multi-Model Training & Model Selection

The project evaluates multiple machine learning regression algorithms to identify the model that best predicts vehicle prices.

**Models evaluated:**

- K-Nearest Neighbors (KNN)
- Linear Regression
- Support Vector Regression (SVR)
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor

The models are trained using a consistent preprocessing and evaluation workflow.

**Model evaluation metrics:**

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

Model selection is based on test RMSE, alongside other evaluation metrics and generalization analysis.

**Current Best Model: KNN Regressor**

Based on the current model comparison results:

| Metric | KNN |
|---|---:|
| MAE | 1537.10 |
| RMSE | 2205.04 |
| R² Score | 0.9957 |

The KNN model currently achieved the lowest test RMSE among the evaluated baseline models.

The selected model and trained model collection are saved as serialized artifacts for application deployment.

---

### 4. Model Evaluation & Overfitting Analysis

The evaluation module compares the performance of all trained models.

Generated reports:

- `reports/car_price_model_comparison.csv`
- `reports/car_price_overfitting_check.csv`
- `reports/model_selection.csv`

The evaluation process helps identify:

- The best-performing model.
- Prediction error across models.
- Training and testing performance differences.
- Potential overfitting.
- Model generalization performance.

The final selected model is saved to:

`models/final_car_price_model.pkl`

The trained model collection is saved to:

`models/all_car_price_models.pkl`

---

### 5. MLflow Experiment Tracking

MLflow is used for experiment tracking and model training analysis.

The experiment tracking workflow can be used to record:

- Model parameters.
- Evaluation metrics.
- Training experiments.
- Model comparisons.

MLflow provides an experiment dashboard for visualizing and comparing recorded runs.

Launch the MLflow UI:

```bash
mlflow ui
```

Open the dashboard:

```text
http://127.0.0.1:5000
```

Experiment tracking needs to be integrated into the training workflow to automatically log all model runs and evaluation metrics.

---

### 6. Continuous Integration & CI/CD (GitHub Actions)

The GitHub Actions workflow is configured through:

`.github/workflows/main.yaml`

The CI workflow is designed to automate the following steps whenever code is pushed to the `main` branch or a pull request is created:

1. Repository Checkout.
2. Python Environment Setup.
3. Dependency Installation.
4. Automated Pytest Execution.
5. DVC Pipeline Reproduction.
6. Docker Image Build.
7. Docker Smoke Test.
8. Streamlit Health Check.

The CI pipeline helps validate code changes and detect failures before deployment.

---

### 7. Automated Testing (Pytest)

Automated testing is implemented using Pytest.

Test files:

- `tests/conftest.py`
- `tests/test_data.py`
- `tests/test_model.py`
- `tests/test_monitoring.py`

Run the test suite:

```bash
pytest tests/ -v
```

The tests are designed to validate:

- Data quality.
- Data preprocessing.
- Model loading.
- Prediction functionality.
- Model behavior.
- Monitoring functionality.

---

### 8. Production Data Drift Monitoring

The project includes a data drift monitoring module:

`src/monitor_drift.py`

The monitoring workflow is designed to detect changes in incoming production data compared with the reference dataset used during model development.

The monitoring system can be extended to:

- Record prediction inputs.
- Monitor production data distributions.
- Detect feature drift.
- Generate monitoring reports.
- Identify potential model degradation.
- Trigger alerts when drift thresholds are exceeded.

Production monitoring and automated alerting are part of the ongoing MLOps development.

---

### 9. Automated Alerting & Continuous Training (CT)

The planned continuous training workflow is:

`.github/workflows/scheduled_drift_retrain.yaml`

The continuous training architecture is designed to support:

- Scheduled drift monitoring.
- Drift-triggered alerts.
- Automated pipeline execution.
- Model retraining using DVC.
- Model evaluation before model replacement.
- Automated validation of retrained models.

The goal is to avoid unnecessary retraining when production data remains stable and retrain when significant data distribution changes are detected.

Automated scheduled retraining, drift-triggered GitHub alerts, and model promotion are planned extensions unless implemented and validated in the repository.

---

## 🚀 Quickstart Guide

### 1. Clone the Repository

```bash
git clone https://github.com/pervalaankhitha/Car_Price_Prediction_System_Docker.git
cd Car_Price_Prediction_Docker
```

### 2. Create a Virtual Environment

```bash
python -m venv myenv
```

Activate on Windows:

```bash
myenv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

Install DVC and testing dependencies if they are not included:

```bash
pip install dvc pytest
```

### 4. Reproduce the DVC Pipeline

```bash
dvc repro
```

### 5. Run Automated Tests

```bash
pytest tests/ -v
```

### 6. Launch the Streamlit Application

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser. The app features:

🚗 Live Inference: Real-time prediction with interactive sliders and class probabilities.

📊 Model Lineage: Benchmark table across all 6 candidate models and selection rationale.

🛡️ Data Drift: Live production traffic view and one-click drift detection.
```
🐳 Docker Deployment

The project supports containerized deployment using Docker.

Build the Docker Image

docker build -t car-price-prediction .

Run the Container

docker run -d -p 8501:8501 --name car-price-app car-price-prediction

Check Running Containers

docker ps

Access the Application

http://localhost:8501

Stop the Container

docker stop car-price-app

Restart the Container

docker start car-price-app


The project supports containerized deployment using Docker.

### Build the Docker Image

```bash
docker build -t car-price-prediction .
```

### Run the Container

```bash
docker run -d -p 8501:8501 --name car-price-app car-price-prediction
```

### Check Running Containers

```bash
docker ps
```

### Access the Application

```text
http://localhost:8501
```

### Stop the Container

```bash
docker stop car-price-app
```

### Restart the Container

```bash
docker start car-price-app
```
Visit http://localhost:8501 to interact with the running container.
---

## 📊 Project Goals

- Build a reproducible ML training pipeline.
- Implement modular machine learning architecture.
- Compare multiple regression models.
- Automate model evaluation and selection.
- Track ML experiments.
- Version pipelines with DVC.
- Validate ML code with Pytest.
- Containerize model deployment using Docker.
- Automate testing and Docker builds using GitHub Actions.
- Monitor production data drift.
- Extend the system toward continuous training.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | ML development |
| Pandas | Data manipulation |
| NumPy | Numerical computing |
| Scikit-learn | ML algorithms and preprocessing |
| DVC | Pipeline versioning |
| MLflow | Experiment tracking |
| Pytest | Automated testing |
| Streamlit | Web application |
| Docker | Containerization |
| Git | Version control |
| GitHub | Repository hosting |
| GitHub Actions | CI/CD automation |

---

## 👩‍💻 Project

**Car Price Prediction MLOps Pipeline & Production System**

An end-to-end machine learning project integrating model training, preprocessing, evaluation, experiment management, data versioning, containerization, testing, CI/CD and production monitoring.
