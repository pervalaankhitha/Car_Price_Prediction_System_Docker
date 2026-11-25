
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"


def evaluate_models(
    trained_models,
    X_train,
    X_test,
    y_train,
    y_test
):

    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    results = {}
    overfit_results = []

    for name, model in trained_models.items():

        print(f"\nEvaluating {name}...")

        train_predictions = model.predict(X_train)
        test_predictions = model.predict(X_test)

        train_rmse = np.sqrt(
            mean_squared_error(
                y_train,
                train_predictions
            )
        )

        mae = mean_absolute_error(
            y_test,
            test_predictions
        )

        mse = mean_squared_error(
            y_test,
            test_predictions
        )

        rmse = np.sqrt(mse)

        r2 = r2_score(
            y_test,
            test_predictions
        )

        results[name] = {
            "Training RMSE": train_rmse,
            "MAE": mae,
            "MSE": mse,
            "RMSE": rmse,
            "R2 Score": r2
        }

        train_r2 = r2_score(
            y_train,
            train_predictions
        )

        test_r2 = r2_score(
            y_test,
            test_predictions
        )

        overfit_results.append({
            "Model": name,
            "Training R2": train_r2,
            "Testing R2": test_r2,
            "Difference": train_r2 - test_r2
        })

        print(f"MAE: {mae:.2f}")
        print(f"RMSE: {rmse:.2f}")
        print(f"R2 Score: {r2:.4f}")

    # Model comparison
    comparison_df = pd.DataFrame(results).T

    comparison_df = comparison_df.sort_values(
        by="RMSE",
        ascending=True
    )

    comparison_df.to_csv(
        REPORTS_DIR / "car_price_model_comparison.csv"
    )

    # Overfitting check
    overfit_df = pd.DataFrame(
        overfit_results
    ).set_index("Model")

    overfit_df.to_csv(
        REPORTS_DIR / "car_price_overfitting_check.csv"
    )

    # Select model with lowest test RMSE
    best_model_name = comparison_df["RMSE"].idxmin()

    best_model = trained_models[best_model_name]

    # Save best model
    joblib.dump(
        best_model,
        MODELS_DIR / "final_car_price_model.pkl"
    )

    # Save all trained models
    joblib.dump(
        trained_models,
        MODELS_DIR / "all_car_price_models.pkl"
    )

    # Save model selection information
    selection_df = comparison_df.head(1).copy()

    selection_df["Best Model"] = best_model_name

    selection_df.to_csv(
        REPORTS_DIR / "model_selection.csv"
    )

    print("\n" + "=" * 40)
    print("BEST MODEL:", best_model_name)
    print("BEST TEST RMSE:", comparison_df.loc[
        best_model_name, "RMSE"
    ])
    print("BEST TEST R2:", comparison_df.loc[
        best_model_name, "R2 Score"
    ])
    print("=" * 40)

    print("\nModel Comparison:")
    print(comparison_df)

    return comparison_df, best_model_name, best_model
