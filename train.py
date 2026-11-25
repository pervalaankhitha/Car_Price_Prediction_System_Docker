from src.data_ingestion import load_data, dataset_info
from src.feature_engineering import clean_data, get_features_and_target
from src.data_preprocessing import split_data
from src.model_building import train_models
from src.model_evaluation import evaluate_models


def main():
    # 1. Load dataset
    df = load_data()

    # 2. Display dataset information
    dataset_info(df)

    # 3. Clean data
    df = clean_data(df)

    # 4. Prepare features and target
    X, y = get_features_and_target(df)

    # 5. Split into training and testing sets
    X_train, X_test, y_train, y_test = split_data(X, y)

    # 6. Train models
    trained_models = train_models(X_train, y_train)

    # 7. Evaluate models and save results
    comparison_df, best_model_name, best_model = evaluate_models(
        trained_models,
        X_train,
        X_test,
        y_train,
        y_test
    )

    print("\nProject completed successfully!")
    print("Best model:", best_model_name)


if __name__ == "__main__":
    main()
