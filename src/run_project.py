from data_preprocessing import save_clean_data
from eda import create_eda_figures
from train_model import train_and_evaluate


def main() -> None:
    print("1/3 Cleaning data...")
    cleaned = save_clean_data()
    print(f"Cleaned rows: {len(cleaned):,}")

    print("2/3 Creating EDA figures...")
    create_eda_figures()

    print("3/3 Training and evaluating models...")
    metrics = train_and_evaluate()
    print(metrics.to_string(index=False))
    print("Project run completed.")


if __name__ == "__main__":
    main()
