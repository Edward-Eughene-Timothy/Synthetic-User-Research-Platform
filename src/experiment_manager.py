import json
from datetime import datetime
from pathlib import Path


def save_experiment(
    product: str,
    num_users: int,
    top_result: str,
    question: str = "What do you expect?",
    features: list[str] | None = None,
    output_dir: str = "data/experiments",
) -> dict:
    """Persist simulation metadata and summary results to a JSON file."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    experiment_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:18]

    experiment = {
        "experiment_id": experiment_id,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "product": product,
        "question": question,
        "features": features or [],
        "number_of_users": num_users,
        "status": "Completed",
        "result": top_result,
    }

    file_path = out_path / f"experiment_{experiment_id}.json"
    with file_path.open("w", encoding="utf-8") as f:
        json.dump(experiment, f, indent=4)

    return experiment


def load_all_experiments(output_dir: str = "data/experiments") -> list[dict]:
    """Load all saved experiment JSON files sorted newest first."""
    out_path = Path(output_dir)
    if not out_path.exists():
        return []

    experiments = []
    for file_path in sorted(out_path.glob("experiment_*.json"), reverse=True):
        with file_path.open("r", encoding="utf-8") as f:
            experiments.append(json.load(f))

    return experiments


if __name__ == "__main__":
    saved = save_experiment(
        product="Online Shopping App",
        num_users=10,
        top_result="Free delivery received the highest average rating (4.2/5)",
        features=["free delivery", "cash on delivery", "AI recommendations"],
    )
    print("Saved experiment:", saved["experiment_id"])
    print("Total stored experiments:", len(load_all_experiments()))
