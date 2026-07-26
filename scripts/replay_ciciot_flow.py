from __future__ import annotations

import argparse
import json
import sys

from security_xgboost.dataset_replay import replay_attack_label


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Replay one CICIoT2023 flow by label and predict with the saved XGBoost model.")
    parser.add_argument("--label", required=True, help="Attack label, for example DDoS-ICMP_Fragmentation or Mirai-udpplain.")
    parser.add_argument("--split", default="test", choices=["test", "validation", "train"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = replay_attack_label(args.label, split=args.split, random_state=args.seed)
    compact = {
        "source_mode": result["source_mode"],
        "source_path": result["source_path"],
        "row_index": result["row_index"],
        "dataset_ground_truth": result["dataset_ground_truth"],
        "dataset_attack_group": result["dataset_attack_group"],
        "model_prediction": result["model_prediction"],
        "model_confidence": result["model_confidence"],
        "is_correct": result["is_correct"],
        "risk_level": result["risk_level"],
        "risk_score": result["risk_score"],
        "risk_warnings": result["risk_warnings"],
        "top_predictions": result["top_predictions"],
        "top_model_features": result["top_model_features"],
        "abnormal_features": result["abnormal_features"],
        "recommendation": result["recommendation"],
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
