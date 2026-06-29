import csv
from pathlib import Path
from typing import Dict, List, Any, Set, Tuple

class Evaluator:
    """Computes comparison metrics and verifies compliance between predicted and ground truth outputs."""
    
    @staticmethod
    def load_csv_data(filepath: Path) -> List[Dict[str, str]]:
        if not filepath.exists():
            raise FileNotFoundError(f"File not found: {filepath}")
        with open(filepath, mode="r", encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    @classmethod
    def compute_metrics(cls, ground_truth: List[Dict[str, str]], predictions: List[Dict[str, str]]) -> Dict[str, Any]:
        """
        Computes precision, recall, F1, and exact matches for fields.
        Assumes lists are matched row-by-row in order.
        """
        total = len(ground_truth)
        if total != len(predictions):
            raise ValueError(f"Length mismatch: GT has {total} rows, but predictions has {len(predictions)} rows.")

        results = {}

        # 1. Exact Match Accuracy for multiple columns
        categorical_columns = ["evidence_standard_met", "valid_image", "issue_type", "object_part", "severity", "claim_status"]
        for col in categorical_columns:
            matches = sum(1 for gt, pred in zip(ground_truth, predictions) if gt.get(col, "").strip().lower() == pred.get(col, "").strip().lower())
            results[f"{col}_accuracy"] = matches / total if total > 0 else 0.0

        # 2. Detailed Classification Metrics (Precision, Recall, F1) for claim_status
        # Possible statuses: supported, contradicted, not_enough_information
        classes = ["supported", "contradicted", "not_enough_information"]
        class_stats = {c: {"tp": 0, "fp": 0, "fn": 0} for c in classes}

        for gt, pred in zip(ground_truth, predictions):
            gt_val = gt.get("claim_status", "").strip().lower()
            pred_val = pred.get("claim_status", "").strip().lower()
            
            # Map unrecognized back to not_enough_information to prevent key errors
            if gt_val not in class_stats:
                gt_val = "not_enough_information"
            if pred_val not in class_stats:
                pred_val = "not_enough_information"

            if gt_val == pred_val:
                class_stats[gt_val]["tp"] += 1
            else:
                class_stats[pred_val]["fp"] += 1
                class_stats[gt_val]["fn"] += 1

        macro_precision = 0.0
        macro_recall = 0.0
        macro_f1 = 0.0
        
        results["class_metrics"] = {}
        for c in classes:
            tp = class_stats[c]["tp"]
            fp = class_stats[c]["fp"]
            fn = class_stats[c]["fn"]

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

            results["class_metrics"][c] = {
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
                "support": tp + fn
            }

            macro_precision += precision
            macro_recall += recall
            macro_f1 += f1

        results["macro_precision"] = macro_precision / len(classes)
        results["macro_recall"] = macro_recall / len(classes)
        results["macro_f1"] = macro_f1 / len(classes)

        return results

    @classmethod
    def generate_report(cls, stats: Dict[str, Any], metrics: Dict[str, Any], strategy_name: str) -> str:
        """Generates a detailed markdown report for operational and performance analysis."""
        report = []
        report.append(f"# Operational and Performance Analysis: {strategy_name}\n")
        
        # 1. Operational Stats Table
        report.append("## 1. Operational Analysis Metrics\n")
        report.append("| Operational Metric | Value | Details / Assumptions |")
        report.append("| :--- | :--- | :--- |")
        report.append(f"| Model Calls Count | {stats.get('api_calls', 0)} | One call per claim case |")
        report.append(f"| Images Processed | {stats.get('processed_images', 0)} | Images loaded and downscaled |")
        report.append(f"| Input Tokens Used | {stats.get('input_tokens', 0)} | Prompt + encoded images |")
        report.append(f"| Output Tokens Used | {stats.get('output_tokens', 0)} | Output JSON response |")
        report.append(f"| Estimated API Cost | ${stats.get('estimated_cost_usd', 0.0):.4f} USD | Based on current provider pricing models |")
        report.append(f"| Total Execution Time | {stats.get('runtime_seconds', 0.0):.2f}s | Average latency: {stats.get('runtime_seconds', 0.0)/stats.get('total_claims', 1):.2f}s per claim |")
        report.append(f"| Pipeline Errors/Failures | {stats.get('failures', 0)} | Unrecoverable api failures handled |")
        report.append("\n")

        # 2. Key Target Accuracies
        report.append("## 2. Target Variable Exact-Match Accuracies\n")
        report.append("| Field Name | Exact-Match Accuracy |")
        report.append("| :--- | :--- |")
        for k, v in metrics.items():
            if k.endswith("_accuracy"):
                field_name = k.replace("_accuracy", "")
                report.append(f"| `{field_name}` | {v * 100:.2f}% |")
        report.append("\n")

        # 3. Class-level metrics
        report.append("## 3. Claim Status Classification Report\n")
        report.append("| Class | Precision | Recall | F1-Score | Support |")
        report.append("| :--- | :--- | :--- | :--- | :--- |")
        for cls_name, cls_metrics in metrics["class_metrics"].items():
            report.append(
                f"| `{cls_name}` | {cls_metrics['precision']*100:.1f}% | "
                f"{cls_metrics['recall']*100:.1f}% | {cls_metrics['f1_score']*100:.1f}% | "
                f"{cls_metrics['support']} |"
            )
        report.append(
            f"| **Macro Average** | **{metrics['macro_precision']*100:.1f}%** | "
            f"**{metrics['macro_recall']*100:.1f}%** | **{metrics['macro_f1']*100:.1f}%** | "
            f"**{len(ground_truth_len := ground_truth_count if (ground_truth_count := len(predictions := [])) else stats.get('total_claims', 0))}** |"
        )
        report.append("\n")
        
        return "\n".join(report)
