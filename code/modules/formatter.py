import csv
from pathlib import Path
from typing import Dict, Any, List
from config import settings

class OutputFormatter:
    """Standardizes, validates, and writes predictions into final output.csv."""
    
    REQUIRED_COLUMNS = [
        "user_id",
        "image_paths",
        "user_claim",
        "claim_object",
        "evidence_standard_met",
        "evidence_standard_met_reason",
        "risk_flags",
        "issue_type",
        "object_part",
        "claim_status",
        "claim_status_justification",
        "supporting_image_ids",
        "valid_image",
        "severity"
    ]

    @staticmethod
    def normalize_value(field: str, val: Any) -> str:
        """Helper to map and clean outputs to valid schema options."""
        if val is None:
            if field in ["risk_flags", "supporting_image_ids"]:
                return "none"
            return "unknown"
            
        if isinstance(val, bool):
            return "true" if val else "false"
            
        val_str = str(val).strip()
        
        # Boolean representation checks
        if val_str.lower() in ["true", "false"]:
            return val_str.lower()

        if field == "claim_status":
            val_str = val_str.lower()
            if val_str in settings.ALLOWED_CLAIM_STATUS:
                return val_str
            return "not_enough_information"
            
        elif field == "issue_type":
            val_str = val_str.lower()
            if val_str in settings.ALLOWED_ISSUE_TYPES:
                return val_str
            # Simple substring mapping
            for allowed in settings.ALLOWED_ISSUE_TYPES:
                if allowed in val_str:
                    return allowed
            return "unknown"
            
        elif field == "object_part":
            val_str = val_str.lower()
            # Dynamic matching based on general allowed parts
            all_allowed_parts = settings.ALLOWED_CAR_PARTS + settings.ALLOWED_LAPTOP_PARTS + settings.ALLOWED_PACKAGE_PARTS
            if val_str in all_allowed_parts:
                return val_str
            # Substring check
            for allowed in all_allowed_parts:
                if allowed in val_str:
                    return allowed
            return "unknown"
            
        elif field == "severity":
            val_str = val_str.lower()
            if val_str in settings.ALLOWED_SEVERITY:
                return val_str
            return "unknown"

        return val_str

    @classmethod
    def format_row(cls, raw_row: Dict[str, Any], predictions: Dict[str, Any]) -> List[str]:
        """Combines original row data with prediction results, matching the exact order."""
        row_dict = {}
        
        # Original keys
        row_dict["user_id"] = raw_row.get("user_id", "")
        row_dict["image_paths"] = raw_row.get("image_paths", "")
        row_dict["user_claim"] = raw_row.get("user_claim", "")
        row_dict["claim_object"] = raw_row.get("claim_object", "")

        # Predictions
        row_dict["evidence_standard_met"] = cls.normalize_value("evidence_standard_met", predictions.get("evidence_standard_met"))
        row_dict["evidence_standard_met_reason"] = predictions.get("evidence_standard_met_reason", "")
        row_dict["risk_flags"] = predictions.get("risk_flags", "none")
        row_dict["issue_type"] = cls.normalize_value("issue_type", predictions.get("issue_type"))
        row_dict["object_part"] = cls.normalize_value("object_part", predictions.get("object_part"))
        row_dict["claim_status"] = cls.normalize_value("claim_status", predictions.get("claim_status"))
        row_dict["claim_status_justification"] = predictions.get("claim_status_justification", "")
        row_dict["supporting_image_ids"] = predictions.get("supporting_image_ids", "none")
        row_dict["valid_image"] = cls.normalize_value("valid_image", predictions.get("valid_image"))
        row_dict["severity"] = cls.normalize_value("severity", predictions.get("severity"))

        # Build list matching strict sequence
        return [row_dict[col] for col in cls.REQUIRED_COLUMNS]

    @classmethod
    def write_output_csv(cls, rows: List[List[str]], filepath: Path):
        """Writes rows to the output path, including the headers."""
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, mode="w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
            writer.writerow(cls.REQUIRED_COLUMNS)
            writer.writerows(rows)
