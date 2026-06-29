import csv
from pathlib import Path
from typing import Dict, List, Any, Optional

def load_csv_rows(filepath: Path) -> List[Dict[str, str]]:
    """Generic CSV loader using standard library csv module."""
    if not filepath.exists():
        raise FileNotFoundError(f"CSV file not found at: {filepath}")
    
    rows = []
    with open(filepath, mode="r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Clean up keys and values (strip whitespace and extra quotes)
            cleaned_row = {k.strip(): v.strip() if v else "" for k, v in row.items() if k}
            rows.append(cleaned_row)
    return rows

class UserHistoryDatabase:
    """In-memory cache and lookup helper for user claim history risk context."""
    def __init__(self, filepath: Path):
        self.filepath = filepath
        self.db: Dict[str, Dict[str, Any]] = {}
        self.load()

    def load(self):
        try:
            rows = load_csv_rows(self.filepath)
            for r in rows:
                user_id = r.get("user_id", "").strip()
                if not user_id:
                    continue
                
                # Parse numeric values with defaults
                past_count = int(r.get("past_claim_count", "0"))
                accept = int(r.get("accept_claim", "0"))
                review = int(r.get("manual_review_claim", "0"))
                rejected = int(r.get("rejected_claim", "0"))
                last_90 = int(r.get("last_90_days_claim_count", "0"))
                
                # Split flags
                flags_str = r.get("history_flags", "none")
                flags = [f.strip() for f in flags_str.split(";") if f.strip() and f.strip() != "none"]
                
                self.db[user_id] = {
                    "user_id": user_id,
                    "past_claim_count": past_count,
                    "accept_claim": accept,
                    "manual_review_claim": review,
                    "rejected_claim": rejected,
                    "last_90_days_claim_count": last_90,
                    "history_flags": flags,
                    "history_summary": r.get("history_summary", "")
                }
        except Exception as e:
            # Fallback if file load fails
            print(f"Warning: Failed to load user history from {self.filepath}: {e}")

    def lookup(self, user_id: str) -> Dict[str, Any]:
        """Lookup user risk history. Returns a default context for unknown/new users."""
        user_id = user_id.strip()
        if user_id in self.db:
            return self.db[user_id]
        
        # Default for new users
        return {
            "user_id": user_id,
            "past_claim_count": 0,
            "accept_claim": 0,
            "manual_review_claim": 0,
            "rejected_claim": 0,
            "last_90_days_claim_count": 0,
            "history_flags": [],
            "history_summary": "New user with no prior claim history"
        }

class EvidenceRequirementsChecker:
    """Checks and matches minimum image evidence requirements by object and issue family."""
    def __init__(self, filepath: Path):
        self.filepath = filepath
        self.requirements: List[Dict[str, str]] = []
        self.load()

    def load(self):
        try:
            self.requirements = load_csv_rows(self.filepath)
        except Exception as e:
            print(f"Warning: Failed to load evidence requirements from {self.filepath}: {e}")

    def get_requirements_for_claim(self, claim_object: str, issue_family: str) -> List[Dict[str, str]]:
        """
        Filters requirements that apply to the current claim_object and issue family.
        Matching is case-insensitive.
        """
        matched = []
        claim_object_lower = claim_object.lower().strip()
        issue_lower = issue_family.lower().strip()

        for req in self.requirements:
            req_object = req.get("claim_object", "").lower().strip()
            req_applies = req.get("applies_to", "").lower().strip()

            # Check if object matches ('all' matches any object)
            object_matches = (req_object == "all") or (req_object == claim_object_lower)
            
            # Check if issue family matches or if it is a general rule
            # E.g., 'dent or scratch' matches 'dent' or 'scratch'
            # 'crushed, torn, or seal damage' matches 'torn_packaging', 'crushed_packaging', etc.
            issue_matches = False
            if req_applies == "general claim review" or req_applies == "reviewability" or req_applies == "multi-image rows":
                issue_matches = True
            else:
                # Token matching check (e.g. if 'dent' is in 'dent or scratch')
                words_in_applies = [w.strip(",").strip() for w in req_applies.replace("or", " ").replace("and", " ").split()]
                # Check direct substring or word match
                issue_matches = any(w in issue_lower or issue_lower in w for w in words_in_applies)

            if object_matches and issue_matches:
                matched.append(req)
                
        return matched
