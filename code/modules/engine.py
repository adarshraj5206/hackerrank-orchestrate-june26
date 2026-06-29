from typing import Dict, List, Any, Tuple
from config import settings

class DecisionEngine:
    """Computes the final verification decision, justifications, and severity."""
    
    @staticmethod
    def determine_decision(
        claim_object: str,
        claimed_part: str,
        claimed_issue: str,
        evidence_standard_met: bool,
        evidence_standard_met_reason: str,
        vlm_data: Dict[str, Any],
        risk_flags_str: str,
        user_history: Dict[str, Any]
    ) -> Tuple[str, str, str, str]:
        """
        Processes VLM observations and returns:
        (claim_status, claim_status_justification, supporting_image_ids, severity)
        """
        detected_object = vlm_data.get("detected_object", "other").lower().strip()
        visible_parts = [p.lower().strip() for p in vlm_data.get("visible_parts", [])]
        detected_issues = vlm_data.get("detected_issues", [])
        mismatch_flags = vlm_data.get("mismatch_flags", {})
        quality_flags = vlm_data.get("quality_flags", {})
        authenticity_flags = vlm_data.get("authenticity_flags", {})

        # Base parsed variables
        claimed_part_normalized = claimed_part.lower().strip()
        claimed_issue_normalized = claimed_issue.lower().strip()

        # 1. NOT ENOUGH INFORMATION
        if not evidence_standard_met:
            justification = f"The evidence standard was not met: {evidence_standard_met_reason}"
            if mismatch_flags.get("wrong_object", False) or detected_object == "other":
                justification = f"The submitted image shows a {detected_object} instead of the claimed {claim_object}, providing insufficient evidence."
            return "not_enough_information", justification, "none", "unknown"

        # Check for wrong object (contradiction)
        if mismatch_flags.get("wrong_object", False) or (claim_object.lower() != "all" and detected_object != claim_object.lower() and detected_object != "other"):
            justification = f"The image shows a different object ({detected_object}) than the claimed {claim_object}, contradicting the claim."
            return "contradicted", justification, "none", "low" if len(detected_issues) > 0 else "none"

        # 2. CONTRADICTED
        # Find if there is a severe mismatch or direct contradiction
        is_contradicted = False
        contradiction_reason = ""
        
        # Check claim mismatch (e.g. user claimed severe damage but VLM says scratch, or user claimed scratch but VLM says broken bumper)
        if mismatch_flags.get("claim_mismatch", False):
            is_contradicted = True
            contradiction_reason = "The visual damage type or severity contradicts the user's claim description."

        # Check if the correct part is shown but has no damage whatsoever (and user claimed it did)
        if mismatch_flags.get("damage_not_visible", False) or (claimed_part_normalized in visible_parts and not any(issue["issue"] != "none" for issue in detected_issues)):
            is_contradicted = True
            contradiction_reason = f"The images show the claimed {claimed_part} but do not reveal any visible damage."

        # Check if VLM found a completely different issue type on a different part than claimed
        # e.g. claimed hood scratch but only shows front bumper broken
        if mismatch_flags.get("wrong_object_part", False) and not any(claimed_part_normalized in issue["part"] for issue in detected_issues if issue["issue"] != "none"):
            is_contradicted = True
            contradiction_reason = f"The damage shown in the image is on a different part of the object, not on the claimed {claimed_part}."

        if is_contradicted:
            # Gather any visible issues for contradiction explanation
            visible_desc = []
            supporting_ids = set()
            for issue in detected_issues:
                if issue["issue"] != "none" and issue["issue"] != "unknown":
                    visible_desc.append(f"{issue['issue']} on {issue['part']}")
                    for img_id in issue.get("supporting_image_ids", []):
                        if img_id != "none":
                            supporting_ids.add(img_id)
            
            visible_str = ", ".join(visible_desc) if visible_desc else "no visible damage"
            justification = f"{contradiction_reason} Visually, we observe {visible_str}."
            if "user_history_risk" in risk_flags_str:
                justification += " User history also shows prior claim risks."
                
            supporting_ids_str = ";".join(sorted(list(supporting_ids))) if supporting_ids else "img_1"  # default to first image showing the object
            
            # Determine severity for the contradicted claim (what is visually present)
            severity = "none"
            if detected_issues:
                # Get max severity from detected issues
                severity_ranks = {"none": 0, "unknown": 1, "low": 2, "medium": 3, "high": 4}
                max_rank = 0
                for issue in detected_issues:
                    rank = severity_ranks.get(issue.get("severity", "none").lower(), 0)
                    if rank > max_rank:
                        max_rank = rank
                        severity = issue.get("severity", "none").lower()
            
            return "contradicted", justification, supporting_ids_str, severity

        # 3. SUPPORTED
        # Find matches for the claimed part and issue in the VLM detected issues list
        matching_issues = []
        for issue in detected_issues:
            vlm_part = issue.get("part", "").lower().strip()
            vlm_issue = issue.get("issue", "").lower().strip()
            
            # Check if part matches claimed part (allow comma-separated list of parts)
            claimed_parts_list = [p.strip() for p in claimed_part_normalized.split(",") if p.strip()]
            part_matches = (claimed_part_normalized == "unknown") or any(cp in vlm_part or vlm_part in cp for cp in claimed_parts_list)
            
            # Check if issue matches claimed issue (allow comma-separated list of issues)
            claimed_issues_list = [i.strip() for i in claimed_issue_normalized.split(",") if i.strip()]
            issue_matches = (claimed_issue_normalized == "unknown") or any(ci in vlm_issue or vlm_issue in ci for ci in claimed_issues_list)
            
            # Special logic for general mapping
            if not issue_matches:
                for ci in claimed_issues_list:
                    if ci in ["broken_part", "missing_part"] and vlm_issue in ["broken_part", "missing_part"]:
                        issue_matches = True
                        break
                
            if part_matches and issue_matches and vlm_issue != "none" and vlm_issue != "unknown":
                matching_issues.append(issue)

        if matching_issues:
            # We found matching issues!
            supporting_ids = set()
            max_severity = "none"
            severity_ranks = {"none": 0, "unknown": 1, "low": 2, "medium": 3, "high": 4}
            max_rank = 0
            
            for mi in matching_issues:
                for img_id in mi.get("supporting_image_ids", []):
                    if img_id != "none":
                        supporting_ids.add(img_id)
                rank = severity_ranks.get(mi.get("severity", "none").lower(), 0)
                if rank > max_rank:
                    max_rank = rank
                    max_severity = mi.get("severity", "none").lower()
                    
            supporting_ids_str = ";".join(sorted(list(supporting_ids))) if supporting_ids else "img_1"
            
            justification = f"The image set supports the claim because {claimed_issue_normalized} is visible on the {claimed_part_normalized}."
            if "user_history_risk" in risk_flags_str:
                justification += " User history has prior risks, but visual evidence supports the claim."
            else:
                justification += " The user history does not add risk."
                
            return "supported", justification, supporting_ids_str, max_severity

        # Fallback supported logic if VLM didn't classify it perfectly but no mismatch flags are set
        # i.e., VLM describes damage but didn't match the exact words
        default_supporting = "img_1"
        if vlm_data.get("detected_issues"):
            all_ids = set()
            for issue in vlm_data["detected_issues"]:
                for img_id in issue.get("supporting_image_ids", []):
                    if img_id != "none":
                        all_ids.add(img_id)
            if all_ids:
                default_supporting = ";".join(sorted(list(all_ids)))

        justification = f"The submitted images support the claim by showing visible signs of damage to the {claimed_part_normalized}."
        
        # Determine fallback severity
        fallback_severity = "unknown"
        if detected_issues:
            severity_ranks = {"none": 0, "unknown": 1, "low": 2, "medium": 3, "high": 4}
            max_rank = 0
            for issue in detected_issues:
                rank = severity_ranks.get(issue.get("severity", "none").lower(), 0)
                if rank > max_rank:
                    max_rank = rank
                    fallback_severity = issue.get("severity", "none").lower()
                    
        return "supported", justification, default_supporting, fallback_severity
