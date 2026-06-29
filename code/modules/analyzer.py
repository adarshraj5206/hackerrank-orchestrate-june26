from typing import Dict, List, Any, Tuple
from config import settings

class PipelineAnalyzer:
    """Analyzes visual evidence sufficiency and aggregates risk profiles."""
    
    @staticmethod
    def evaluate_evidence(
        claim_object: str,
        claimed_part: str,
        claimed_issue: str,
        vlm_data: Dict[str, Any],
        req_checker: Any
    ) -> Tuple[bool, str]:
        """
        Validates if the image set meets minimum image evidence requirements.
        Returns: (evidence_standard_met, evidence_standard_met_reason)
        """
        # Determine issue family for matching
        # (e.g., 'dent' -> 'dent or scratch', 'scratch' -> 'dent or scratch')
        first_issue = [i.strip() for i in claimed_issue.split(",") if i.strip()][0] if claimed_issue else "unknown"
        first_issue = first_issue.lower().strip()
        
        issue_family = first_issue
        if first_issue in ["dent", "scratch"]:
            issue_family = "dent or scratch"
        elif first_issue in ["crack", "broken_part", "missing_part", "glass_shatter"]:
            if claim_object.lower().strip() == "package" and first_issue == "missing_part":
                issue_family = "contents or inner item"
            else:
                issue_family = "crack, broken, or missing part"
        elif first_issue in ["torn_packaging", "crushed_packaging"]:
            issue_family = "crushed, torn, or seal damage"
        elif first_issue in ["water_damage", "stain", "label"]:
            issue_family = "water, stain, or label damage"

        matched_reqs = req_checker.get_requirements_for_claim(claim_object, issue_family)
        
        detected_object = vlm_data.get("detected_object", "other").lower().strip()
        visible_parts = [p.lower().strip() for p in vlm_data.get("visible_parts", [])]
        detected_issues = vlm_data.get("detected_issues", [])

        # 1. Object mismatch check
        if detected_object == "other" or (claim_object.lower() != "all" and detected_object != claim_object.lower()):
            reason = f"The submitted image shows a {detected_object} instead of the claimed {claim_object}."
            return False, reason

        # 2. Check if the claimed part is visible in the image
        claimed_part_normalized = claimed_part.lower().strip()
        
        # Mapping checks for parts
        part_visible = False
        if claimed_part_normalized == "unknown":
            part_visible = len(visible_parts) > 0 and "unknown" not in visible_parts
        else:
            # Check direct match or broad context visibility for multiple parts
            claimed_parts_list = [p.strip() for p in claimed_part_normalized.split(",") if p.strip()]
            part_visible = any(
                any(cp in vp or vp in cp for vp in visible_parts)
                for cp in claimed_parts_list
            )

        # 3. Check if standard is met based on requirements
        if not part_visible:
            reason = f"The claimed {claimed_part} is not visible in the submitted images."
            return False, reason

        # Check visual quality flags
        quality_flags = vlm_data.get("quality_flags", {})
        mismatch_flags = vlm_data.get("mismatch_flags", {})
        
        # If the image is wrong angle or damage is not visible at all
        if mismatch_flags.get("damage_not_visible", False) and not any(issue["issue"] != "none" for issue in detected_issues):
            if quality_flags.get("wrong_angle", False) or quality_flags.get("cropped_or_obstructed", False):
                reason = "Images are too cropped or taken from the wrong angle/distance to verify the claimed damage."
                return False, reason

        # Default standard met statement based on matched requirements
        req_texts = []
        for req in matched_reqs:
            req_texts.append(req.get("minimum_image_evidence", ""))
        
        if req_texts:
            reason = f"The {claimed_part} is visible and the claimed condition can be evaluated. Requirement checked: {req_texts[0]}"
        else:
            reason = f"The claimed part ({claimed_part}) is visible and clear enough to inspect the condition."
            
        return True, reason

    @staticmethod
    def compile_risk_flags(
        vlm_data: Dict[str, Any],
        user_history: Dict[str, Any],
        valid_image: bool
    ) -> str:
        """
        Combines visual quality issues, VLM mismatch markers, authenticity checks, 
        and user risk history into a single semicolon-separated risk string.
        """
        active_flags = []

        # 1. Image processor validity flags
        if not valid_image:
            # If image file itself is corrupted or unreadable
            active_flags.append("manual_review_required")

        # 2. VLM Quality Flags
        quality = vlm_data.get("quality_flags", {})
        for q_flag, active in quality.items():
            if active and q_flag in settings.ALLOWED_RISK_FLAGS:
                active_flags.append(q_flag)

        # 3. VLM Authenticity Flags
        authenticity = vlm_data.get("authenticity_flags", {})
        for a_flag, active in authenticity.items():
            if active and a_flag in settings.ALLOWED_RISK_FLAGS:
                active_flags.append(a_flag)

        # 4. VLM Mismatch Flags
        mismatches = vlm_data.get("mismatch_flags", {})
        for m_flag, active in mismatches.items():
            if active and m_flag in settings.ALLOWED_RISK_FLAGS:
                active_flags.append(m_flag)

        # 5. User History Flags
        history_flags = user_history.get("history_flags", [])
        for h_flag in history_flags:
            if h_flag in settings.ALLOWED_RISK_FLAGS:
                active_flags.append(h_flag)
                
        # Handle duplicate flags and sort
        unique_flags = sorted(list(set(active_flags)))
        
        # Format list as string
        if not unique_flags:
            return "none"
            
        return ";".join(unique_flags)
