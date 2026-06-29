import sys
import time
import argparse
import logging
from pathlib import Path
from typing import Dict, Any, List

# Add code folder to python path to resolve modules correctly
sys.path.append(str(Path(__file__).resolve().parent))

from config import settings
from modules.loader import load_csv_rows, UserHistoryDatabase, EvidenceRequirementsChecker
from modules.parser import parse_transcript
from modules.image_processor import ImageProcessor
from modules.vlm_client import VLMClient
from modules.analyzer import PipelineAnalyzer
from modules.engine import DecisionEngine
from modules.formatter import OutputFormatter

logger = logging.getLogger("PipelineRunner")

def run_pipeline(
    input_csv: Path,
    output_csv: Path,
    use_cot: bool = True,
    vlm_provider: str = None,
    limit: int = None
) -> Dict[str, Any]:
    """Runs the damage claim verification pipeline from end-to-end."""
    
    start_time = time.time()
    
    # 1. Update settings if overridden at runtime
    if vlm_provider:
        settings.VLM_PROVIDER = vlm_provider.lower()
        
    logger.info(f"Starting pipeline on: {input_csv}")
    logger.info(f"Target output: {output_csv}")
    logger.info(f"VLM Provider: {settings.VLM_PROVIDER} (OpenAI Model: {settings.OPENAI_MODEL}, Gemini Model: {settings.GEMINI_MODEL})")
    
    # 2. Load databases
    user_db = UserHistoryDatabase(settings.USER_HISTORY_CSV)
    req_checker = EvidenceRequirementsChecker(settings.EVIDENCE_REQUIREMENTS_CSV)
    
    # 3. Initialize processing agents
    image_processor = ImageProcessor(base_dir=settings.BASE_DIR)
    vlm_client = VLMClient()
    
    # 4. Load input rows
    try:
        rows = load_csv_rows(input_csv)
    except Exception as e:
        logger.error(f"Failed to load input CSV: {e}")
        return {"status": "error", "message": str(e)}
        
    if limit:
        rows = rows[:limit]
        logger.info(f"Limiting execution to the first {limit} rows.")

    total_rows = len(rows)
    logger.info(f"Loaded {total_rows} claims for processing.")
    
    processed_rows = []
    processed_images_count = 0
    failures_count = 0

    # 5. Iterative Pipeline Execution
    from tqdm import tqdm
    for idx, raw_row in enumerate(tqdm(rows, desc="Processing Claims", unit="claim"), start=1):
        user_id = raw_row.get("user_id", "").strip()
        claim_object = raw_row.get("claim_object", "").strip()
        image_paths_raw = raw_row.get("image_paths", "").strip()
        user_claim = raw_row.get("user_claim", "").strip()
        
        logger.info(f"[{idx}/{total_rows}] Processing claim for user {user_id} (Object: {claim_object})")
        
        try:
            # Step A: Dialogue Parsing
            parsed_claim = parse_transcript(user_claim)
            claimed_parts = parsed_claim.get("detected_parts", ["unknown"])
            claimed_issues = parsed_claim.get("detected_issues", ["unknown"])
            
            # Join multiple detected parts/issues with commas to preserve context
            claimed_part = ", ".join(claimed_parts) if claimed_parts else "unknown"
            claimed_issue = ", ".join(claimed_issues) if claimed_issues else "unknown"
            
            # Step B: User Risk Lookup
            user_history = user_db.lookup(user_id)
            
            # Step C: Image loading and preprocessing
            image_meta = image_processor.validate_and_encode(image_paths_raw)
            valid_image = image_meta["valid_image"]
            payloads = image_meta["payloads"]
            processed_images_count += len(payloads)
            
            vlm_data = {}
            
            # Step D: VLM Querying
            if valid_image and payloads:
                vlm_data = vlm_client.query_vlm(
                    image_payloads=payloads,
                    claim_object=claim_object,
                    claimed_part=claimed_part,
                    claimed_issue=claimed_issue,
                    use_cot=use_cot
                )
            else:
                # Fallback if image files are not readable or missing
                logger.warning(f"No valid images for user {user_id}. Using safe fallback values.")
                vlm_data = vlm_client._generate_failsafe(claim_object, claimed_part, claimed_issue)
                # Ensure correct mismatch triggers
                vlm_data["mismatch_flags"]["damage_not_visible"] = True
                vlm_data["detected_issues"] = []

            # Step E: Evidence Suficiency Verification & Risk Compilations
            evidence_standard_met, evidence_standard_met_reason = PipelineAnalyzer.evaluate_evidence(
                claim_object=claim_object,
                claimed_part=claimed_part,
                claimed_issue=claimed_issue,
                vlm_data=vlm_data,
                req_checker=req_checker
            )
            
            risk_flags = PipelineAnalyzer.compile_risk_flags(
                vlm_data=vlm_data,
                user_history=user_history,
                valid_image=valid_image
            )
            
            # Step F: Decision Engine & Severity Scoring
            claim_status, justification, supporting_ids, severity = DecisionEngine.determine_decision(
                claim_object=claim_object,
                claimed_part=claimed_part,
                claimed_issue=claimed_issue,
                evidence_standard_met=evidence_standard_met,
                evidence_standard_met_reason=evidence_standard_met_reason,
                vlm_data=vlm_data,
                risk_flags_str=risk_flags,
                user_history=user_history
            )
            
            # Combine final predictions
            # If VLM detected specific classifications, prioritize them for issue_type / object_part
            vlm_issue = "unknown"
            vlm_part = "unknown"
            if vlm_data.get("detected_issues"):
                vlm_issue = vlm_data["detected_issues"][0].get("issue", "unknown")
                vlm_part = vlm_data["detected_issues"][0].get("part", "unknown")
            elif claim_status == "supported":
                vlm_issue = claimed_issue
                vlm_part = claimed_part
                
            predictions = {
                "evidence_standard_met": evidence_standard_met,
                "evidence_standard_met_reason": evidence_standard_met_reason,
                "risk_flags": risk_flags,
                "issue_type": vlm_issue,
                "object_part": vlm_part,
                "claim_status": claim_status,
                "claim_status_justification": justification,
                "supporting_image_ids": supporting_ids,
                "valid_image": valid_image,
                "severity": severity
            }
            
            # Format row matching target schema
            formatted_row = OutputFormatter.format_row(raw_row, predictions)
            processed_rows.append(formatted_row)
            
        except Exception as e:
            failures_count += 1
            logger.error(f"Critical error processing row {idx} (user: {user_id}): {e}", exc_info=True)
            # Safe pipeline recovery row
            failsafe_predictions = {
                "evidence_standard_met": False,
                "evidence_standard_met_reason": f"System execution failure: {str(e)}",
                "risk_flags": "manual_review_required",
                "issue_type": "unknown",
                "object_part": "unknown",
                "claim_status": "not_enough_information",
                "claim_status_justification": "Automated pipeline encountered a runtime error.",
                "supporting_image_ids": "none",
                "valid_image": False,
                "severity": "unknown"
            }
            formatted_row = OutputFormatter.format_row(raw_row, failsafe_predictions)
            processed_rows.append(formatted_row)

    # 6. Write final predictions CSV
    OutputFormatter.write_output_csv(processed_rows, output_csv)
    
    elapsed_time = time.time() - start_time
    logger.info(f"Pipeline finished processing in {elapsed_time:.2f} seconds.")
    
    # 7. Summary metrics
    # Estimate cost: OpenAI gpt-4o ($5/M input, $15/M output), Google Gemini 1.5 Flash ($0.075/M input, $0.30/M output)
    pricing = {
        "openai": {"input": 5.0, "output": 15.0},
        "gemini": {"input": 0.075, "output": 0.30}
    }
    provider_pricing = pricing.get(settings.VLM_PROVIDER.lower(), {"input": 0.0, "output": 0.0})
    est_cost = (vlm_client.input_tokens_used / 1_000_000.0 * provider_pricing["input"]) + \
               (vlm_client.output_tokens_used / 1_000_000.0 * provider_pricing["output"])

    stats = {
        "status": "success",
        "runtime_seconds": elapsed_time,
        "total_claims": total_rows,
        "processed_images": processed_images_count,
        "api_calls": vlm_client.model_calls_count,
        "input_tokens": vlm_client.input_tokens_used,
        "output_tokens": vlm_client.output_tokens_used,
        "estimated_cost_usd": est_cost,
        "failures": failures_count
    }
    
    logger.info("=== Pipeline Run Statistics ===")
    logger.info(f"Processed claims: {stats['total_claims']} (Failures: {stats['failures']})")
    logger.info(f"Model calls:      {stats['api_calls']} ({settings.VLM_PROVIDER})")
    logger.info(f"Tokens consumed:  Input: {stats['input_tokens']}, Output: {stats['output_tokens']}")
    logger.info(f"Estimated cost:   ${stats['estimated_cost_usd']:.4f} USD")
    logger.info(f"Total Runtime:    {stats['runtime_seconds']:.2f} seconds")
    logger.info("==============================")
    
    return stats

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Damage Claims Verification Pipeline Runner")
    parser.add_argument("--sample", action="store_true", help="Run on sample_claims.csv instead of claims.csv")
    parser.add_argument("--provider", type=str, choices=["openai", "gemini"], help="Override VLM API provider")
    parser.add_argument("--no-cot", action="store_true", help="Disable VLM chain of thought reasoning")
    parser.add_argument("--limit", type=int, help="Limit number of rows processed")
    args = parser.parse_args()
    
    # Configure logs
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    
    input_file = settings.SAMPLE_CLAIMS_CSV if args.sample else settings.CLAIMS_CSV
    output_file = settings.BASE_DIR / "output.csv"
    
    run_pipeline(
        input_csv=input_file,
        output_csv=output_file,
        use_cot=not args.no_cot,
        vlm_provider=args.provider,
        limit=args.limit
    )
