import json
import re
import time
import logging
from typing import Dict, List, Any, Optional
from config import settings, prompts

# Configure logger
logger = logging.getLogger("VLMClient")
logging.basicConfig(level=logging.INFO)

class VLMClient:
    """Client class to interact with OpenAI or Google Gemini VLM APIs."""
    
    def __init__(self):
        self.provider = settings.VLM_PROVIDER.lower()
        self.openai_client = None
        
        # Track usage stats globally for operational analysis
        self.input_tokens_used = 0
        self.output_tokens_used = 0
        self.model_calls_count = 0
        
        self._initialize_clients()

    def _initialize_clients(self):
        """Lazy initialization of client packages."""
        if self.provider == "openai":
            if not settings.OPENAI_API_KEY:
                logger.warning("OPENAI_API_KEY is not set in settings or environment. OpenAI client will not be initialized.")
            else:
                import openai
                self.openai_client = openai.OpenAI(api_key=settings.OPENAI_API_KEY)

        elif self.provider == "gemini":
            if not settings.GEMINI_API_KEY:
                logger.warning("GEMINI_API_KEY is not set in settings or environment.")
            import google.generativeai as genai
            genai.configure(api_key=settings.GEMINI_API_KEY)
        else:
            logger.error(f"Unsupported VLM provider: {self.provider}")

    def query_vlm(
        self,
        image_payloads: List[Dict[str, Any]],
        claim_object: str,
        claimed_part: str,
        claimed_issue: str,
        use_cot: bool = True
    ) -> Dict[str, Any]:
        """
        Sends the images and parsed claim metadata to the configured VLM.
        Supports retries and fallback to default structured outputs on failure.
        """
        # Check if keys are configured, fail fast to prevent hanging on retries if not
        if self.provider == "openai" and not settings.OPENAI_API_KEY:
            logger.error("OPENAI_API_KEY is not set. Skipping API calls and returning fail-safe default values.")
            return self._generate_failsafe(claim_object, claimed_part, claimed_issue)

        elif self.provider == "gemini" and not settings.GEMINI_API_KEY:
            logger.error("GEMINI_API_KEY is not set. Skipping API calls and returning fail-safe default values.")
            return self._generate_failsafe(claim_object, claimed_part, claimed_issue)

        self.model_calls_count += 1
        
        # Format prompts
        system_prompt = prompts.VLM_SYSTEM_PROMPT.format(claim_object=claim_object)
        if not use_cot:
            # Modify system prompt to skip CoT
            system_prompt = system_prompt.replace(
                '"chain_of_thought_reasoning": "Step-by-step visual analysis of the object, parts, and damage visible in each image. Compare the visual details against the user\'s claim.",\n', 
                ""
            )
            
        image_ids_str = "; ".join([p["id"] for p in image_payloads])
        user_prompt = prompts.VLM_USER_PROMPT.format(
            claim_object=claim_object,
            claimed_part=claimed_part,
            claimed_issue=claimed_issue,
            image_ids=image_ids_str
        )

        response_text = ""
        
        # API execution with exponential backoff retries
        for attempt in range(settings.MAX_RETRIES):
            try:
                if self.provider == "openai":
                    response_text = self._call_openai(system_prompt, user_prompt, image_payloads)

                elif self.provider == "gemini":
                    response_text = self._call_gemini(system_prompt, user_prompt, image_payloads)
                else:
                    raise ValueError(f"Unknown VLM provider: {self.provider}")
                
                # Try to parse the response as JSON
                parsed_json = self._extract_json(response_text)
                if parsed_json:
                    return parsed_json
                else:
                    raise ValueError("Failed to extract valid JSON from VLM response")
                    
            except Exception as e:
                wait_time = (2 ** attempt) + (time.time() % 1.0)  # exponential backoff with jitter
                logger.warning(f"VLM attempt {attempt+1} failed: {e}. Retrying in {wait_time:.2f}s...")
                if attempt < settings.MAX_RETRIES - 1:
                    time.sleep(wait_time)
                else:
                    logger.error("VLM maximum retries reached. Returning fail-safe default values.")
                    
        # Return fallback failure dict conforming to schema
        return self._generate_failsafe(claim_object, claimed_part, claimed_issue)

    def _call_openai(self, system_prompt: str, user_prompt: str, image_payloads: List[Dict[str, Any]]) -> str:
        """Call OpenAI chat completion API with base64 images."""
        if not self.openai_client:
            # Attempt to initialize in case the API key was added at runtime
            import openai
            self.openai_client = openai.OpenAI(api_key=settings.OPENAI_API_KEY)
            
        content = [{"type": "text", "text": user_prompt}]
        
        for payload in image_payloads:
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:{payload['mime_type']};base64,{payload['base64']}"
                }
            })
            
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content}
        ]
        
        response = self.openai_client.chat.completions.create(
            model=settings.OPENAI_MODEL,
            messages=messages,
            temperature=settings.TEMPERATURE,
            max_tokens=settings.MAX_TOKENS,
            timeout=settings.TIMEOUT
        )
        
        # Track token usage if returned
        if response.usage:
            self.input_tokens_used += response.usage.prompt_tokens
            self.output_tokens_used += response.usage.completion_tokens
            
        return response.choices[0].message.content


    def _call_gemini(self, system_prompt: str, user_prompt: str, image_payloads: List[Dict[str, Any]]) -> str:
        """Call Google Gemini API with images."""
        import google.generativeai as genai
        import base64
        
        model = genai.GenerativeModel(
            model_name=settings.GEMINI_MODEL,
            system_instruction=system_prompt
        )
        
        contents = [user_prompt]
        for payload in image_payloads:
            contents.append({
                "mime_type": payload["mime_type"],
                "data": base64.b64decode(payload["base64"])
            })
            
        generation_config = genai.types.GenerationConfig(
            temperature=settings.TEMPERATURE,
            max_output_tokens=settings.MAX_TOKENS,
        )
        
        response = model.generate_content(
            contents,
            generation_config=generation_config
        )
        
        if response.usage_metadata:
            self.input_tokens_used += response.usage_metadata.prompt_token_count
            self.output_tokens_used += response.usage_metadata.candidates_token_count
            
        return response.text

    def _extract_json(self, text: str) -> Optional[Dict[str, Any]]:
        """Helper to extract a JSON block from the text response, supporting markdown formatting."""
        # Try finding standard JSON markdown code block
        match = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL)
        if match:
            json_str = match.group(1)
        else:
            # Try finding the outer-most curly braces
            match_curly = re.search(r"(\{.*\})", text, re.DOTALL)
            if match_curly:
                json_str = match_curly.group(1)
            else:
                json_str = text
                
        try:
            cleaned_json = json.loads(json_str.strip())
            return cleaned_json
        except Exception as e:
            logger.debug(f"JSON parsing error: {e}. Raw content attempted: {json_str}")
            return None

    def _generate_failsafe(self, claim_object: str, claimed_part: str, claimed_issue: str) -> Dict[str, Any]:
        """Generates a safe fallback dictionary if VLM calls fail."""
        return {
            "chain_of_thought_reasoning": "Fallback reason: VLM communication failed.",
            "detected_object": "other",
            "visible_parts": ["unknown"],
            "detected_issues": [
                {
                    "part": "unknown",
                    "issue": "unknown",
                    "severity": "unknown",
                    "supporting_image_ids": ["none"]
                }
            ],
            "quality_flags": {
                "blurry_image": False,
                "cropped_or_obstructed": False,
                "low_light_or_glare": False,
                "wrong_angle": False
            },
            "authenticity_flags": {
                "possible_manipulation": False,
                "non_original_image": False,
                "text_instruction_present": False
            },
            "mismatch_flags": {
                "wrong_object": True,
                "wrong_object_part": True,
                "damage_not_visible": True,
                "claim_mismatch": True
            }
        }
