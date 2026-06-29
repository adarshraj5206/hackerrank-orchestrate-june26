# Damage Claims Verification System

A production-grade claim verification system that analyzes claim transcripts, historical user records, and image evidence to determine whether visual evidence supports or contradicts damage claims.

## 1. System Architecture

The pipeline processes input claims through several decoupled stages:
1. **CSV Ingestion**: Robustly loads claims and matches claimant profiles against `user_history.csv` without using heavy dependencies like pandas.
2. **Dialogue Parsing**: Analyzes conversational turns, handles Spanish/Hindi translations, and extracts specific claimed object parts and damage types.
3. **Image Loading & Validation**: Checks file paths, filters out corrupted images, and resizes large files to 1024px maximum dimension to prevent unnecessary API token costs.
4. **VLM Integration**: Interfaces with OpenAI (`gpt-4o`) or Google Gemini (`gemini-1.5-flash`) with built-in rate-limit retries (exponential backoff with jitter) and handles failsafe fallbacks on complete timeouts.
5. **Rules Verification & Decision Matrix**: Verifies evidence against requirements from `evidence_requirements.csv`, aggregates risk flags, and determines if a claim is `supported`, `contradicted`, or `not_enough_information` with clear image-grounded text justifications.

---

## 2. Setup Instructions

### Environment Setup
Create a `.env` file in the project root directory and add your API keys:
```env
OPENAI_API_KEY=your_openai_api_key_here
# OR
GEMINI_API_KEY=your_gemini_api_key_here

# Optional Configurations
VLM_PROVIDER=gemini # or 'openai'
OPENAI_MODEL=gpt-4o
GEMINI_MODEL=gemini-1.5-flash
```

### Installation
Run pip to install the required packages:
```bash
pip install -r code/requirements.txt
```

---

## 3. How to Run

### Run Inference on Test Set
To process all claims in `dataset/claims.csv` and write results to the root `output.csv` (using final configuration):
```bash
python code/main.py
```

### Run on Sample Set
To verify the pipeline on the development sample set:
```bash
python code/main.py --sample
```

Options:
* `--provider [openai|gemini]`: Override the default VLM provider.
* `--no-cot`: Run without Chain-of-Thought (CoT) visual reasoning.
* `--limit N`: Limit execution to the first N rows for rapid testing.

### Run Comparative Evaluation
To run both Strategy A (Baseline) and Strategy B (Advanced CoT) on the sample dataset, compute accuracies, F1 scores, and write the operational report:
```bash
python code/evaluation/main.py
```

---

## 4. Key Operational Features
* **Exponential Backoff**: Resilient to API rate limits (HTTP 429) using random jitter and retries.
* **Failsafe Defaulting**: If VLM completely fails after retries, the pipeline continues gracefully, populating fallback values for the failed case rather than crashing.
* **Image Downscaling**: Reduces image dimensions down to a maximum of 1024px, saving ~40-60% on input token costs while preserving sufficient resolution for detailed damage inspection.
