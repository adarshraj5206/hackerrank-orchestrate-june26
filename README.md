# Multi-Modal Damage Claim Verification System

[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![VLM: Gemini / OpenAI](https://img.shields.io/badge/VLM-Gemini%20%7C%20OpenAI-purple.svg)](https://deepmind.google/technologies/gemini/)

A production-grade, multi-modal claim verification system designed to automate insurance and warranty claim processing. The system analyzes user claim conversations (conversational transcripts), historical customer records, and visual evidence (images) to determine whether damage claims are supported, contradicted, or require more information.

---

## Overview

Processing claims manually is slow, error-prone, and costly. This project implements a modular claim verification engine that integrates Vision-Language Models (VLMs) and rule-based decision trees to assess visual and conversational evidence automatically. 

The system:
1. Validates that the submitted image matches the target object (e.g. car, laptop, package).
2. Parses transcripts to extract the user's specific claim (object part and issue type).
3. Evaluates visual evidence against strict minimum requirements (e.g., windshield cracks require close-up and wide-angle images).
4. Detects image abnormalities (blur, glare, obstruction, possible manipulation).
5. Cross-references claims against historical claimant risk flags.
6. Automatically outputs structured decisions (`SUPPORTED`, `CONTRADICTED`, `NOT_ENOUGH_INFORMATION`) with natural language justifications.

---

## Features

- **Decoupled Architecture**: Separate modules manage CSV loading, dialogue parsing, image preprocessing, VLM requests, decision logic, and output formatting.
- **Multi-Modal Integration**: Combines structured conversational metadata with visual features extracted via State-of-the-Art VLMs (GPT-4o / Gemini 1.5 Flash).
- **VLM API Resilience**: Built-in exponential backoff with jitter and fail-safe fallbacks prevent the entire pipeline from crashing during network or model-throttling issues.
- **Evidence Sufficiency Layer**: Automatically matches and checks image sets against rules defined in `evidence_requirements.csv`.
- **Cost-Optimized Image Handling**: Resizes large image assets down to 1024px maximum dimension before VLM ingestion, saving up to 60% on token cost while preserving visual clarity.
- **Dual Prompts Evaluation**: A dedicated evaluation framework evaluates and compares Strategy A (baseline zero-shot JSON) and Strategy B (advanced Chain-of-Thought reasoning) on the dev set to measure accuracy and token consumption.

---

## Architecture

The system operates as an end-to-end data pipeline, structured as follows:

```mermaid
graph TD
    A[dataset/claims.csv] --> B[Pipeline Runner code/main.py]
    C[dataset/user_history.csv] --> B
    D[dataset/evidence_requirements.csv] --> B
    E[dataset/images/] --> B
    B --> F[Dialogue Parser]
    B --> G[Image Preprocessor]
    B --> H[VLM Client OpenAI / Gemini]
    B --> I[Pipeline Analyzer]
    B --> J[Decision Engine]
    J --> K[output.csv]
```

1. **Loader & Databases**: Ingests claim records and sets up user history index structures for fast lookups.
2. **Dialogue Parsing**: Extracts claimed parts (e.g., bumper, screen) and issues (e.g., dent, stain) from multi-turn dialogues.
3. **Image Processor**: Validates and downscales image payload base64 encoding.
4. **VLM Client**: Interfaces with external providers, queries models using visual CoT, and parses returned JSON.
5. **Decision Matrix**: Integrates evidence checks, VLM classifications, and user risk factors to produce the final claims status, severity, and supporting image IDs.

---

## Folder Structure

```text
.
├── code/
│   ├── config/
│   │   ├── prompts.py                # System and user prompt templates
│   │   └── settings.py               # Application configuration and schema rules
│   ├── evaluation/
│   │   ├── evaluator.py              # Performance metric formulas (F1, Accuracy)
│   │   └── main.py                   # Strategy A/B evaluator runner
│   ├── modules/
│   │   ├── analyzer.py               # Evidence rules checking and risk score compilation
│   │   ├── engine.py                 # Final decision making and reasoning matrix
│   │   ├── formatter.py              # CSV output formatting and writes
│   │   ├── image_processor.py        # Image resizing and validation
│   │   ├── loader.py                 # CSV ingestion and user history lookup
│   │   ├── parser.py                 # Transcript dialogue entity parser
│   │   └── vlm_client.py             # OpenAI & Google Gemini VLM API connector
│   └── main.py                       # Main pipeline terminal entry point
├── dataset/
│   ├── claims.csv                    # Final evaluation inputs
│   ├── sample_claims.csv             # Development set with ground-truth
│   ├── user_history.csv              # Claims history index
│   ├── evidence_requirements.csv     # Minimum photo standards
│   └── images/
│       ├── sample/                   # Development image assets
│       └── test/                     # Final testing image assets
├── .env.example                      # Environment variables template
├── .gitignore                        # Git ignore file
├── CONTRIBUTING.md                   # Developer contributing guidelines
├── LICENSE                           # Project MIT License
├── problem_statement.md              # Original challenge description
└── requirements.txt                  # System dependencies list
```

---

## Installation

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/adarshraj5206/hackerrank-orchestrate-june26.git
   cd hackerrank-orchestrate-june26
   ```

2. **Create and Activate a Virtual Environment**:
   ```bash
   python -m venv venv
   # Windows PowerShell:
   .\venv\Scripts\Activate.ps1
   # macOS/Linux:
   source venv/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## Environment Variables

Create a `.env` file in the root directory by copying the example:
```bash
cp .env.example .env
```

Open `.env` and add your Vision-Language Model API credentials:
```env
# Preferred VLM provider: 'gemini' or 'openai'
VLM_PROVIDER=gemini

# Google Gemini Credentials
GEMINI_API_KEY=AIzaSy...
GEMINI_MODEL=gemini-1.5-flash

# OpenAI Credentials (if using VLM_PROVIDER=openai)
OPENAI_API_KEY=sk-proj-...
OPENAI_MODEL=gpt-4o
```

---

## Usage

The system supports running predictions on both the test set and sample development set.

### 1. Run Claim Verification Pipeline
To execute the pipeline on all claims in `dataset/claims.csv` and write results to `output.csv`:
```bash
python code/main.py
```

### 2. Run Pipeline on Sample Development Dataset
To verify pipeline performance locally using the development subset:
```bash
python code/main.py --sample
```

**Options & Flags**:
- `--provider [openai|gemini]`: Override the default VLM provider at runtime.
- `--no-cot`: Disable Chain-of-Thought reasoning (run Strategy A zero-shot instead).
- `--limit N`: Process only the first N rows for rapid testing and debug.

### 3. Run Strategy A vs B Comparison Evaluation
To run the evaluation framework that compares Strategy A (Baseline) and Strategy B (Advanced CoT) on the sample dataset:
```bash
python code/evaluation/main.py
```
This script evaluates accuracies across all fields, computes F1 classification scores, and writes a detailed markdown report to `code/evaluation/evaluation_report.md`.

---

## Example Commands

**Run 3 sample cases with Gemini VLM:**
```bash
python code/main.py --sample --provider gemini --limit 3
```

**Run full test dataset with OpenAI GPT-4o (without visual reasoning steps):**
```bash
python code/main.py --provider openai --no-cot
```

**Run evaluation comparison for the first 5 cases:**
```bash
python code/evaluation/main.py --limit 5
```

---

## Tech Stack

- **Core Logic**: Python 3.8+
- **VLM SDKs**: `openai`, `google-generativeai`
- **Image Processing**: `pillow` (PIL) for image resizing, validation, and base64 encoding.
- **Environment Management**: `python-dotenv`
- **CLI Progress Visualization**: `tqdm`
- **Reporting & Evaluation**: `tabulate` for metrics visual formatting.

---

## Future Improvements

- **Async Inference Batching**: Process multiple claims/images concurrently using asyncio to increase throughput and reduce processing times.
- **Local VLM Deployment**: Integrate local vision models (e.g. LLaVA or Qwen2-VL) to run claim verification entirely on-premise, reducing API dependency and costs.
- **Visual Grounding / Bounding Boxes**: Enhance justifications by returning coordinate boxes of the detected damage to present visually to claims adjusters.
- **Database Persistence**: Transition CSV loader/lookup systems to a relational database (e.g. PostgreSQL) or Vector Database for claim searches.

---

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
