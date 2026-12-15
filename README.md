# AI Career Intelligence Agent

A Python-based GenAI application that compares a candidate profile with a job description and generates career-preparation guidance.

## Features

- Extracts key skills and responsibilities from a job description.
- Compares stated candidate skills with role requirements.
- Identifies matching, transferable, and missing/unproven skills.
- Suggests truthful resume improvements.
- Generates likely interview questions and answer guidance.

## Technology

- Python
- Gemini API
- LangChain (`langchain-google-genai`)
- LangGraph
- Gradio

## Workflow

1. `analyze_requirements`: analyzes the job description.
2. `evaluate_candidate`: compares the candidate profile with the extracted requirements.
3. `generate_recommendations`: creates resume suggestions and interview preparation guidance.

The three steps are connected as a LangGraph StateGraph.

## Setup (Windows PowerShell)

Open a terminal in this project folder.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks virtual-environment activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Configure Gemini

1. Copy `.env.example` and name the copy `.env`.
2. Open `.env`.
3. Replace `your_gemini_api_key_here` with your own Gemini API key.
4. Keep the key private. Never upload `.env` to GitHub.

```dotenv
GOOGLE_API_KEY=your_actual_key
GEMINI_MODEL=gemini-2.5-flash
```

Use a Gemini model name currently available to your Google AI Studio/API account. If the model shown above is unavailable, replace it with an available model.

## Run

```powershell
python app/main.py
```

Open the local Gradio URL printed in the terminal (usually `http://127.0.0.1:7860`).

## Test

Try a real job description and a truthful candidate profile. Check whether:
- The required skills reflect the job description.
- The candidate comparison does not invent experience.
- Recommendations are relevant and realistic.

## Important

This is a prototype for career preparation, not an automated hiring or eligibility decision system. Model outputs can be inaccurate and should be reviewed.

Do not claim features as completed until you have run and tested them.
