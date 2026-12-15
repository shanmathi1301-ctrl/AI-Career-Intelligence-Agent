import os
from typing import TypedDict

import gradio as gr
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END

# Load environment variables from the project root.
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(ROOT_DIR, ".env"))

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

class CareerState(TypedDict, total=False):
    job_title: str
    job_description: str
    candidate_profile: str
    requirements_analysis: str
    skill_gap_analysis: str
    career_recommendations: str

def get_model():
    if not GOOGLE_API_KEY:
        raise ValueError(
            "GOOGLE_API_KEY is missing. Add your Gemini API key to the .env file."
        )
    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=GOOGLE_API_KEY,
        temperature=0.2,
    )

def response_text(result) -> str:
    content = getattr(result, "content", result)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(content)

def analyze_requirements(state: CareerState) -> CareerState:
    prompt = f"""
You are a practical technical recruitment analyst.
Analyze the job below. Extract:
1. Required technical skills
2. Important responsibilities
3. Expected experience and knowledge
4. Key keywords an applicant should understand

Do not invent requirements that are not supported by the description.
Job title: {state['job_title']}
Job description:
{state['job_description']}
"""
    result = get_model().invoke(prompt)
    return {"requirements_analysis": response_text(result)}

def evaluate_candidate(state: CareerState) -> CareerState:
    prompt = f"""
You are a fair skills-gap analyst. Compare the candidate profile with the
job requirements analysis below.

Return:
1. Skills that clearly match
2. Partially matching or transferable skills
3. Missing or unproven skills
4. A short evidence-based fit summary

Do not assume the candidate has skills that are not stated. Do not produce
a numeric hiring score.

JOB REQUIREMENTS ANALYSIS:
{state['requirements_analysis']}

CANDIDATE PROFILE:
{state['candidate_profile']}
"""
    result = get_model().invoke(prompt)
    return {"skill_gap_analysis": response_text(result)}

def generate_recommendations(state: CareerState) -> CareerState:
    prompt = f"""
You are a career coach. Based only on the information below, produce:
1. Three practical resume improvement suggestions
2. A short list of skills the candidate should prioritize learning
3. Five likely interview questions for this role
4. Concise sample answer guidance for each question

Keep advice realistic. Never recommend adding skills or experience the
candidate does not actually have.

JOB TITLE: {state['job_title']}

REQUIREMENTS:
{state['requirements_analysis']}

CANDIDATE COMPARISON:
{state['skill_gap_analysis']}
"""
    result = get_model().invoke(prompt)
    return {"career_recommendations": response_text(result)}

def build_workflow():
    graph = StateGraph(CareerState)
    graph.add_node("analyze_requirements", analyze_requirements)
    graph.add_node("evaluate_candidate", evaluate_candidate)
    graph.add_node("generate_recommendations", generate_recommendations)

    graph.add_edge(START, "analyze_requirements")
    graph.add_edge("analyze_requirements", "evaluate_candidate")
    graph.add_edge("evaluate_candidate", "generate_recommendations")
    graph.add_edge("generate_recommendations", END)
    return graph.compile()

career_agent = build_workflow()

def run_analysis(job_title, job_description, candidate_profile):
    job_title = (job_title or "").strip()
    job_description = (job_description or "").strip()
    candidate_profile = (candidate_profile or "").strip()

    if not job_title or not job_description or not candidate_profile:
        return (
            "Please enter the job title, job description, and candidate profile.",
            "",
            "",
        )

    try:
        result = career_agent.invoke({
            "job_title": job_title,
            "job_description": job_description,
            "candidate_profile": candidate_profile,
        })
        return (
            result.get("requirements_analysis", "No result generated."),
            result.get("skill_gap_analysis", "No result generated."),
            result.get("career_recommendations", "No result generated."),
        )
    except Exception as exc:
        return (f"Analysis failed: {exc}", "", "")

with gr.Blocks(title="AI Career Intelligence Agent") as demo:
    gr.Markdown(
        """
        # AI Career Intelligence Agent
        Analyze a job description against a candidate profile using a
        multi-step **LangGraph** workflow powered by **Gemini**.

        Enter truthful information. The results are guidance, not a hiring decision.
        """
    )

    with gr.Row():
        with gr.Column():
            job_title = gr.Textbox(
                label="Job title",
                placeholder="e.g. Generative AI Analyst",
            )
            job_description = gr.Textbox(
                label="Job description",
                lines=10,
                placeholder="Paste the job description here...",
            )
            candidate_profile = gr.Textbox(
                label="Candidate skills / resume summary",
                lines=8,
                placeholder="Paste your skills, projects, education, and experience...",
            )
            analyze_button = gr.Button("Analyze my profile", variant="primary")

    gr.Markdown("## Analysis results")
    requirements_output = gr.Markdown(label="Job requirements")
    skills_output = gr.Markdown(label="Skill gap analysis")
    recommendations_output = gr.Markdown(label="Career recommendations")

    analyze_button.click(
        fn=run_analysis,
        inputs=[job_title, job_description, candidate_profile],
        outputs=[requirements_output, skills_output, recommendations_output],
    )

if __name__ == "__main__":
    demo.launch()
