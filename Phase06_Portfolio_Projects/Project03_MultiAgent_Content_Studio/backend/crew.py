import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_DIR / ".env")
load_dotenv(PROJECT_DIR.parents[1] / ".env")

def default_model() -> str:
    return os.getenv("AMANAI_CHAT_MODEL", "amanai/claude-sonnet-5.5") if os.getenv("AMANAI_API_KEY") else "gpt-4o"

@dataclass
class ContentBrief:
    topic: str
    audience: str
    tone: str
    target_words: int
    primary_keyword: str

def build_crew(brief: ContentBrief, model: str | None = None):
    from crewai import LLM, Agent, Crew, Process, Task
    model = model or default_model()
    if os.getenv("AMANAI_API_KEY"):
        llm = LLM(model=f"openai/{model}", api_key=os.environ["AMANAI_API_KEY"], base_url=os.getenv("AMANAI_BASE_URL", "https://api.amanai.sh/v1"), temperature=.7)
    else:
        llm = LLM(model=f"openai/{model}", api_key=os.environ["OPENAI_API_KEY"], temperature=.7)
    roles = [
        ("Senior Content Researcher", "Create an accurate research brief"),
        ("Expert Content Writer", f"Write a {brief.target_words}-word {brief.tone} article"),
        ("Senior Content Editor", "Improve clarity, accuracy, flow, and audience fit"),
        ("SEO Content Specialist", f"Optimise naturally for {brief.primary_keyword}"),
    ]
    agents = [Agent(role=role, goal=goal, backstory=f"You are a careful {role.lower()}.", llm=llm, verbose=False, allow_delegation=False) for role, goal in roles]
    descriptions = [
        f"Research {brief.topic} for {brief.audience}. Include concepts, facts, misconceptions, and an outline.",
        f"Write the complete article in a {brief.tone} tone using the research brief.",
        "Edit the article for publication quality without changing its intended voice.",
        f"Optimise the article for '{brief.primary_keyword}', add a meta description and SEO report.",
    ]
    outputs = ["Structured research brief", "Complete Markdown article", "Polished article and editor notes", "SEO-optimised article and report"]
    tasks = []
    for index, (description, output, agent) in enumerate(zip(descriptions, outputs, agents)):
        tasks.append(Task(description=description, expected_output=output, agent=agent, context=[tasks[-1]] if tasks else []))
    return Crew(agents=agents, tasks=tasks, process=Process.sequential, verbose=False, memory=False)
