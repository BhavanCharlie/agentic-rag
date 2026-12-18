"""Generates agentic_rag.ipynb from the cell sources below.

Edit the cells here and re-run `python build_notebook.py` to regenerate the notebook.
"""
import json
from pathlib import Path

cells = []


def md(src: str):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": src.strip("\n")})


def code(src: str):
    cells.append({
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": src.strip("\n"),
    })


# ---------------------------------------------------------------------------
md(r"""
# Agentic RAG: Router–Retriever System with PDF and Web Search Tools

This notebook builds a multi-agent **Agentic RAG** system with **CrewAI**:

| Agent | Role | Tools |
|---|---|---|
| **Router Agent** | Reads the question and picks a retrieval path: `pdf`, `web` or `llm` (direct generation). Rewrites the question into a search query. | none (pure reasoning) |
| **Retriever Agent** | Runs the selected tool, reads the evidence and writes a grounded answer that cites its sources. | `PDFSearchTool` (crewai_tools) **or** `TavilySearchResults` (LangChain) |

```
                 ┌──────────────────────┐
  question ───►  │     Router Agent     │  → RouteDecision {route, reasoning, search_query}
                 └──────────┬───────────┘
                            │  @router (CrewAI Flow)
          ┌─────────────────┼──────────────────┐
          ▼                 ▼                  ▼
   route = "pdf"      route = "web"       route = "llm"
 Retriever Agent    Retriever Agent     Retriever Agent
 + PDFSearchTool    + Tavily search     (no tool)
          │  NOT_FOUND_IN_PDF ─► web fallback  │
          └─────────────────┬──────────────────┘
                            ▼
                    grounded answer + sources
                            │
                 TraceLogger → logs/trace_*.jsonl → tables & charts
```

**Knowledge base (PDF):** the course dataset `trasformer_research_paper-dataset.pdf`, the Transformer paper *Attention Is All You Need* (Vaswani et al., 2017).
Questions about the Transformer architecture, its training setup and its results go to the PDF; current events go to the web.
""")

md("""
## 1. Setup

Install dependencies once (already done if you created the venv from `requirements.txt`):

```bash
pip install -r requirements.txt
```

Then copy `.env.example` to `.env` and set `OPENAI_API_KEY` and `TAVILY_API_KEY`.
""")

code(r"""
import os, re, json, time, uuid, logging, warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional, Type


from dotenv import load_dotenv
from pydantic import BaseModel, Field, PrivateAttr

warnings.filterwarnings("ignore")
load_dotenv()

missing = [k for k in ("OPENAI_API_KEY", "TAVILY_API_KEY") if not os.getenv(k)]
if missing:
    raise EnvironmentError(f"Missing keys: {missing}. Copy .env.example to .env and fill them in.")

MODEL = os.getenv("OPENAI_MODEL_NAME", "gpt-4o-mini")
PROJECT_DIR = Path.cwd()
DATA_DIR = PROJECT_DIR / "data"
LOG_DIR = PROJECT_DIR / "logs"
DATA_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)
print(f"Model: {MODEL}")
""")

md("""
## 2. Knowledge base: the course dataset PDF

The course dataset `trasformer_research_paper-dataset.pdf` is copied into `data/`.
""")

code(r"""
from pypdf import PdfReader

PDF_PATH = DATA_DIR / "trasformer_research_paper-dataset.pdf"
assert PDF_PATH.exists(), f"Put the course dataset PDF at {PDF_PATH}"

reader = PdfReader(str(PDF_PATH))
print(f"{PDF_PATH.name}: {len(reader.pages)} pages, {PDF_PATH.stat().st_size / 1e6:.2f} MB")
print(reader.pages[0].extract_text()[:300])
""")

md("""
## 3. Interaction logging (reasoning trace)

`TraceLogger` records every event in a run as one JSON line:

* **`route_decision`**: the Router's structured output (route, reasoning, rewritten query)
* **`tool_call` / `tool_result` / `tool_error`**: every tool invocation, from CrewAI's event bus (tool name, input, output)
* **`agent_step`**: each agent's final answer, from CrewAI's `step_callback`
* **`task_complete`**: each finished task from `task_callback`
* **`grounding_check`**: whether every quote in a PDF answer appears in what the PDF tool returned
* **`flow_*` / `fallback`**: orchestration events from the Flow itself

Events go to `logs/trace_<timestamp>.jsonl` and also to a Python `logging` file (`logs/agentic_rag.log`).
""")

code(r"""
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.FileHandler(LOG_DIR / "agentic_rag.log"), logging.StreamHandler()],
    force=True,
)
for noisy in ("httpx", "httpcore", "openai", "urllib3", "chromadb", "LiteLLM"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
log = logging.getLogger("agentic_rag")


def _clip(value, n=600):
    s = value if isinstance(value, str) else repr(value)
    return s if len(s) <= n else s[:n] + " …"


class TraceLogger:
    # Collects structured trace events for every question run.

    def __init__(self, log_dir: Path):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = log_dir / f"trace_{stamp}.jsonl"
        self.events: list[dict] = []
        self.run_id: Optional[str] = None
        self.question: Optional[str] = None

    def start_run(self, question: str) -> str:
        self.run_id = uuid.uuid4().hex[:8]
        self.question = question
        self.log("Flow", "flow_start", question=question)
        return self.run_id

    def log(self, agent: str, event: str, **data):
        rec = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "t": time.time(),
            "run_id": self.run_id,
            "question": self.question,
            "agent": agent,
            "event": event,
            **{k: _clip(v) for k, v in data.items()},
        }
        self.events.append(rec)
        with self.path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        log.info("[%s] %-15s %-14s %s", self.run_id, agent, event,
                 _clip(json.dumps({k: rec[k] for k in data}), 200))

    # CrewAI callbacks ------------------------------------------------------
    def step_callback_for(self, agent_name: str):
        # Returns a step_callback bound to one agent name.
        def _cb(step):
            # CrewAI passes AgentAction (tool call), ToolResult or AgentFinish objects.
            kind = type(step).__name__
            self.log(
                agent_name, "agent_step",
                step_type=kind,
                thought=getattr(step, "thought", "") or "",
                tool=getattr(step, "tool", "") or "",
                tool_input=getattr(step, "tool_input", "") or "",
                observation=getattr(step, "result", "") or getattr(step, "output", "") or "",
            )
        return _cb

    ROLE_NAMES = {"Query Router": "Router Agent", "Retriever": "Retriever Agent"}

    def task_callback(self, output):
        role = str(getattr(output, "agent", "?")).strip()
        self.log(
            self.ROLE_NAMES.get(role, role), "task_complete",
            task=getattr(output, "name", None) or _clip(getattr(output, "description", ""), 120),
            output=getattr(output, "raw", str(output)),
        )


tracer = TraceLogger(LOG_DIR)
tracer.tool_outputs = {}   # run_id -> full (unclipped) tool outputs, used by the grounding check


# CrewAI event bus: tool calls ----------------------------------------------
# step_callback only reports each agent's final answer, so tool calls are
# captured from CrewAI's event bus, which fires on every tool invocation.
from crewai.events import crewai_event_bus
from crewai.events.types.tool_usage_events import (
    ToolUsageStartedEvent, ToolUsageFinishedEvent, ToolUsageErrorEvent,
)


def _agent_name(event) -> str:
    role = (event.agent_role or "").strip()
    return TraceLogger.ROLE_NAMES.get(role, role or "?")


@crewai_event_bus.on(ToolUsageStartedEvent)
def _on_tool_started(source, event):
    tracer.log(_agent_name(event), "tool_call", tool=event.tool_name, tool_input=event.tool_args)


@crewai_event_bus.on(ToolUsageFinishedEvent)
def _on_tool_finished(source, event):
    tracer.tool_outputs.setdefault(tracer.run_id, []).append(str(event.output))
    tracer.log(_agent_name(event), "tool_result", tool=event.tool_name, observation=event.output)


@crewai_event_bus.on(ToolUsageErrorEvent)
def _on_tool_error(source, event):
    tracer.log(_agent_name(event), "tool_error", tool=event.tool_name, error=event.error)


print("Trace file:", tracer.path)
""")

md("""
## 4. Tools

* **PDF search:** `crewai_tools.PDFSearchTool` chunks the PDF, embeds the chunks with OpenAI embeddings into a local vector store, and returns the most similar chunks for a query.
* **Web search:** LangChain's `TavilySearchResults`, wrapped in a CrewAI `BaseTool` so the agent can call it like any other CrewAI tool. The wrapper returns each result's URL with its content, so the agent can cite URLs.
""")

code(r"""
from crewai.tools import BaseTool
from crewai_tools import PDFSearchTool
from langchain_community.tools.tavily_search import TavilySearchResults

pdf_search_tool = PDFSearchTool(pdf=str(PDF_PATH))


class WebSearchInput(BaseModel):
    query: str = Field(..., description="A concise web search query.")


class TavilyWebSearchTool(BaseTool):
    name: str = "web_search"
    description: str = (
        "Searches the live web with Tavily and returns the top results as JSON "
        "(url, content). Use for recent events, news or facts not in the PDF."
    )
    args_schema: Type[BaseModel] = WebSearchInput
    _tavily: TavilySearchResults = PrivateAttr()

    def __init__(self, max_results: int = 5, **kwargs):
        super().__init__(**kwargs)
        self._tavily = TavilySearchResults(max_results=max_results)

    def _run(self, query: str) -> str:
        results = self._tavily.invoke({"query": query})
        if isinstance(results, str):  # Tavily returns an error string on failure
            return results
        return json.dumps(
            [{"url": r.get("url"), "content": r.get("content")} for r in results], indent=2
        )


web_search_tool = TavilyWebSearchTool(max_results=5)

# Quick smoke test of both tools (also shows what the Retriever will see)
print(_clip(pdf_search_tool.run(query="What is multi-head attention?"), 400))
print("---")
print(_clip(web_search_tool.run(query="CrewAI latest release"), 400))
""")

md("""
## 5. Agents and tasks

**Router Agent:** has no tools. It returns a typed `RouteDecision` (via `output_pydantic`), so the Flow can branch on a field instead of parsing free text.

**Retriever Agent:** the Flow builds it with **only the tool the Router chose**. This keeps the routing decision binding: the Retriever cannot ignore the Router and call a different tool. For the `pdf` path it must reply `NOT_FOUND_IN_PDF` when the chunks don't contain the answer, which triggers a web fallback.
""")

code(r"""
from crewai import Agent, Task, Crew, Process, LLM

llm = LLM(model=MODEL, temperature=0)

PDF_SCOPE = (
    "The PDF knowledge base is the paper 'Attention Is All You Need' (Vaswani et al., 2017). "
    "It covers the Transformer architecture: encoder/decoder stacks, scaled dot-product and "
    "multi-head attention, positional encodings, position-wise feed-forward layers, training "
    "setup (WMT 2014 data, hardware, Adam optimizer, learning-rate schedule, regularization), "
    "results (BLEU on EN-DE and EN-FR translation, English constituency parsing) and model variations."
)


class RouteDecision(BaseModel):
    route: Literal["pdf", "web", "llm"] = Field(
        ..., description="pdf = answer is in the PDF; web = needs current/external info; llm = general knowledge or a task needing no retrieval"
    )
    reasoning: str = Field(..., description="One or two sentences explaining the choice")
    search_query: str = Field(..., description="The question rewritten as a focused search query for the chosen tool")


router_agent = Agent(
    role="Query Router",
    goal="Classify each question and choose the single best retrieval path: pdf, web or llm.",
    backstory=(
        "You are the dispatcher of a research assistant. You know exactly what is in the "
        f"local knowledge base. {PDF_SCOPE} You send questions about that paper to 'pdf'. "
        "You send questions about recent events, prices, people, releases or anything after "
        "2017 or outside the paper to 'web'. You send small talk, definitions of common "
        "words, arithmetic, translation, or writing tasks that need no sources to 'llm'."
    ),
    llm=llm,
    allow_delegation=False,
    verbose=True,
    step_callback=tracer.step_callback_for("Router Agent"),
)

route_task = Task(
    name="route_question",
    description=(
        "Question: {question}\n\n"
        "Decide which retrieval path answers this question best (pdf, web or llm). "
        "Explain why, and rewrite the question as a focused search query."
    ),
    expected_output="A RouteDecision with route, reasoning and search_query.",
    agent=router_agent,
    output_pydantic=RouteDecision,
)

RETRIEVER_INSTRUCTIONS = {
    "pdf": (
        "You MUST call the PDF search tool before answering; never answer from memory. "
        "Search several times with different phrasings if the first results are weak. "
        "Answer ONLY from the retrieved passages. Cite them as "
        "'Source: Attention Is All You Need (PDF)' and include one short quote in double "
        "quotes that is copied word for word from the tool output (do not paraphrase "
        "inside the quotes). If the passages do not contain the answer, reply with "
        "exactly NOT_FOUND_IN_PDF."
    ),
    "web": (
        "Use the web_search tool. Answer ONLY from the search results. Prefer the most "
        "recent and authoritative sources and list every URL you used under 'Sources:'."
    ),
    "llm": (
        "No retrieval is needed. Answer directly and concisely from general knowledge, "
        "and end with 'Source: model knowledge (no retrieval)'."
    ),
}


def build_retriever(route: str) -> tuple[Agent, Task]:
    tools = {"pdf": [pdf_search_tool], "web": [web_search_tool], "llm": []}[route]
    agent = Agent(
        role="Retriever",
        goal="Retrieve evidence with the assigned tool and write an accurate, source-grounded answer.",
        backstory=(
            "You are a careful research analyst. You never invent facts: every claim in your "
            "answer must be supported by the evidence you retrieved, and you always cite sources."
        ),
        tools=tools,
        llm=llm,
        allow_delegation=False,
        max_iter=6,
        verbose=True,
        step_callback=tracer.step_callback_for("Retriever Agent"),
    )
    task = Task(
        name=f"retrieve_{route}",
        description=(
            "Original question: {question}\n"
            "Search query chosen by the Router: {search_query}\n"
            "Retrieval path: " + route + "\n\n" + RETRIEVER_INSTRUCTIONS[route]
        ),
        expected_output="A concise answer (3-8 sentences) followed by its sources.",
        agent=agent,
    )
    return agent, task
""")

md("""
## 6. Orchestration with a CrewAI Flow

A CrewAI **Flow** connects the two agents:

1. `route_question` (`@start`) runs the Router crew and stores the `RouteDecision` in the Flow state.
2. `dispatch` (`@router`) returns `"pdf"`, `"web"` or `"llm"`, and only the matching listener runs.
3. Each retrieval listener builds a Retriever with the matching tool and runs it.
4. `finalize` (`@listen(or_(...))`) records the final answer. The `pdf` path falls back to `web` when the PDF does not contain the answer.

The state is a typed Pydantic model, so every hand-off between agents is explicit.
""")

code(r"""
from crewai.flow.flow import Flow, start, router, listen, or_


class RAGState(BaseModel):
    question: str = ""
    route: str = ""
    route_reasoning: str = ""
    search_query: str = ""
    retrieval_path: str = ""   # path that actually produced the answer (may differ after fallback)
    grounded: str = "n/a"      # pdf path only: did every quote match the retrieved passages?
    answer: str = ""


def run_retriever(route: str, state: RAGState) -> str:
    agent, task = build_retriever(route)
    crew = Crew(agents=[agent], tasks=[task], process=Process.sequential,
                task_callback=tracer.task_callback, verbose=False)
    tracer.log("Retriever Agent", "retrieval_start", route=route, search_query=state.search_query)
    result = crew.kickoff(inputs={"question": state.question, "search_query": state.search_query})
    return result.raw.strip()


SUPPORT_THRESHOLD = 0.75   # share of a quote's word trigrams that must appear in the evidence
SOURCE_TITLES = {"attention is all you need"}


def _norm(text: str) -> str:
    # Lower-case, drop LaTeX commands and punctuation, and collapse whitespace,
    # so PDF line breaks and maths formatting don't break matching.
    text = re.sub(r"\\[a-zA-Z]+", " ", text)
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def _trigrams(words: list[str]) -> set[str]:
    return {" ".join(words[i:i + 3]) for i in range(len(words) - 2)}


def quote_support(quote: str, evidence_trigrams: set[str]) -> float:
    # 1.0 = every word trigram of the quote is in the evidence (verbatim); low = paraphrase or invented.
    fragments = [f for f in re.split(r"\.\.\.|…", quote) if len(f.split()) >= 3]  # allow "..." elisions
    grams = set().union(*(_trigrams(_norm(f).split()) for f in fragments)) if fragments else set()
    return len(grams & evidence_trigrams) / len(grams) if grams else 0.0


def grounding_check(answer: str) -> dict:
    # Checks that every quoted phrase in a PDF answer is backed by what the PDF tool returned.
    evidence = _norm(" ".join(tracer.tool_outputs.get(tracer.run_id, [])))
    evidence_trigrams = _trigrams(evidence.split())
    quotes = [q for q in re.findall(r'"([^"]{12,})"', answer) if _norm(q) not in SOURCE_TITLES]
    scores = {q: round(quote_support(q, evidence_trigrams), 2) for q in quotes}
    unverified = [q for q, s in scores.items() if s < SUPPORT_THRESHOLD]
    result = {
        "tool_called": bool(evidence),
        "quotes": len(quotes),
        "support_scores": list(scores.values()),
        "unverified": unverified,
        "grounded": bool(evidence) and bool(quotes) and not unverified,
    }
    tracer.log("Flow", "grounding_check", **result)
    return result


class AgenticRAGFlow(Flow[RAGState]):

    @start()
    def route_question(self):
        crew = Crew(agents=[router_agent], tasks=[route_task], process=Process.sequential,
                    task_callback=tracer.task_callback, verbose=False)
        result = crew.kickoff(inputs={"question": self.state.question})
        decision: RouteDecision = result.pydantic
        self.state.route = decision.route
        self.state.route_reasoning = decision.reasoning
        self.state.search_query = decision.search_query
        tracer.log("Router Agent", "route_decision", route=decision.route,
                   reasoning=decision.reasoning, search_query=decision.search_query)

    @router(route_question)
    def dispatch(self):
        return self.state.route

    @listen("pdf")
    def answer_from_pdf(self):
        answer = run_retriever("pdf", self.state)
        if "NOT_FOUND_IN_PDF" in answer:
            tracer.log("Flow", "fallback", from_route="pdf", to_route="web",
                       reason="Retriever found no supporting passage in the PDF")
            self.state.retrieval_path = "pdf→web"
            answer = run_retriever("web", self.state)
        else:
            self.state.retrieval_path = "pdf"
            self.state.grounded = "yes" if grounding_check(answer)["grounded"] else "NO"
        self.state.answer = answer

    @listen("web")
    def answer_from_web(self):
        self.state.retrieval_path = "web"
        self.state.answer = run_retriever("web", self.state)

    @listen("llm")
    def answer_direct(self):
        self.state.retrieval_path = "llm"
        self.state.answer = run_retriever("llm", self.state)

    @listen(or_(answer_from_pdf, answer_from_web, answer_direct))
    def finalize(self):
        tracer.log("Flow", "flow_end", route=self.state.route,
                   retrieval_path=self.state.retrieval_path, grounded=self.state.grounded,
                   answer=self.state.answer)
        return self.state.answer


def ask(question: str) -> dict:
    # Runs one question through the Router → Retriever flow and returns the final state.
    tracer.start_run(question)
    flow = AgenticRAGFlow()
    t0 = time.time()
    flow.kickoff(inputs={"question": question})
    s = flow.state
    return {
        "run_id": tracer.run_id,
        "question": question,
        "route": s.route,
        "retrieval_path": s.retrieval_path,
        "grounded": s.grounded,
        "route_reasoning": s.route_reasoning,
        "search_query": s.search_query,
        "answer": s.answer,
        "seconds": round(time.time() - t0, 1),
    }
""")

md("""
The Flow's graph can be exported as an interactive HTML diagram. CrewAI renders it into a temp folder, so the cell copies it to `flow_diagram/crewai_flow.html`. Open that file in a browser to see the router branches.
""")

code(r"""
import shutil

try:
    tmp_html = Path(AgenticRAGFlow().plot("crewai_flow.html", show=False))
    FLOW_DIR = PROJECT_DIR / "flow_diagram"
    shutil.copytree(tmp_html.parent, FLOW_DIR, dirs_exist_ok=True)  # html + its css/js
    print("Saved", FLOW_DIR / tmp_html.name)
except Exception as e:  # plotting is optional
    print("Flow plot skipped:", e)
""")

md("""
## 7. Demo

The demo questions cover every path:

* **PDF:** two questions about the Transformer paper
* **Web:** two questions about events after the paper was published
* **LLM:** one task that needs no retrieval
* **Fallback:** one question that sounds like it is about the paper but isn't answered in it, so the `pdf` path should fall back to `web`
""")

code(r"""
from IPython.display import Markdown, display

DEMO_QUESTIONS = [
    "What BLEU score did the big Transformer model achieve on the WMT 2014 English-to-German translation task?",
    "Why does the Transformer scale the dot products by 1/sqrt(d_k) in scaled dot-product attention?",
    "Who won the 2026 FIFA World Cup final?",
    "What is the latest stable release of the CrewAI Python framework?",
    "Translate 'Attention is all you need' into French.",
    "How many citations does the paper 'Attention Is All You Need' have today?",
]

results = []
for q in DEMO_QUESTIONS:
    r = ask(q)
    results.append(r)
    display(Markdown(
        f"### Q: {q}\n"
        f"**Route:** `{r['route']}` → **path used:** `{r['retrieval_path']}`  ·  grounded: `{r['grounded']}`  ·  {r['seconds']} s  \n"
        f"**Router reasoning:** {r['route_reasoning']}  \n"
        f"**Search query:** `{r['search_query']}`\n\n"
        f"{r['answer']}\n\n---"
    ))
""")

md("""
### Try your own question
""")

code(r"""
r = ask("What optimizer and learning-rate schedule were used to train the Transformer?")
display(Markdown(f"**Route:** `{r['route']}` → `{r['retrieval_path']}`\n\n{r['answer']}"))
""")

md("""
## 8. Reasoning trace

### 8.1 Run summary
""")

code(r"""
import pandas as pd

pd.set_option("display.max_colwidth", 120)
summary = pd.DataFrame(results)[["run_id", "question", "route", "retrieval_path", "grounded", "search_query", "seconds"]]
summary
""")

md("""
### 8.2 Full event log

Each row is one logged interaction, either between agents or between an agent and a tool.
""")

code(r"""
trace = pd.DataFrame(tracer.events)
cols = ["run_id", "agent", "event", "route", "tool", "tool_input", "reasoning", "observation", "grounded", "output"]
trace_view = trace[[c for c in cols if c in trace.columns]].fillna("")
trace_view.head(60)
""")

md("""
### 8.3 Per-question narrative

A readable account of what each agent contributed to each question:
""")

code(r"""
def narrate(run_id: str) -> str:
    ev = [e for e in tracer.events if e["run_id"] == run_id]
    lines = [f"#### {ev[0]['question']}"]
    for e in ev:
        a, k = e["agent"], e["event"]
        if k == "route_decision":
            lines.append(f"1. **Router Agent** chose **`{e['route']}`**: {e['reasoning']} (query: `{e['search_query']}`)")
        elif k == "retrieval_start":
            lines.append(f"1. **Flow** handed the question to the **Retriever Agent** with the `{e['route']}` tool")
        elif k == "tool_call":
            lines.append(f"1. **{a}** called `{e['tool']}` with `{_clip(e['tool_input'], 120)}`")
        elif k == "tool_error":
            lines.append(f"1. **{a}**: tool `{e['tool']}` failed: {_clip(e['error'], 150)}")
        elif k == "grounding_check":
            status = "all quotes found in the retrieved passages" if e["grounded"] == "True" else f"NOT grounded (tool called: {e['tool_called']}, unverified quotes: {e['unverified']})"
            lines.append(f"1. **Grounding check**: {status}")
        elif k == "fallback":
            lines.append(f"1. **Flow** fell back from `{e['from_route']}` to `{e['to_route']}`: {e['reason']}")
        elif k == "flow_end":
            lines.append(f"1. **Final answer** via `{e['retrieval_path']}`: {_clip(e['answer'], 250)}")
    return "\n".join(lines)


for rid in summary["run_id"]:
    display(Markdown(narrate(rid)))
""")

md("""
### 8.4 Visualizations

* **Left:** how many questions went to each route, and which path actually answered them
* **Right:** a swim-lane timeline of agent activity for each question
""")

code(r"""
import matplotlib.pyplot as plt

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [1, 2.2]})

# Routes chosen vs. paths that produced the answer
counts = pd.DataFrame({
    "router decision": summary["route"].value_counts(),
    "answer path": summary["retrieval_path"].value_counts(),
}).fillna(0)
counts.plot.bar(ax=ax1, color=["#4C72B0", "#DD8452"], rot=0)
ax1.set_title("Routing decisions")
ax1.set_ylabel("questions")

# Swim-lane timeline: one row per question, colored by agent
colors = {"Router Agent": "#4C72B0", "Retriever Agent": "#55A868", "Flow": "#8172B2"}
markers = {"route_decision": "D", "tool_call": "o", "tool_result": ".", "task_complete": "s",
           "retrieval_start": ">", "fallback": "X", "grounding_check": "*",
           "flow_start": "|", "flow_end": "|"}
for i, rid in enumerate(summary["run_id"]):
    ev = trace[trace["run_id"] == rid]
    t0 = ev["t"].min()
    ax2.hlines(i, 0, ev["t"].max() - t0, color="#ddd", lw=6, zorder=0)
    for _, e in ev.iterrows():
        ax2.scatter(e["t"] - t0, i, color=colors.get(e["agent"], "grey"),
                    marker=markers.get(e["event"], "o"), s=60, zorder=2)
ax2.set_yticks(range(len(summary)))
ax2.set_yticklabels([f"{r.route}→{r.retrieval_path}: {r.question[:38]}…" for r in summary.itertuples()], fontsize=8)
ax2.invert_yaxis()
ax2.set_xlabel("seconds since question received")
ax2.set_title("Agent activity timeline")
for name, c in colors.items():
    ax2.scatter([], [], color=c, label=name)
for name, m in [("route decision", "D"), ("tool call", "o"), ("task done", "s"), ("grounding check", "*"), ("fallback", "X")]:
    ax2.scatter([], [], color="black", marker=m, label=name)
ax2.legend(loc="lower right", fontsize=8)

plt.tight_layout()
plt.savefig(LOG_DIR / "trace_overview.png", dpi=120)
plt.show()
""")

code(r"""
print("Trace log :", tracer.path)
print("App log   :", LOG_DIR / "agentic_rag.log")
print("Events    :", len(tracer.events))
""")

md("""
## 9. Conclusions

* The **Router** returns a typed decision (`RouteDecision`), and the Flow's `@router` branches on it deterministically. The routing step is inspectable and easy to test.
* The **Retriever** only receives the tool the Router chose, and must cite its sources or report `NOT_FOUND_IN_PDF`, which triggers a web fallback.
* Every decision, tool call and task output is in `logs/trace_*.jsonl`, and section 8 turns it into tables, a per-question narrative and a timeline.

See `README.md` for the architecture, the design rationale, and the challenges and trade-offs.
""")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3 (agentic-rag)", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
out = Path(__file__).parent / "agentic_rag.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print(f"Wrote {out} ({len(cells)} cells)")
