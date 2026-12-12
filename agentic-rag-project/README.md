# Agentic RAG: Router–Retriever System with PDF and Web Search Tools

A two-agent Retrieval-Augmented Generation system built with **CrewAI**.

- The **Router Agent** classifies each question and picks a retrieval path.
- The **Retriever Agent** runs the chosen tool and writes an answer grounded in what it retrieved.

The two retrieval tools are:

- `PDFSearchTool` from `crewai_tools`, a vector search over the course dataset PDF.
- `TavilySearchResults` from LangChain, a live web search.

There is also a direct-LLM path for questions that need no retrieval. Every decision and tool call is written to a trace log, and the notebook turns that log into tables and charts.

## Files

| File | Purpose |
|---|---|
| `agentic_rag.ipynb` | The full system and the demo run |
| `build_notebook.py` | Generates the notebook from its cell sources |
| `data/trasformer_research_paper-dataset.pdf` | Knowledge base: *Attention Is All You Need* (Vaswani et al., 2017) |
| `logs/trace_*.jsonl` | Structured trace, one JSON event per line, created when the notebook runs |
| `logs/agentic_rag.log` | Human-readable application log |
| `logs/trace_overview.png` | Routing chart and agent timeline |
| `crewai_flow.html` | Interactive diagram of the Flow graph |

## Running it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # add OPENAI_API_KEY and TAVILY_API_KEY
jupyter notebook agentic_rag.ipynb
```

The default model is `gpt-4o-mini`. To use another model, set `OPENAI_MODEL_NAME` in `.env`. Embeddings for the PDF use OpenAI's default embedding model.

## System architecture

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

The system has three layers:

1. **Tools.** `PDFSearchTool` chunks the PDF, embeds the chunks into a local vector store, and returns the chunks most similar to a query. `TavilySearchResults` is wrapped in a CrewAI `BaseTool` (`TavilyWebSearchTool`) so that a CrewAI agent can call it. The wrapper returns `url` and `content` for each result, which lets the agent cite URLs.
2. **Agents.** The Router and the Retriever, described below.
3. **Orchestration.** A CrewAI `Flow` with typed state (`RAGState`) connects the agents. Its `@router` step sends each question down exactly one branch.

## Agents: logic and responsibilities

### Router Agent

- **Input:** the user's question.
- **Tools:** none. Routing is pure reasoning, so the Router can never retrieve anything itself.
- **What it knows:** its backstory describes what the PDF covers: architecture, attention, training setup, results, and model variations.
- **Decision rule:**
  - `pdf` when the answer is in the paper.
  - `web` for recent events or anything outside the paper or after 2017.
  - `llm` for general-knowledge tasks that need no source, such as translation or arithmetic.
- **Output:** a Pydantic `RouteDecision` with `route`, `reasoning` and `search_query`, produced through `output_pydantic`. The question is also rewritten into a focused query for the chosen tool.

### Retriever Agent

- **Input:** the original question, the Router's `search_query`, and the chosen route.
- **Tools:** only the tool for the chosen route. The Flow builds the agent per route, so the routing decision is enforced.
- **Behaviour:**
  - It must answer only from retrieved evidence and cite it: the PDF with a quoted phrase, or web URLs under `Sources:`.
  - It may search several times with different wording if the first results are weak (`max_iter=6`).
  - On the PDF path, it replies `NOT_FOUND_IN_PDF` when the passages don't contain the answer.
- **Output:** a concise answer followed by its sources.

## Coordination flow

1. `ask(question)` starts a trace run and calls `AgenticRAGFlow().kickoff(inputs={"question": ...})`.
2. `@start route_question` runs the Router crew. The `RouteDecision` goes into the Flow state and is logged as a `route_decision` event.
3. `@router dispatch` returns the route string. Only the matching `@listen("pdf" | "web" | "llm")` method runs.
4. That listener builds a Retriever with the matching tool and runs it. If the PDF path returns `NOT_FOUND_IN_PDF`, the Flow logs a `fallback` event and runs the web Retriever instead.
5. `@listen(or_(...)) finalize` records the answer and the path that actually produced it (`pdf`, `web`, `llm` or `pdf→web`).

All hand-offs go through the typed state object, so every input and output between agents is explicit and can be inspected.

## Logging and traceability

`TraceLogger` writes one JSON line per event to `logs/trace_<timestamp>.jsonl`:

| Event | Source | Contents |
|---|---|---|
| `flow_start` / `flow_end` | Flow | question; final route, path and answer |
| `route_decision` | Router | route, reasoning, rewritten query |
| `retrieval_start` | Flow | tool handed to the Retriever |
| `agent_step` | CrewAI `step_callback` | thought, tool, tool input, observation |
| `task_complete` | CrewAI `task_callback` | task name and raw output |
| `fallback` | Flow | why the PDF path fell back to the web |

Section 8 of the notebook turns the trace into four views:

- A run summary table.
- The full event table.
- A plain-language narrative of what each agent did for each question.
- A chart of routing decisions and a swim-lane timeline of agent activity.

## Why CrewAI

- **Role-based agents fit the brief.** The assignment is defined as a Router role and a Retriever role, and CrewAI's `Agent(role, goal, backstory, tools)` maps onto that directly.
- **Flows provide deterministic routing.** The `@router` decorator branches on structured agent output, which is exactly a router–retriever pattern. The alternative, a hierarchical crew where a manager LLM delegates, is less predictable and harder to trace.
- **Structured outputs.** `output_pydantic` gives a validated `RouteDecision` instead of free text that would have to be parsed.
- **Native tool support.** `crewai_tools.PDFSearchTool` is built in, and any LangChain tool can be wrapped with `BaseTool`.
- **Hooks for observability.** `step_callback` and `task_callback` expose every reasoning step without changing the agents.

LangGraph could implement the same graph with finer control over state. CrewAI needs less code for role-based agents and is the framework the course modules use.

## Challenges and trade-offs

- **Router vs. Retriever choosing the tool.** Giving one agent both tools would make the Router redundant and the choice hard to trace. Building the Retriever with only the routed tool makes routing binding. The cost is that a wrong route is only corrected for `pdf` (by the web fallback), not for `web`.
- **Misrouting on borderline questions.** A question such as "how many citations does the Transformer paper have?" mentions the paper but needs live data. Describing the PDF's contents in the Router's backstory helps, and the `NOT_FOUND_IN_PDF` fallback catches what the Router misses. The demo includes this case on purpose.
- **Hallucination vs. coverage.** The Retriever is told to answer only from retrieved evidence and to cite it. Answers become more conservative, sometimes declining where a model could have guessed correctly.
- **LangChain tool inside CrewAI.** `TavilySearchResults` is a LangChain tool, and recent CrewAI agents need CrewAI tools, so it is wrapped in a small `BaseTool` subclass. The wrapper also trims results to `url` and `content` to keep the prompt small.
- **Cost and latency.** Every question needs at least two LLM calls (Router and Retriever), plus embedding the PDF on the first run. `gpt-4o-mini` with `temperature=0` keeps runs cheap and repeatable. The timeline chart shows where the time goes. Usually it is the Retriever's tool loop.
- **Chunking.** `PDFSearchTool`'s default chunking can split tables, such as the BLEU results table, across chunks. The Retriever's permission to search several times with different wording partly makes up for this. Custom chunk sizes would be the next improvement.
- **Log volume.** Tool observations can be long, so each logged field is truncated to 600 characters. That is enough to trace the reasoning without bloating the JSONL file.
- **Freshness vs. reproducibility.** Answers on the web path change over time, so re-running the notebook gives different web answers. PDF answers stay stable.
