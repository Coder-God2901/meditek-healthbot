# HealthBot — Notebook Workflow

HealthBot is an educational health-topic workflow built with LangGraph. It retrieves information from configured trusted medical sources with Tavily, uses Google Gemini to create a patient-friendly summary, asks one comprehension question, and grades the answer against that summary.

HealthBot is for general education only. It does not provide a diagnosis or individualized medical advice.

> The separate Streamlit experience, including its deployed link and UI setup, is documented in [`README_UI.md`](./README_UI.md).

## Notebooks

- [`healthbot.ipynb`](./healthbot.ipynb) — the interactive LangGraph workflow.
- [`healthbot_tests.ipynb`](./healthbot_tests.ipynb) — optional checks of the model/tools, generated content, graph state, and workflow transitions.

The notebook uses Google Gemini (`gemini-3.5-flash-lite`) as the LLM. Run cells from the repository directory so the notebook can load `config.env`.

## High-level design

The workflow takes a health topic through retrieval, explanation, comprehension, and feedback. If the topic is invalid or trusted-source results are unavailable, the patient is asked to try again or exit. After grading, the patient can restart with cleared state or end the session.

```mermaid
flowchart LR
    P[Patient] --> T[Enter topic]
    T --> V[Validate topic]
    V -->|Health topic| R[Retrieve trusted information]
    V -->|Other or distress| X[Respond and request another topic]
    X --> T
    R --> S[Summarize for patient]
    R -->|No usable results| C[Continue or exit]
    S --> U[Patient reads summary]
    U --> Q[Create one comprehension question]
    Q --> A[Collect answer]
    A --> G[Grade against summary]
    G --> F[Explain grade with supporting passages]
    F --> C
    C -->|New topic| RS[Reset workflow state]
    RS --> T
    C -->|Exit| E[End session]
```

Gemini performs topic classification, summary and question generation, and grading. Tavily retrieves web content from the configured reputable-domain list. Grading is grounded in the generated summary rather than raw search results.

## Low-level LangGraph design

The graph is compiled from single-purpose nodes and conditional routes:

1. `START` → `get_topic` → `validate_topic`.
2. `route_after_validation` sends a health topic to `search_agent`; other inputs go through `reject_topic` and return to `get_topic`. Distress inputs receive a support-oriented response.
3. `search_agent` can request Tavily through `ToolNode`. Tool results pass through `extract_results`; `route_after_extract` sends usable results to `summarize` and empty results to `no_results`. Both the no-tool-call route and no-results route lead to `ask_continue`.
4. The successful learning path is `summarize` → `show_summary` → `wait_for_ready` → `create_quiz` → `show_quiz` → `get_answer` → `grade_answer` → `show_grade`.
5. `ask_continue` routes `new` through `reset_state` back to `get_topic`, or routes `exit` through `end_session` to `END`.

### State carried through the graph

`HealthBotState` keeps the message history and the current topic, topic status, search results, summary, quiz question, patient answer, grade, feedback, and next action. The `messages` field uses LangGraph's `add_messages` reducer so tool calls and workflow messages are appended to the history. `reset_state` clears topic-specific data and conversation history before a new topic begins.

### Node responsibilities

| Node or route | Responsibility |
| --- | --- |
| `get_topic`, `validate_topic`, `reject_topic` | Collect input, classify it as a health topic, unrelated input, or distress, and handle invalid input. |
| `search_agent`, `tools`, `extract_results` | Ask Gemini to use Tavily, execute the search tool, and convert valid results into labelled source text. |
| `route_after_extract`, `no_results` | Route based on whether usable trusted-source content was returned and offer a retry/exit choice. |
| `summarize`, `show_summary`, `wait_for_ready` | Create and present the source-grounded summary, then wait for the patient's `ready` response. |
| `create_quiz`, `show_quiz`, `get_answer` | Generate one question from the summary, display it, and collect a non-empty answer. |
| `grade_answer`, `show_grade` | Return an A/B/C/D/F grade with an explanation and supporting summary passages, then display the result. |
| `ask_continue`, `reset_state`, `end_session` | Choose a new topic or exit; clear state on restart. |

## Set up the notebook environment

Requirements:

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/)
- Google Gemini API key
- Tavily API key

Install the project's locked dependencies:

```shell
uv sync
```

Create `config.env` in the repository root:

```dotenv
GOOGLE_API_KEY=your-google-api-key
TAVILY_API_KEY=your-tavily-api-key
```

Keep `config.env` private. It is excluded from Git. Never place real API keys in notebook cells or outputs.

## Run `healthbot.ipynb`

Open the notebook in VS Code/Jupyter with the project environment selected, or start Jupyter from the repository root:

```shell
uv run jupyter notebook healthbot.ipynb
```

Run the cells from top to bottom. When prompted, enter a health topic, review the summary, type `ready` to begin the comprehension check, answer the question, then choose whether to start a new topic or exit.

## Run `healthbot_tests.ipynb`

The test notebook reads and checks the main notebook's code, invokes live Gemini and Tavily services, and runs a scripted session through the compiled graph. These calls require working API keys and internet access, may consume API quota, and can have variable model outputs.

1. Keep `healthbot_tests.ipynb`, `healthbot.ipynb`, and `config.env` in the same project folder.
2. In the first code cell of `healthbot_tests.ipynb`, set `MAIN_NOTEBOOK` to the notebook to inspect (normally `"healthbot.ipynb"`).
3. Run all cells in order. The notebook reports `PASS`, `WARN`, or `FAIL` by check and prints a final summary.

The six coverage groups are:

1. Model and tool configuration, including API availability and trusted search domains.
2. Summary generation and grounding checks.
3. One quiz question generated from the summary.
4. Letter grading, explanations, cited passages, and adversarial/wrong answer cases.
5. LangGraph state fields, updates, and message history.
6. Node/edge structure and end-to-end flows, including invalid input, no results, restart, exit, and state reset.

## Limitations

- Search results depend on source availability and the configured domain list.
- A reputable domain may return professional or press content rather than patient-facing guidance.
- Gemini can misclassify topics, summarize imperfectly, or grade an answer incorrectly.
- API outages, quota limits, or connectivity problems can interrupt a run.

For general health concerns, consult a qualified healthcare professional. In an emergency, contact local emergency services.
