# HealthBot Streamlit UI

HealthBot is a patient-education web app from MediTek Solutions. It helps people explore a health topic through a short, guided learning flow. The interface is built with Streamlit and is designed to work on desktop and mobile screens.

HealthBot provides general education only. It does not diagnose conditions or replace advice from a qualified healthcare professional.

## Deployed app

[Open HealthBot by MediTek Solutions](https://meditek-healthbot.streamlit.app/)

## What the app does

The UI presents the existing four-stage flow:

1. **Ask** — enter a health topic or choose one of the suggested topics.
2. **Understand** — read a plain-language summary grounded in retrieved medical sources.
3. **Quick Check** — answer one comprehension question in your own words.
4. **Wrap Up** — review the letter grade, explanation, and supporting passages, then start a new topic or finish and clear the session.

The app also includes a low-light theme and optional browser read-aloud controls on the summary screen.

## Technology

- Python 3.11 or newer
- Streamlit for the web interface
- Google Gemini (`gemini-3.5-flash-lite`) for topic screening, summaries, comprehension questions, and grading
- Tavily Search for retrieving health information from configured trusted medical domains

The UI entry point is [`streamlit_app.py`](./streamlit_app.py). The notebook-based LangGraph implementation is described separately in the main [`README.md`](./README.md).

**Architecture note:** the notebook workflow is built with LangGraph. The Streamlit app mirrors its four learning stages using Streamlit session state and calls the Gemini and Tavily integrations directly; it does not invoke the notebook's compiled LangGraph graph.

## High-level design

The browser presents one focused stage at a time. The Streamlit app coordinates stage rendering and transient session state. Gemini screens the topic, writes the grounded summary, creates one question, and grades the answer; Tavily retrieves information from the configured trusted medical domains. The app displays source links with the guide and verified supporting passages with the grade. It does not use a patient profile or persistent application database.

```mermaid
sequenceDiagram
    actor Patient
    participant UI as Streamlit UI
    participant Gemini
    participant Tavily
    participant Sources as Trusted medical domains

    Patient->>UI: Submit a health topic
    UI->>Gemini: Screen and normalize topic
    Gemini-->>UI: Topic classification
    alt Invalid or distress input
        UI-->>Patient: Notice and retry option
    else Valid health topic
        UI->>Tavily: Search for topic information
        Tavily->>Sources: Search configured domains
        Sources-->>Tavily: Relevant page content
        alt Usable search results
            Tavily-->>UI: Search results and URLs
            UI->>Gemini: Generate patient-friendly summary
            Gemini-->>UI: Summary text
            UI-->>Patient: Guide and source links
            Patient->>UI: Continue to the quick check
            UI->>Gemini: Create one question from the summary
            Gemini-->>UI: Comprehension question
            UI-->>Patient: Question and answer field
            Patient->>UI: Submit answer
            UI->>Gemini: Grade using summary and answer
            Gemini-->>UI: Grade, explanation, cited passages
            UI-->>Patient: Feedback and reset/finish choices
        else No usable search results
            Tavily-->>UI: No usable results
            UI-->>Patient: No-results message and retry option
        end
    end
```

## Low-level UI flow

The `phase` value in `st.session_state` selects the content rendered below the shared header, progress indicator, and footer:

| Phase | UI and service behavior | Next state |
| --- | --- | --- |
| `topic` | Show the topic form and suggested topics. On submit, Gemini classifies the topic; valid topics are searched with Tavily and summarized with Gemini. | `summary`, `notice`, or `no_results` |
| `summary` | Show the topic title, readable summary, source links, read-aloud controls, disclaimer, and the existing continue action. Continuing asks Gemini to generate one question from the summary. | `answer` |
| `answer` | Show the single question and answer form. Empty answers are rejected; a non-empty answer is graded by Gemini against the summary. | `result` |
| `result` | Show the letter grade, explanation, citations verified against the summary, and existing new-topic/finish controls. | `topic` or `finished` |
| `notice` / `no_results` | Show the existing validation or search fallback and a retry action. | `topic` |
| `finished` | Confirm the session fields were cleared; the user can start another session. | `topic` |

```mermaid
stateDiagram-v2
    [*] --> topic
    topic --> notice: Invalid or distress topic
    topic --> no_results: No trusted results
    topic --> summary: Valid topic and summary
    notice --> topic: Try another topic
    no_results --> topic: Try another topic
    summary --> answer: Continue
    answer --> result: Submit non-empty answer
    result --> topic: Explore another topic (reset)
    result --> finished: Finish and clear session
    finished --> topic: Start a new session
```

### UI foundations

- **Shared shell:** compact HealthBot/MediTek Solutions header, session indicator, optional low-light toggle, four-step progress indicator, centered content column, and product/technology footer.
- **Visual system:** Clinical Calm palette—deep teal `#187E72`, muted sage `#DDECE5`, warm off-white `#F5F8F5`, dark blue-grey text `#19383D`, slate secondary text `#687D80`, soft green-grey borders `#DCE6E1`, and amber safety callouts `#FFF4E2`.
- **Readable content:** summary text is kept in a bordered article card with paragraph spacing and a constrained line length. Source links are visually secondary to the article; grading citations are presented separately from the grade explanation.
- **Responsive layout:** centered maximum content width with responsive padding and controls; the same stage sequence and visual shell are used at desktop and mobile sizes.
- **Session behavior:** topic, summary, question, answer, grade, feedback, and citations are held in Streamlit session state and cleared by the existing reset/finish controls.

## Run locally

Install the project's locked dependencies with [uv](https://docs.astral.sh/uv/):

```shell
uv sync
```

Create a `config.env` file in the project directory:

```dotenv
GOOGLE_API_KEY=your-google-api-key
TAVILY_API_KEY=your-tavily-api-key
```

Keep this file private. It is excluded from Git; never commit API keys.

Start the app:

```shell
uv run streamlit run streamlit_app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

### Open it on a phone on the same Wi-Fi

Start Streamlit so it listens on your local network:

```shell
uv run streamlit run streamlit_app.py --server.address 0.0.0.0
```

On your phone, open `http://<your-computer-local-IP>:8501`. Both devices must be on the same trusted network, and your computer's firewall may need to allow the connection. Do not expose this local server on a public network.

## Deploy with Streamlit Community Cloud

1. Push the project to a GitHub repository.
2. In Streamlit Community Cloud, create an app from that repository and select `streamlit_app.py` as the app file.
3. Add the API keys in the app's **Secrets** settings:

   ```toml
   GOOGLE_API_KEY = "your-google-api-key"
   TAVILY_API_KEY = "your-tavily-api-key"
   ```

4. Choose the app's visibility in Streamlit settings. A private GitHub repository can be used if Streamlit Community Cloud has permission to access it; the deployed app's visibility is managed separately.

Do not add API keys to the repository, notebook outputs, or source files.

## Privacy and safety

- HealthBot does not create user accounts or save topics and answers to a profile or persistent database. The current interaction is held in Streamlit session state and can be cleared using the finish/reset controls.
- Topics are sent to Gemini for screening and to Tavily for search. Answers are sent to Gemini for grading.
- Do not enter names, contact details, or other identifying or private medical information.
- The app is for education, not diagnosis or individualized medical advice. For personal health concerns, contact a healthcare professional. In an emergency, contact local emergency services.

## Troubleshooting

- **Missing API key:** confirm both keys are present in `config.env`, environment variables, or Streamlit Secrets.
- **Port already in use:** start Streamlit with another port, for example `uv run streamlit run streamlit_app.py --server.port 8502`.
- **Phone cannot connect:** confirm both devices are on the same Wi-Fi network, use the computer's local IP address, and check its firewall settings.
