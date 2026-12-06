# HealthBot

HealthBot is an educational health-topic assistant built with LangGraph. It searches trusted health-related websites with Tavily, summarizes the results with Google Gemini, then asks a comprehension question and grades the answer using only the summary.

This project uses Google Gemini (`gemini-3.5-flash-lite`) as the LLM in place of OpenAI, as permitted for this assessment. HealthBot provides general educational information, not medical advice or a diagnosis.

## Project files

- [`healthbot.ipynb`](./healthbot.ipynb) — the interactive HealthBot workflow.
- [`streamlit_app.py`](./streamlit_app.py) — guided, responsive HealthBot web app, a MediTek Solutions product, with low-light mode and optional read-aloud.
- [`healthbot_tests.ipynb`](./healthbot_tests.ipynb) — optional rubric-oriented checks for the model configuration, summaries, quiz, grading, state, and graph workflow.

## Requirements

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/)
- A Google Gemini API key
- A Tavily API key

## Setup

From the project directory, install the locked dependencies:

```shell
uv sync
```

Create a `config.env` file in the project directory with your own API keys:

```dotenv
GOOGLE_API_KEY=your-google-api-key
TAVILY_API_KEY=your-tavily-api-key
```

Keep `config.env` private. It is excluded from Git; do not commit API keys.

## Run the Streamlit app

Start the app from the project directory:

```shell
uv run streamlit run streamlit_app.py
```

Open the displayed URL on your laptop. To use it on a phone connected to the same
trusted Wi-Fi network, start Streamlit so it listens on the network:

```shell
uv run streamlit run streamlit_app.py --server.address 0.0.0.0
```

Then open `http://<your-laptop-local-IP>:8501` on the phone. Keep the server on
a trusted private network; this command makes it reachable by other devices on
that network.

The app guides people through a topic, a plain-language reading card, one
comprehension check, and supportive feedback. Topics are sent to Gemini for
screening and Tavily for search; answers are sent to Gemini for grading. The app
does not save them to a user profile or persistent database. Avoid entering
identifying or private medical information.

For a hosted app, deploy `streamlit_app.py` to Streamlit Community Cloud and add
`GOOGLE_API_KEY` and `TAVILY_API_KEY` in the app's Secrets settings using TOML
key/value syntax. Do not put keys in source files or commit `config.env`.

## Run the notebook workflow

Open `healthbot.ipynb` in VS Code and select the project Python environment, or launch Jupyter from the project directory:

```shell
uv run jupyter notebook healthbot.ipynb
```

Run the notebook cells from top to bottom. Enter a health topic when prompted, read the summary, type `ready` to begin the quiz, and follow the prompts to answer and continue or exit.

## Run the tests

The test notebook makes live calls to Gemini and Tavily, so it requires the same API keys, an internet connection, and may incur API usage.

1. Open `healthbot_tests.ipynb`.
2. In its first code cell, set `MAIN_NOTEBOOK` to the main notebook filename (normally `"healthbot.ipynb"`).
3. Run the test notebook cells from top to bottom.

The checks report `PASS`, `WARN`, or `FAIL` by criterion. Some checks use live model output, so results can vary.

## Known limitations

- Summaries rely on Tavily's text, and some pages from trusted domains are press or professional pages.
- Sensitive topics (for example trafficking or harassment) are summarized like any other topic, with only a one-line emergency note.
- The topic check and grader are LLM judgments and can occasionally misjudge.
- If Google's API is overloaded after retries, the run stops and has to be restarted.