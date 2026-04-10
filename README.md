# Specialist Finder

An AI agent that finds healthcare providers who genuinely specialize in a medical condition, accept your insurance, and are located near you. It searches ZocDoc for candidates, then independently verifies each provider's expertise through published research, hospital affiliations, and fellowship training before recommending them.

## Getting Started

### 1. Get API Keys

You'll need accounts (and API keys) from three services:

| Service | What it does | Sign up |
|---------|-------------|---------|
| **OpenAI** or **Anthropic** | Powers the AI reasoning | [platform.openai.com](https://platform.openai.com) or [console.anthropic.com](https://console.anthropic.com) |
| **Tavily** | Web search | [tavily.com](https://tavily.com) |
| **Firecrawl** | Web page scraping | [firecrawl.dev](https://firecrawl.dev) |

### 2. Install

Make sure you have Python 3.11 or newer installed, then run:

```bash
git clone <repo-url>
cd specialist-finder
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure

Copy the example environment file and fill in your API keys:

```bash
cp .env.example .env
```

Open `.env` in any text editor and replace the placeholder values with your real keys.

### 4. Run

```bash
python3 main.py \
  --condition "endometriosis" \
  --city "New York" \
  --state "New York" \
  --insurance "Cigna" \
  --min-results 5
```

Or run without arguments for interactive prompts:

```bash
python3 main.py
```

**Options:**

| Flag | Description | Default |
|------|-------------|---------|
| `--condition` | The medical condition to search for | *(prompted)* |
| `--city` | City to search in | *(prompted)* |
| `--state` | State to search in | *(prompted)* |
| `--insurance` | Your insurance carrier | *(prompted)* |
| `--min-results` | Minimum number of specialists to find | 3 |

### 5. Output

Results are saved to a CSV file named `specialists_<condition>.csv` with these columns:

- **name** -- Provider's full name and credentials
- **specialty** -- Their medical specialty
- **address** -- Office address
- **zocdoc_url** -- Link to their ZocDoc profile
- **insurance** -- Accepted insurance plans (from ZocDoc)
- **available_dates** -- Next available appointment dates
- **confidence** -- Agent's confidence level (high/medium)
- **evidence_summary** -- Why this provider qualifies as a specialist

---

## How It Works

### Architecture

The system is a LangGraph agent with five tools, a system prompt that defines its research strategy, and a context management layer that keeps memory usage bounded.

```
main.py          CLI entry point, streams agent output
agent.py         LangGraph agent definition (Functional API)
tools.py         Five @tool functions the agent can call
zocdoc_parser.py Deterministic ZocDoc markdown cleanup
```

### Agent Loop

The agent runs in a standard tool-calling loop built with LangGraph's Functional API (`@entrypoint` / `@task`):

```
User message (mission)
        │
        ▼
┌─ call_model ◄──────────────────┐
│       │                        │
│  tool_calls?                   │
│   yes │    no ──► return       │
│       ▼                        │
│  call_tool (for each call)     │
│       │                        │
│  compact_messages              │
│       │                        │
└───────┘
```

Each iteration: the LLM decides which tools to call, the tools execute, old messages are compacted, and the LLM is called again with the updated history. This repeats until the LLM responds with no tool calls.

### Tools

| Tool | Purpose |
|------|---------|
| `search_zocdoc` | Searches Tavily (scoped to zocdoc.com) for provider profiles. Supports `from_rank` for pagination. |
| `scrape_zocdoc_profile` | Scrapes a ZocDoc profile via Firecrawl, strips boilerplate deterministically, and extracts the next available appointment dates. |
| `search_web` | General web search via Tavily for finding publications, hospital bios, and other external evidence. |
| `scrape_page` | Scrapes any web page via Firecrawl for reading full content of research papers, faculty pages, etc. |
| `save_specialist` | Appends a confirmed specialist to the output CSV. Returns progress toward the target count and rejects duplicate URLs. |

### Evidence Standard

The agent is instructed to be highly selective. A provider mentioning a condition on their ZocDoc profile is **not** sufficient -- the agent must find independent external evidence such as:

- Peer-reviewed publications (PubMed, journal articles)
- Fellowship training related to the condition
- Hospital/university faculty page listing the condition as a clinical focus
- Conference presentations

Generic directory listings (Healthgrades, US News) that echo ZocDoc are explicitly excluded as evidence.

### Pagination

The agent targets a minimum number of results (`--min-results`). After processing all providers from the first search page, if the target hasn't been reached, it calls `search_zocdoc` again with `from_rank=11` (then `21`, `31`, etc.) to get the next page. It stops when the target is met or two consecutive pages yield no new candidates.

### Context Management

Scraped pages can be 5-15K tokens each. Without management, the LLM's context window would fill up after a few providers. The agent uses a compaction strategy:

- The **6 most recent messages** are kept at full fidelity (the provider currently being evaluated).
- Older tool results are **truncated to a 200-character preview**. The message structure and IDs are preserved so the LLM can still see what tools were called and their outcomes at a glance.
- This means the agent always sees complete, untruncated content for the provider it's actively researching, but doesn't carry the full text of every previously evaluated provider.

### ZocDoc Parser

ZocDoc pages have a consistent structure: navigation boilerplate, provider content, appointment calendar, and footer. The `zocdoc_parser` module handles this deterministically (no LLM needed):

- Extracts the profile section between the H1 heading and the footer
- Removes the appointment calendar grid (after extracting available dates)
- Strips noise lines (base64 images, standalone day names, UI labels) via compiled regex patterns
- Collapses excessive blank lines
