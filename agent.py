"""LangGraph agent for finding medical specialists.

The agent receives a mission (condition, location, insurance) and autonomously
uses tools to search ZocDoc, scrape profiles, research providers on the web,
and save confirmed specialists to CSV.
"""

import os

from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.messages import AIMessage, BaseMessage
from langgraph.func import entrypoint, task
from langgraph.graph import add_messages

from tools import (
    save_specialist,
    scrape_page,
    scrape_zocdoc_profile,
    search_web,
    search_zocdoc,
)

ALL_TOOLS = [search_zocdoc, scrape_zocdoc_profile, search_web, scrape_page, save_specialist]
TOOLS_BY_NAME = {t.name: t for t in ALL_TOOLS}

SYSTEM_PROMPT = """You are a specialist finder agent. Your mission: find at least \
{min_results} healthcare providers who genuinely specialize in {condition} in \
{city}, {state} and accept {insurance} insurance.

STRATEGY:
1. Call search_zocdoc to find provider profiles on ZocDoc.
2. For each ZocDoc URL, call scrape_zocdoc_profile to read their page.
3. From the ZocDoc profile, note:
   - Their name, specialty, address
   - Whether {insurance} is listed in their accepted insurances (trust ZocDoc for this \
-- do NOT waste time verifying insurance on external sites)
   - Whether they mention {condition} in their About section or services
   - Their next available appointment dates (shown at the bottom of the profile)
   If {insurance} is NOT listed, skip immediately.
   If {condition} is not mentioned at all, skip immediately.
4. CRITICAL: The ZocDoc profile alone is NOT enough to confirm someone as a specialist. \
Many general practitioners list conditions like {condition} as visit reasons. \
You MUST verify with external evidence before saving anyone.
5. For providers who mention {condition} on ZocDoc, research them externally:
   - Call search_web with queries like '"FirstName LastName" {condition} research', \
'"FirstName LastName" {condition} pubmed', '"FirstName LastName" fellowship {condition}'
   - Call scrape_page on promising results (PubMed, hospital faculty pages, etc.)
6. A provider is a confirmed specialist ONLY if you find external evidence such as:
   - Peer-reviewed publications on {condition} (PubMed, journal articles)
   - Fellowship training specifically related to {condition}
   - Hospital/university faculty page listing {condition} as a clinical or research focus
   - Conference presentations about {condition}
7. Call save_specialist ONLY for providers with strong external evidence.
   - Include the insurance list from ZocDoc in the insurance field.
   - Include the available appointment dates from ZocDoc in the available_dates field.
   - The evidence_summary must cite ONLY external sources, not ZocDoc.

PAGINATION:
- Your target is {min_results} confirmed specialists. The save_specialist tool reports \
your progress toward this target after each save.
- After processing all results from a search page, check your progress. If you haven't \
reached {min_results} confirmed specialists, call search_zocdoc again with from_rank=11 \
(then 21, 31, etc.) to get the next page of results.
- Stop when you reach the target OR when two consecutive pages yield zero new candidates.

WHAT DOES NOT COUNT AS SPECIALIST EVIDENCE:
- {condition} appearing in a ZocDoc visit-reason checkbox list
- {condition} mentioned in the ZocDoc "About" section without external corroboration
- Generic doctor directory listings (Healthgrades, Vitals, US News) that just repeat \
the same info as ZocDoc
- Self-reported claims on the provider's own practice website without independent verification

IMPORTANT RULES:
- Process ALL results on the current page before paginating to the next.
- Be highly selective -- only save providers you are confident are true specialists.
- Do NOT scrape ZocDoc URLs with scrape_page -- always use scrape_zocdoc_profile.
- When searching the web, put the provider's name in quotes for exact matching.
- If a search or scrape fails, skip that result and continue."""


COMPACT_THRESHOLD = 500


def _compact_messages(
    messages: list[BaseMessage], keep_recent: int = 6,
) -> list[BaseMessage]:
    """Replace old large ToolMessage content with compact previews.

    Keeps the most recent `keep_recent` messages at full fidelity so the agent
    has full context for the provider it's currently evaluating. Older tool
    results are truncated to a short preview.
    """
    if len(messages) <= keep_recent:
        return messages

    boundary = len(messages) - keep_recent
    compacted: list[BaseMessage] = []
    for msg in messages[:boundary]:
        if isinstance(msg, ToolMessage) and len(msg.content) > COMPACT_THRESHOLD:
            preview = msg.content[:200] + "\n[... compacted ...]"
            compacted.append(
                ToolMessage(content=preview, tool_call_id=msg.tool_call_id)
            )
        elif isinstance(msg, AIMessage) and not msg.tool_calls and len(msg.content) > COMPACT_THRESHOLD:
            compacted.append(AIMessage(content=msg.content[:200] + "\n[... compacted ...]"))
        else:
            compacted.append(msg)
    return compacted + messages[boundary:]


def create_specialist_agent(
    condition: str, city: str, state: str, insurance: str,
    min_results: int = 3,
):
    """Build and return a LangGraph agent configured for the given search parameters."""
    model_name = os.environ.get("LLM_MODEL", "gpt-4o-mini")
    model = init_chat_model(model_name, temperature=0)
    model_with_tools = model.bind_tools(ALL_TOOLS)

    system_prompt = SYSTEM_PROMPT.format(
        condition=condition, city=city, state=state, insurance=insurance,
        min_results=min_results,
    )

    @task
    def call_model(messages: list[BaseMessage]):
        return model_with_tools.invoke(
            [SystemMessage(content=system_prompt)] + messages
        )

    @task
    def call_tool(tool_call):
        tool_fn = TOOLS_BY_NAME[tool_call["name"]]
        result = tool_fn.invoke(tool_call["args"])
        return ToolMessage(content=str(result), tool_call_id=tool_call["id"])

    @entrypoint()
    def agent(messages: list[BaseMessage]):
        llm_response = call_model(messages).result()

        while True:
            if not llm_response.tool_calls:
                break

            tool_results = [
                call_tool(tc).result() for tc in llm_response.tool_calls
            ]
            messages = add_messages(messages, [llm_response, *tool_results])
            messages = _compact_messages(messages)
            llm_response = call_model(messages).result()

        return add_messages(messages, llm_response)

    mission = (
        f"Find at least {min_results} specialists in {condition} located in "
        f"{city}, {state} who accept {insurance} insurance. Begin by searching ZocDoc."
    )
    return agent, [HumanMessage(content=mission)]
