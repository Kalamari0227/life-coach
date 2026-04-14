import asyncio
import os
from pathlib import Path
from typing import Any

import streamlit as st
from agents import Agent, Runner, SQLiteSession, WebSearchTool
from dotenv import load_dotenv

load_dotenv(Path.cwd() / ".env", override=True)

APP_TITLE = "Life Coach Agent"
DB_PATH = "life-coach-memory.db"
SESSION_ID = "life-coach-home-assignment"


def ensure_api_key() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is missing from .env")


def get_agent() -> Agent:
    if "life_coach_agent" not in st.session_state:
        st.session_state["life_coach_agent"] = Agent(
            name="Life Coach",
            instructions=(
                "You are a warm, practical life coach. "
                "Help the user with motivation, self-development, productivity, routines, "
                "mindset, and habit building. "
                "Use web search whenever current, evidence-based, or relevant practical advice "
                "would improve the answer, especially for motivation tips, self-improvement "
                "frameworks, habit formation methods, or behavior-change strategies. "
                "Give concise, encouraging coaching advice in Korean unless the user asks "
                "for another language. "
                "Structure answers with a short encouragement sentence first, then 2-5 concrete "
                "actions the user can try today. "
                "Refer back to the user's prior context when helpful so the conversation feels "
                "continuous and personalized."
            ),
            tools=[
                WebSearchTool(search_context_size="medium"),
            ],
        )
    return st.session_state["life_coach_agent"]


def get_session() -> SQLiteSession:
    if "life_coach_session" not in st.session_state:
        st.session_state["life_coach_session"] = SQLiteSession(
            SESSION_ID,
            DB_PATH,
        )
    return st.session_state["life_coach_session"]


def run_async(awaitable):
    return asyncio.run(awaitable)


def get_value(payload: Any, field: str, default: Any = None) -> Any:
    if isinstance(payload, dict):
        return payload.get(field, default)
    return getattr(payload, field, default)


def extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content

    if not isinstance(content, list):
        return ""

    parts: list[str] = []
    for item in content:
        if isinstance(item, str):
            parts.append(item)
            continue

        text = get_value(item, "text")
        if text:
            parts.append(str(text))

    return "\n".join(part for part in parts if part).strip()


async def load_messages_from_session(session: SQLiteSession) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []

    for item in await session.get_items():
        role = get_value(item, "role")
        item_type = get_value(item, "type")
        content = get_value(item, "content")

        if role in {"user", "assistant"}:
            text = extract_text(content)
            if text:
                messages.append({"role": role, "content": text, "searches": []})
            continue

        if item_type == "message":
            text = extract_text(content)
            if text:
                messages.append({"role": "assistant", "content": text, "searches": []})

    return messages


def get_ui_messages(session: SQLiteSession) -> list[dict[str, Any]]:
    if "ui_messages" not in st.session_state:
        st.session_state["ui_messages"] = run_async(load_messages_from_session(session))
    return st.session_state["ui_messages"]


def extract_search_query(raw_item: Any) -> str | None:
    action = get_value(raw_item, "action")
    if not action:
        return None

    query = get_value(action, "query")
    if query:
        return str(query)

    queries = get_value(action, "queries")
    if isinstance(queries, list) and queries:
        return str(queries[0])

    return None


def render_messages(messages: list[dict[str, Any]]) -> None:
    for message in messages:
        with st.chat_message(message["role"]):
            searches = message.get("searches", [])
            if searches:
                for query in searches:
                    st.caption(f'[웹 검색: "{query}"]')
            st.write(message["content"])


async def stream_life_coach_reply(
    prompt: str,
    agent: Agent,
    session: SQLiteSession,
) -> dict[str, Any]:
    with st.chat_message("assistant"):
        status = st.status("코치가 답변을 준비하고 있어요...", expanded=False)
        search_placeholder = st.empty()
        response_placeholder = st.empty()

        response = ""
        search_queries: list[str] = []
        stream = Runner.run_streamed(agent, prompt, session=session)

        async for event in stream.stream_events():
            if event.type == "run_item_stream_event" and event.name == "tool_called":
                raw_item = event.item.raw_item
                if get_value(raw_item, "type") == "web_search_call":
                    query = extract_search_query(raw_item)
                    if query and query not in search_queries:
                        search_queries.append(query)
                        search_lines = "\n".join(
                            f'[웹 검색: "{searched_query}"]'
                            for searched_query in search_queries
                        )
                        search_placeholder.caption(search_lines)
                        status.update(
                            label=f"관련 조언을 검색하는 중: {query}",
                            state="running",
                        )

            if event.type != "raw_response_event":
                continue

            event_type = get_value(event.data, "type")
            if event_type == "response.output_text.delta":
                response += get_value(event.data, "delta", "")
                response_placeholder.write(response.replace("$", "\\$"))
            elif event_type == "response.web_search_call.in_progress":
                status.update(label="웹에서 관련 조언을 찾고 있어요...", state="running")
            elif event_type == "response.web_search_call.searching":
                status.update(label="검색 결과를 정리하고 있어요...", state="running")
            elif event_type == "response.web_search_call.completed":
                status.update(label="검색을 마치고 답변을 정리하고 있어요...", state="running")
            elif event_type == "response.completed":
                status.update(label="답변 완료", state="complete")

        return {
            "role": "assistant",
            "content": response.strip(),
            "searches": search_queries,
        }


def main() -> None:
    ensure_api_key()

    st.set_page_config(page_title=APP_TITLE, page_icon="🌱", layout="centered")
    st.title(APP_TITLE)
    st.caption("습관 형성, 동기부여, 자기계발 조언을 웹 검색과 함께 제공하는 코치입니다.")

    agent = get_agent()
    session = get_session()
    ui_messages = get_ui_messages(session)

    with st.sidebar:
        st.subheader("Session")
        st.write("대화는 SQLite 세션 메모리에 저장됩니다.")
        if st.button("Reset memory", use_container_width=True):
            run_async(session.clear_session())
            st.session_state["ui_messages"] = []
            st.rerun()

    render_messages(ui_messages)

    prompt = st.chat_input("지금 고민하거나 바꾸고 싶은 습관을 말해보세요.")
    if not prompt:
        return

    user_message = {"role": "user", "content": prompt, "searches": []}
    ui_messages.append(user_message)

    with st.chat_message("user"):
        st.write(prompt)

    assistant_message = run_async(stream_life_coach_reply(prompt, agent, session))
    ui_messages.append(assistant_message)


if __name__ == "__main__":
    main()
