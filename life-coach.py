import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path.cwd() / ".env", override=True)

import asyncio
from datetime import date

import pandas as pd
import streamlit as st
from agents import Agent, FileSearchTool, Runner, SQLiteSession, WebSearchTool
from openai import OpenAI

from life_coach_memory import (
    build_agent_context,
    build_progress_rows,
    ensure_vector_store,
    is_supported_document,
    load_state,
    reset_state,
    save_journal_entry,
    summarize_progress,
    upload_goal_document,
)


client = OpenAI()

if not os.getenv("OPENAI_API_KEY"):
    raise RuntimeError("OPENAI_API_KEY is missing from .env")

VECTOR_STORE_ID = ensure_vector_store(client)


async def build_instructions(run_context, agent):
    memory_context = build_agent_context(run_context.context or {})
    return f"""
    You are Life Coach, a personal coach who helps the user stay consistent with goals.
    You have access to the following tools:
        - Web Search Tool: use it when the user needs current information, recent studies, or fresh recommendations.
        - File Search Tool: use it before answering questions about the user's goals, past diary entries, progress, routines, or uploaded files.

    Coaching rules:
        - Ground advice in the user's uploaded goal documents and journal history.
        - When discussing progress, explain what is going well, what is off track, and one small next step.
        - Combine file search and web search when the answer needs both personal context and current information.
        - Keep the answer concise but specific.

    {memory_context}
    """


if "agent" not in st.session_state:
    st.session_state["agent"] = Agent(
        name="Life Coach",
        instructions=build_instructions,
        tools=[
            WebSearchTool(),
            FileSearchTool(
                vector_store_ids=[VECTOR_STORE_ID],
                max_num_results=5,
            ),
        ],
    )
agent = st.session_state["agent"]

if "session" not in st.session_state:
    st.session_state["session"] = SQLiteSession(
        "life-coach-history",
        "life-coach-memory.db",
    )
session = st.session_state["session"]


async def paint_history():
    messages = await session.get_items()

    for message in messages:
        if "role" in message:
            with st.chat_message(message["role"]):
                if message["role"] == "user":
                    st.write(message["content"])
                elif message["type"] == "message":
                    st.write(message["content"][0]["text"].replace("$", "\\$"))
        if "type" in message:
            if message["type"] == "web_search_call":
                with st.chat_message("ai"):
                    st.write("🔎 최신 정보를 검색했어요...")
            if message["type"] == "file_search_call":
                with st.chat_message("ai"):
                    st.write("🗂️ 목표 문서와 기록을 검색했어요...")


asyncio.run(paint_history())


def update_status(status_container, event):
    status_messages = {
        "response.web_search_call.completed": ("✅ Web search completed", "complete"),
        "response.web_search_call.in_progress": ("🔍 Starting web search...", "running"),
        "response.web_search_call.searching": ("⏳ Web search in progress...", "running"),
        "response.file_search_call.completed": ("✅ File search completed", "complete"),
        "response.file_search_call.in_progress": ("🗂️ Starting file search...", "running"),
        "response.file_search_call.searching": ("🗂️ File search in progress...", "running"),
        "response.completed": ("✅", "complete"),
    }

    if event in status_messages:
        label, state = status_messages[event]
        status_container.update(label=label, state=state)


async def run_agent(message: str):
    with st.chat_message("ai"):
        status_container = st.status("⌛️", expanded=False)
        text_placeholder = st.empty()
        response = ""

        stream = Runner.run_streamed(
            agent,
            message,
            context=load_state(),
            session=session,
        )

        async for event in stream.stream_events():
            if event.type == "raw_response_event":
                update_status(status_container, event.data.type)

                if event.data.type == "response.output_text.delta":
                    response += event.data.delta
                    text_placeholder.write(response.replace("$", "\\$"))


st.title("Life Coach")
st.caption("목표 문서와 일기 기록을 기억하고, 필요할 때 웹 검색을 결합해 조언합니다.")

prompt = st.chat_input("Life Coach에게 질문해보세요")

if prompt:
    with st.chat_message("user"):
        st.write(prompt)
    asyncio.run(run_agent(prompt))


with st.sidebar:
    st.header("Memory")

    uploaded_docs = st.file_uploader(
        "개인 목표 문서 업로드",
        type=["txt", "pdf"],
        accept_multiple_files=True,
        help="PDF 또는 TXT로 목표 문서를 올리면 Life Coach가 검색해 참고합니다.",
    )
    if st.button("목표 문서 저장", use_container_width=True):
        if not uploaded_docs:
            st.warning("업로드할 목표 문서를 선택하세요.")
        else:
            for doc in uploaded_docs:
                if not is_supported_document(doc.name):
                    st.error(f"{doc.name}: PDF 또는 TXT만 지원합니다.")
                    continue
                with st.status(f"{doc.name} 업로드 중...", expanded=False) as status:
                    upload_goal_document(
                        filename=doc.name,
                        file_bytes=doc.getvalue(),
                        client=client,
                    )
                    status.update(label=f"{doc.name} 저장 완료", state="complete")

    st.divider()
    st.subheader("오늘의 일기")
    with st.form("journal-entry-form", clear_on_submit=True):
        entry_date = st.date_input("날짜", value=date.today())
        today_done = st.text_area("오늘 한 일", height=100)
        condition = st.selectbox("오늘의 컨디션", ["좋음", "보통", "피곤함", "스트레스", "무기력"])
        ai_study = st.checkbox("AI 공부/실습을 했다")
        japanese_study = st.checkbox("일본어 공부를 했다")
        exercise_done = st.checkbox("운동 또는 산책을 했다")
        concern = st.text_area("오늘의 고민", height=80)
        tomorrow_goal = st.text_input("내일의 작은 목표")
        save_entry = st.form_submit_button("일기 저장", use_container_width=True)

    if save_entry:
        if not today_done.strip() and not concern.strip() and not tomorrow_goal.strip():
            st.warning("적어도 한 가지 회고 내용은 입력하세요.")
        else:
            save_journal_entry(
                entry_date=entry_date,
                today_done=today_done,
                condition=condition,
                ai_study=ai_study,
                japanese_study=japanese_study,
                exercise_done=exercise_done,
                concern=concern,
                tomorrow_goal=tomorrow_goal,
                client=client,
            )
            st.success("일기 기록을 저장했습니다.")

    st.divider()
    state = load_state()
    progress_rows = build_progress_rows(state, days=14)
    summary = build_agent_context(state, recent_entries=2)
    weekly_progress = summarize_progress(state, days=7)

    st.subheader("최근 진행 상황")
    st.metric("업로드된 목표 문서", len(state.get("goal_documents", [])))
    st.metric("최근 7일 일기 수", weekly_progress["entry_count"])
    st.metric("최근 7일 운동 횟수", weekly_progress["exercise_sessions"])

    if progress_rows:
        st.line_chart(pd.DataFrame(progress_rows).set_index("date"))
    else:
        st.caption("아직 진행 차트를 만들 기록이 없습니다.")

    recent_entries = state.get("journal_entries", [])[-3:]
    if recent_entries:
        st.caption("최근 기록")
        for entry in reversed(recent_entries):
            st.write(
                f"- {entry['entry_date']} | AI {entry['ai_study']} | 일본어 {entry['japanese_study']} | 운동 {entry['exercise_done']}"
            )
    else:
        st.caption("저장된 일기 기록이 아직 없습니다.")

    with st.expander("에이전트에 전달되는 개인 컨텍스트", expanded=False):
        st.text(summary)

    reset = st.button("Reset memory", use_container_width=True)
    if reset:
        asyncio.run(session.clear_session())
        reset_state()
        st.success("대화 메모리와 로컬 기록을 초기화했습니다.")
