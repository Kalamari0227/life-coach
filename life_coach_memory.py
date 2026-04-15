from __future__ import annotations

import io
import json
import re
from copy import deepcopy
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from pypdf import PdfReader


DEFAULT_STATE: dict[str, Any] = {
    "vector_store_id": None,
    "goal_documents": [],
    "journal_entries": [],
}

ALLOWED_EXTENSIONS = {".pdf", ".txt"}


@dataclass(frozen=True)
class StoragePaths:
    base_dir: Path
    state_file: Path
    goals_dir: Path
    journal_dir: Path


def get_storage_paths(base_dir: Path | None = None) -> StoragePaths:
    root = (base_dir or Path.cwd() / ".life_coach").resolve()
    return StoragePaths(
        base_dir=root,
        state_file=root / "state.json",
        goals_dir=root / "goals",
        journal_dir=root / "journal",
    )


def ensure_storage(base_dir: Path | None = None) -> StoragePaths:
    paths = get_storage_paths(base_dir)
    paths.base_dir.mkdir(parents=True, exist_ok=True)
    paths.goals_dir.mkdir(parents=True, exist_ok=True)
    paths.journal_dir.mkdir(parents=True, exist_ok=True)
    if not paths.state_file.exists():
        paths.state_file.write_text(
            json.dumps(DEFAULT_STATE, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return paths


def load_state(base_dir: Path | None = None) -> dict[str, Any]:
    paths = ensure_storage(base_dir)
    raw = json.loads(paths.state_file.read_text(encoding="utf-8"))
    state = deepcopy(DEFAULT_STATE)
    state.update(raw)
    state["goal_documents"] = list(raw.get("goal_documents", []))
    state["journal_entries"] = list(raw.get("journal_entries", []))
    return state


def save_state(state: dict[str, Any], base_dir: Path | None = None) -> None:
    paths = ensure_storage(base_dir)
    paths.state_file.write_text(
        json.dumps(state, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def reset_state(base_dir: Path | None = None) -> None:
    save_state(deepcopy(DEFAULT_STATE), base_dir)


def is_supported_document(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def sanitize_filename(filename: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", Path(filename).name).strip("-")
    return cleaned or "document.txt"


def decode_text_file(file_bytes: bytes) -> str:
    for encoding in ("utf-8", "utf-8-sig", "cp949"):
        try:
            return file_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return file_bytes.decode("utf-8", errors="replace")


def extract_text(filename: str, file_bytes: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix == ".txt":
        return decode_text_file(file_bytes)
    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(file_bytes))
        parts = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(part.strip() for part in parts if part.strip())
    raise ValueError(f"Unsupported file type: {suffix}")


def ensure_vector_store(client: Any, base_dir: Path | None = None) -> str:
    state = load_state(base_dir)
    if state["vector_store_id"]:
        return str(state["vector_store_id"])

    vector_store = client.vector_stores.create(
        name="Life Coach Memory",
        metadata={"app": "life-coach"},
    )
    state["vector_store_id"] = vector_store.id
    save_state(state, base_dir)
    return str(vector_store.id)


def upload_goal_document(
    *,
    filename: str,
    file_bytes: bytes,
    client: Any,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    if not is_supported_document(filename):
        raise ValueError("Only PDF and TXT goal documents are supported.")

    paths = ensure_storage(base_dir)
    state = load_state(base_dir)
    vector_store_id = ensure_vector_store(client, base_dir)

    safe_name = sanitize_filename(filename)
    stamped_name = f"{datetime.now().strftime('%Y%m%d%H%M%S')}-{safe_name}"
    stored_path = paths.goals_dir / stamped_name
    stored_path.write_bytes(file_bytes)

    uploaded_file = client.files.create(
        file=(safe_name, file_bytes),
        purpose="user_data",
    )
    client.vector_stores.files.create(
        vector_store_id=vector_store_id,
        file_id=uploaded_file.id,
        attributes={
            "category": "goal_document",
            "filename": safe_name[:64],
        },
    )

    preview = extract_text(filename, file_bytes)[:400]
    record = {
        "filename": safe_name,
        "path": str(stored_path),
        "uploaded_at": datetime.now().isoformat(timespec="seconds"),
        "preview": preview,
        "file_id": uploaded_file.id,
    }
    state["goal_documents"].append(record)
    save_state(state, base_dir)
    return record


def render_journal_entry(entry: dict[str, Any]) -> str:
    completed = []
    if entry.get("ai_study"):
        completed.append("AI 공부")
    if entry.get("japanese_study"):
        completed.append("일본어 공부")
    if entry.get("exercise_done"):
        completed.append("운동/산책")

    completion_text = ", ".join(completed) if completed else "특별한 체크 없음"

    return (
        f"날짜: {entry['entry_date']}\n"
        f"오늘 한 일: {entry['today_done']}\n"
        f"오늘의 컨디션: {entry['condition']}\n"
        f"진행 체크: {completion_text}\n"
        f"오늘의 고민: {entry['concern']}\n"
        f"내일의 작은 목표: {entry['tomorrow_goal']}\n"
    )


def save_journal_entry(
    *,
    entry_date: date,
    today_done: str,
    condition: str,
    ai_study: bool,
    japanese_study: bool,
    exercise_done: bool,
    concern: str,
    tomorrow_goal: str,
    client: Any,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    paths = ensure_storage(base_dir)
    state = load_state(base_dir)
    vector_store_id = ensure_vector_store(client, base_dir)

    now = datetime.now()
    entry = {
        "entry_id": now.strftime("%Y%m%d%H%M%S"),
        "entry_date": entry_date.isoformat(),
        "created_at": now.isoformat(timespec="seconds"),
        "today_done": today_done.strip(),
        "condition": condition.strip(),
        "ai_study": bool(ai_study),
        "japanese_study": bool(japanese_study),
        "exercise_done": bool(exercise_done),
        "concern": concern.strip(),
        "tomorrow_goal": tomorrow_goal.strip(),
    }

    entry_text = render_journal_entry(entry)
    journal_path = paths.journal_dir / f"{entry['entry_id']}.txt"
    journal_path.write_text(entry_text, encoding="utf-8")

    uploaded_file = client.files.create(
        file=(journal_path.name, entry_text.encode("utf-8")),
        purpose="user_data",
    )
    client.vector_stores.files.create(
        vector_store_id=vector_store_id,
        file_id=uploaded_file.id,
        attributes={
            "category": "journal_entry",
            "entry_date": entry["entry_date"],
        },
    )

    entry["path"] = str(journal_path)
    entry["file_id"] = uploaded_file.id
    state["journal_entries"].append(entry)
    state["journal_entries"].sort(key=lambda item: item["entry_date"])
    save_state(state, base_dir)
    return entry


def _parse_iso_date(value: str) -> date:
    return date.fromisoformat(value)


def summarize_progress(state: dict[str, Any], days: int = 7) -> dict[str, Any]:
    today = date.today()
    cutoff = today - timedelta(days=days - 1)
    entries = [
        entry
        for entry in state.get("journal_entries", [])
        if _parse_iso_date(entry["entry_date"]) >= cutoff
    ]

    summary = {
        "period_days": days,
        "entry_count": len(entries),
        "ai_sessions": sum(1 for entry in entries if entry.get("ai_study")),
        "japanese_sessions": sum(1 for entry in entries if entry.get("japanese_study")),
        "exercise_sessions": sum(1 for entry in entries if entry.get("exercise_done")),
        "last_entry_date": entries[-1]["entry_date"] if entries else None,
        "status": [],
    }

    if summary["entry_count"] >= 4:
        summary["status"].append("일기 기록 빈도는 목표 범위에 가깝습니다.")
    else:
        summary["status"].append("일기 기록 수가 아직 적어서 흐름 파악 근거가 약합니다.")

    if summary["ai_sessions"] >= 1:
        summary["status"].append("AI 실습은 최소 주간 기준을 충족했습니다.")
    else:
        summary["status"].append("AI 실습 기록이 이번 주에는 부족합니다.")

    if summary["japanese_sessions"] >= 3:
        summary["status"].append("일본어 학습 빈도는 목표 범위입니다.")
    else:
        summary["status"].append("일본어는 목표 대비 노출 빈도를 더 늘릴 필요가 있습니다.")

    if summary["exercise_sessions"] >= 3:
        summary["status"].append("운동/산책 루틴은 목표 범위입니다.")
    else:
        summary["status"].append("운동/산책 루틴은 목표 대비 부족합니다.")

    return summary


def build_agent_context(state: dict[str, Any], days: int = 14, recent_entries: int = 3) -> str:
    summary = summarize_progress(state, days=min(days, 7))
    goal_names = [doc["filename"] for doc in state.get("goal_documents", [])[-3:]]
    recent = state.get("journal_entries", [])[-recent_entries:]

    recent_lines = []
    for entry in recent:
        recent_lines.append(
            (
                f"- {entry['entry_date']}: 컨디션={entry['condition']}, "
                f"AI={entry['ai_study']}, 일본어={entry['japanese_study']}, "
                f"운동={entry['exercise_done']}, 고민={entry['concern'] or '없음'}, "
                f"내일 목표={entry['tomorrow_goal'] or '미작성'}"
            )
        )

    goal_line = ", ".join(goal_names) if goal_names else "업로드된 목표 문서 없음"
    status_line = " ".join(summary["status"])
    recent_block = "\n".join(recent_lines) if recent_lines else "- 최근 일기 없음"

    return (
        "사용자 개인 컨텍스트\n"
        f"- 업로드된 목표 문서: {goal_line}\n"
        f"- 최근 7일 일기 수: {summary['entry_count']}\n"
        f"- 최근 7일 AI 공부 횟수: {summary['ai_sessions']}\n"
        f"- 최근 7일 일본어 공부 횟수: {summary['japanese_sessions']}\n"
        f"- 최근 7일 운동/산책 횟수: {summary['exercise_sessions']}\n"
        f"- 진행 상태 요약: {status_line}\n"
        "- 최근 일기 메모:\n"
        f"{recent_block}\n"
        "응답 원칙\n"
        "- 사용자가 목표, 회고, 진행상황을 물으면 먼저 파일 검색을 사용해 목표 문서와 일기 기록을 확인한다.\n"
        "- 검색 결과와 최근 요약이 충돌하면 파일 검색 결과를 우선한다.\n"
        "- 조언이 최신 정보에 의존하면 웹 검색을 함께 사용해 개인화된 추천으로 연결한다.\n"
    )


def build_progress_rows(state: dict[str, Any], days: int = 14) -> list[dict[str, Any]]:
    today = date.today()
    cutoff = today - timedelta(days=days - 1)
    rows = []
    for entry in state.get("journal_entries", []):
        entry_day = _parse_iso_date(entry["entry_date"])
        if entry_day < cutoff:
            continue
        rows.append(
            {
                "date": entry["entry_date"],
                "AI": int(bool(entry.get("ai_study"))),
                "Japanese": int(bool(entry.get("japanese_study"))),
                "Exercise": int(bool(entry.get("exercise_done"))),
                "Journal": 1,
            }
        )
    return rows
