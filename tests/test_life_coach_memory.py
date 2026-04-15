import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

from life_coach_memory import (
    build_agent_context,
    build_progress_rows,
    decode_text_file,
    ensure_storage,
    extract_text,
    load_state,
    render_journal_entry,
    sanitize_filename,
    save_state,
    summarize_progress,
)


class LifeCoachMemoryTests(unittest.TestCase):
    def test_sanitize_filename_keeps_safe_characters(self):
        self.assertEqual(sanitize_filename("my goal plan!.txt"), "my-goal-plan-.txt")

    def test_decode_text_file_falls_back_to_utf8(self):
        self.assertEqual(decode_text_file("루틴 기록".encode("utf-8")), "루틴 기록")

    def test_extract_text_supports_txt(self):
        content = extract_text("goal.txt", "주 3회 운동".encode("utf-8"))
        self.assertIn("주 3회 운동", content)

    def test_render_and_summarize_progress(self):
        today = date.today()
        state = {
            "vector_store_id": "vs_test",
            "goal_documents": [{"filename": "goal.txt"}],
            "journal_entries": [
                {
                    "entry_date": (today - timedelta(days=2)).isoformat(),
                    "condition": "좋음",
                    "today_done": "운동과 AI 실습",
                    "ai_study": True,
                    "japanese_study": True,
                    "exercise_done": True,
                    "concern": "",
                    "tomorrow_goal": "짧은 복습",
                },
                {
                    "entry_date": (today - timedelta(days=1)).isoformat(),
                    "condition": "보통",
                    "today_done": "일본어 청취",
                    "ai_study": False,
                    "japanese_study": True,
                    "exercise_done": False,
                    "concern": "피곤함",
                    "tomorrow_goal": "산책",
                },
                {
                    "entry_date": today.isoformat(),
                    "condition": "피곤함",
                    "today_done": "산책",
                    "ai_study": False,
                    "japanese_study": True,
                    "exercise_done": True,
                    "concern": "집중 저하",
                    "tomorrow_goal": "AI 실습 20분",
                },
            ],
        }

        summary = summarize_progress(state, days=7)
        self.assertEqual(summary["entry_count"], 3)
        self.assertEqual(summary["ai_sessions"], 1)
        self.assertEqual(summary["japanese_sessions"], 3)
        self.assertEqual(summary["exercise_sessions"], 2)

        context = build_agent_context(state)
        self.assertIn("업로드된 목표 문서: goal.txt", context)
        self.assertIn("최근 7일 일본어 공부 횟수: 3", context)

        rows = build_progress_rows(state, days=7)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[-1]["Japanese"], 1)

    def test_render_journal_entry_lists_completed_items(self):
        text = render_journal_entry(
            {
                "entry_date": "2026-04-15",
                "today_done": "산책",
                "condition": "좋음",
                "ai_study": True,
                "japanese_study": False,
                "exercise_done": True,
                "concern": "없음",
                "tomorrow_goal": "복습",
            }
        )
        self.assertIn("AI 공부", text)
        self.assertIn("운동/산책", text)

    def test_storage_bootstrap_creates_default_state(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ensure_storage(Path(tmpdir))
            state = load_state(Path(tmpdir))
            self.assertEqual(state["goal_documents"], [])
            self.assertEqual(state["journal_entries"], [])

            state["vector_store_id"] = "vs_local"
            save_state(state, Path(tmpdir))
            updated = load_state(Path(tmpdir))
            self.assertEqual(updated["vector_store_id"], "vs_local")


if __name__ == "__main__":
    unittest.main()
