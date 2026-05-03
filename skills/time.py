
from datetime import datetime


class TimeSkill:
    def handle(self, text: str, user_id: int) -> str:
        current_time = datetime.now().strftime("%H:%M")
        return f"щас {current_time}"
