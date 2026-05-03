
from datetime import datetime

MONTHS = {
    1: "января", 2: "февраля", 3: "марта", 4: "апреля",
    5: "мая", 6: "июня", 7: "июля", 8: "августа",
    9: "сентября", 10: "октября", 11: "ноября", 12: "декабря"
}

WEEKDAYS = {
    0: "понедельник", 1: "вторник", 2: "среда",
    3: "четверг", 4: "пятница", 5: "суббота", 6: "воскресенье"
}


class DateSkill:
    def handle(self, text: str, user_id: int) -> str:
        now = datetime.now()
        day = now.day
        month = MONTHS[now.month]
        year = now.year
        weekday = WEEKDAYS[now.weekday()]
        return f"сегодня {weekday}, {day} {month} {year} года"
