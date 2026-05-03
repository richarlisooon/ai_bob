"""
SkillRouter — маршрутизатор интент → нужный skill.

Схема работы:
  BERT определяет интент
      ↓
  SkillRouter.route(intent, text, user_id)
      ↓
  Конкретный skill.handle(text, user_id)
      ↓
  Ответ пользователю

Поддерживает follow_up контекст: если пользователь пишет что-то
невнятное после конкретного интента — продолжаем тему.
"""
import logging
from skills.weather import WeatherSkill
from skills.time import TimeSkill
from skills.date import DateSkill
from skills.smalltalk import SmallTalkSkill
from skills.help import HelpSkill


class SkillRouter:
    def __init__(self, weather_service, nlp_engine, dialog_manager,
                 logger: logging.Logger | None = None):
        self.logger = logger or logging.getLogger(__name__)

        # Инициализация всех skills
        self.skills = {
            'weather':  WeatherSkill(weather_service, nlp_engine, dialog_manager),
            'time':     TimeSkill(),
            'date':     DateSkill(),
            'smalltalk': SmallTalkSkill(),
            'help':     HelpSkill(),
        }

        # Хранение последнего интента по user_id для follow_up
        self._last_intent: dict[int, str] = {}

    def route(self, intent: str, text: str, user_id: int) -> str | None:
        """
        Направляет запрос в нужный skill.

        Возвращает ответ если skill найден, None если интент
        не относится к skills (обрабатывается в bot.py).
        """
        # follow_up: если интент неопределён, берём последний
        if intent == 'follow_up':
            intent = self._last_intent.get(user_id, 'smalltalk')
            self.logger.debug(f"follow_up → используем last_intent: {intent}")

        skill = self.skills.get(intent)
        if skill is None:
            return None  # интент обрабатывается в bot.py (greeting, goodbye и т.д.)

        # Запоминаем интент для follow_up
        self._last_intent[user_id] = intent
        self.logger.info(f"SkillRouter: {intent} → {skill.__class__.__name__}")

        return skill.handle(text, user_id)

    def get_last_intent(self, user_id: int) -> str | None:
        """Возвращает последний интент пользователя."""
        return self._last_intent.get(user_id)

    def set_last_intent(self, user_id: int, intent: str):
        """Устанавливает последний интент вручную (вызывается из bot.py)."""
        self._last_intent[user_id] = intent
