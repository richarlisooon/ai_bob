import re
import os
import sys
import random
import importlib.util
from datetime import datetime

import config
from logger import setup_logging
from database import PostgresDB
from nlp import NLPEngine
from weather import WeatherService
from dialog_manager import DialogManager, DialogState
from skill_router import SkillRouter


BERT_THRESHOLD    = 0.50
SKLEARN_THRESHOLD = 0.35


class Bot:
    def __init__(self):
        self.user_name = None
        self.user_id   = None
        self.conversation_history = []

        self.logger          = setup_logging()
        self.pg_db           = PostgresDB(self.logger)
        self.nlp_engine      = NLPEngine(self.logger)
        self.weather_service = WeatherService(config.WEATHER_API_KEY, self.logger)
        self.dialog          = DialogManager()

        self.skill_router = SkillRouter(
            self.weather_service,
            self.nlp_engine,
            self.dialog,
            self.logger,
        )

        # 1: bert
        self.bert_classifier = None
        try:
            bot_dir  = os.path.dirname(os.path.abspath(__file__))
            bert_dir = os.path.join(bot_dir, 'bert')
            if bert_dir not in sys.path:
                sys.path.append(bert_dir)
            from predict_bert import BertIntentClassifier
            self.bert_classifier = BertIntentClassifier(self.logger)
            if self.bert_classifier.is_ready:
                self.logger.info("✅ BERT классификатор загружен")
            else:
                self.logger.warning("⚠️ BERT не готов — fallback на sklearn")
                self.bert_classifier = None
        except Exception as e:
            self.logger.warning(f"⚠️ BERT недоступен: {e}")
            self.bert_classifier = None

        # 2: sklearn

        self.sklearn_classifier = None
        try:
            bot_dir   = os.path.dirname(os.path.abspath(__file__))
            ml_module = self._load_module_from_file(
                'ml_predict',
                os.path.join(bot_dir, 'ml_model', 'predict.py')
            )
            self.sklearn_classifier = ml_module.IntentClassifier(self.logger)
            if self.sklearn_classifier.is_ready:
                self.logger.info("✅ sklearn классификатор загружен")
            else:
                self.sklearn_classifier = None
        except Exception as e:
            self.logger.warning(f"⚠️ sklearn недоступен: {e}")
            self.sklearn_classifier = None

        # 3: Regex
        self._register_patterns()

        self.intent_handlers = {
            'greeting':      self._handle_greeting,
            'goodbye':       self._handle_farewell,
            'calculator':    self._handle_calculator_intent,
            'name_intro':    self._handle_name_intro,
            'thanks':        self._handle_thanks,
            'compliment':    self._handle_compliment,
            'identity':      self._handle_identity,
            'history':       self._handle_history,
            'clear_history': self._handle_clear_history,
            'logs':          self._handle_logs,
        }

        brain = 'BERT' if self.bert_classifier else (
            'sklearn' if self.sklearn_classifier else 'regex-only'
        )
        self.logger.info(f"Бот v4.0 инициализирован — мозг: {brain}")

    @staticmethod
    def _load_module_from_file(module_name: str, file_path: str):
        spec   = importlib.util.spec_from_file_location(module_name, file_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    # REGEX FALLBACK
    def _register_patterns(self):
        self.patterns = [
            (re.compile(
                r'\b(?:привет|здравствуй|здравствуйте|хай|хелло|hello|hi|'
                r'доброе утро|добрый день|добрый вечер|здарова|салют|хей)\b',
                re.IGNORECASE), 'greeting'),
            (re.compile(
                r'\b(?:пока|до свидания|прощай|bye|goodbye|чао|увидимся|'
                r'до встречи|покеда|всего доброго)\b',
                re.IGNORECASE), 'goodbye'),
            (re.compile(r'\b(?:сколько время|который час|сколько времени)\b',
                        re.IGNORECASE), 'time'),
            (re.compile(r'\b(?:какое число|какая дата|какой день|сегодня число)\b',
                        re.IGNORECASE), 'date'),
            (re.compile(r'\b(?:спасибо|благодарю|сенкс|thanks)\b',
                        re.IGNORECASE), 'thanks'),
            (re.compile(r'\b(?:молодец|умница|класс|отлично|супер|красава)\b',
                        re.IGNORECASE), 'compliment'),
            (re.compile(r'\b(?:как тебя зовут|твоё имя|кто ты)\b',
                        re.IGNORECASE), 'identity'),
            (re.compile(r'\b(?:калькулятор|посчитай|вычисли|сколько будет)\b',
                        re.IGNORECASE), 'calculator'),
            (re.compile(r'\b(?:погода|температура|прогноз|градусы)\b',
                        re.IGNORECASE), 'weather'),
            (re.compile(r'\b(?:история|что мы обсуждали)\b',
                        re.IGNORECASE), 'history'),
            (re.compile(r'\b(?:очисти историю|забудь|clear history)\b',
                        re.IGNORECASE), 'clear_history'),
            (re.compile(r'\b(?:логи|покажи логи)\b',
                        re.IGNORECASE), 'logs'),
            (re.compile(r'\b(?:как дела|как ты|что делаешь|поговори|расскажи|мне скучно)\b',
                        re.IGNORECASE), 'smalltalk'),
        ]
        self.calc_pattern = re.compile(
            r'([+-]?\d*\.?\d+)\s*([+\-*/])\s*([+-]?\d*\.?\d+)'
        )
        self.name_pattern = re.compile(
            r'(?:меня зовут|my name is)\s+([А-Яа-яA-Za-z]+)'
            r'|^(?:я)\s+([А-Яа-яA-Za-z]+)$',
            re.IGNORECASE
        )
        self.farewell_pattern = re.compile(
            r'\b(?:пока|до свидания|прощай|bye|goodbye|чао|увидимся|'
            r'до встречи|покеда|всего доброго)\b',
            re.IGNORECASE
        )

    # клаассификация (BERT → sklearn → regex)

    def _classify_intent(self, message: str) -> tuple[str | None, float, str]:
        # Уровень 1: BERT
        if self.bert_classifier and self.bert_classifier.is_ready:
            intent, conf = self.bert_classifier.predict(message)
            if conf >= BERT_THRESHOLD:
                return intent, conf, 'bert'
            self.logger.debug(f"BERT low conf: {intent}={conf:.3f}")

        # Уровень 2: sklearn
        if self.sklearn_classifier and self.sklearn_classifier.is_ready:
            intent, conf = self.sklearn_classifier.predict(message)
            if conf >= SKLEARN_THRESHOLD:
                return intent, conf, 'sklearn'
            self.logger.debug(f"sklearn low conf: {intent}={conf:.3f}")

        # Уровень 3: regex
        for pattern, intent_name in self.patterns:
            if pattern.search(message):
                return intent_name, 1.0, 'regex'

        return None, 0.0, 'none'

    def process_message(self, message: str) -> str:
        self.logger.info(f"Входящее: {message}")
        self.conversation_history.append(message)

        uid   = self.user_id or 0
        state = self.dialog.get_state(uid)

        # ── FSM: ожидание города / даты ──
        if state == DialogState.WAIT_CITY:
            nlp_analysis = self.nlp_engine.analyze(message)
            response = self._handle_wait_city(message, uid, nlp_analysis)
            self._save_log(message, response)
            return response

        if state == DialogState.WAIT_DATE:
            response = self._handle_wait_date(message, uid)
            self._save_log(message, response)
            return response

        # ── Арифметика ──
        calc_result = self._calculate(message)
        if calc_result:
            self._save_log(message, calc_result)
            return calc_result

        # ── Имя ──
        name_match = self.name_pattern.search(message)
        if name_match:
            new_name = next((g for g in name_match.groups() if g is not None), None)
            if new_name:
                return self._do_name_intro(message, new_name)

        # ── ML классификация ──
        intent, confidence, source = self._classify_intent(message)
        self.logger.info(f"Intent: {intent} ({confidence:.3f}) via {source}")

        if intent:
            self.dialog.set_last_intent(uid, intent)

            skill_response = self.skill_router.route(intent, message, uid)
            if skill_response is not None:
                self.logger.info(f"[{source}] {intent} → SkillRouter → {skill_response[:60]}")
                self._save_log(message, skill_response)
                return skill_response

            handler = self.intent_handlers.get(intent)
            if handler:
                response = handler(message)
                self.logger.info(f"[{source}] {intent} → handler → {response[:60]}")
                self._save_log(message, response)
                return response

        response = random.choice([
            "ниче не пон", "не понял, повтори", "говори проще",
            "я тебя не понимаю", "перефразируй", "🤔 не понял тебя",
        ])
        self._save_log(message, response)
        return response

    def _handle_greeting(self, message: str) -> str:
        self._log_action("приветствие")
        if self.user_name:
            return random.choice([
                f"здарова, {self.user_name}!",
                f"привет, {self.user_name}!",
                f"о, {self.user_name}! рад тебя видеть!",
                f"хей, {self.user_name}! как сам?",
            ])
        return "привет! как тебя зовут?"

    def _handle_farewell(self, message: str) -> str:
        self._log_action("прощание")
        if self.user_name:
            return random.choice([
                f"пока, {self.user_name}!",
                f"до встречи, {self.user_name}!",
                f"бывай, {self.user_name}! заходи ещё!",
            ])
        return random.choice(["покеда!", "до встречи!", "поки!", "до связи!"])

    def _handle_calculator_intent(self, message: str) -> str:
        result = self._calculate(message)
        if result:
            return result
        return "напиши пример (например: 2+2, 5*3, 10/2)"

    def _handle_name_intro(self, message: str) -> str:
        name_match = self.name_pattern.search(message)
        if name_match:
            new_name = next((g for g in name_match.groups() if g is not None), None)
            if new_name:
                return self._do_name_intro(message, new_name)
        words = message.strip().split()
        if words:
            candidate = words[-1].strip('.,!?')
            if candidate and candidate[0].isupper() and len(candidate) >= 2:
                return self._do_name_intro(message, candidate)
        return "как тебя зовут? скажи «меня зовут ...»"

    def _handle_thanks(self, message: str) -> str:
        return random.choice([
            "не за что!", "обращайся!", "пожалуйста!",
            "рад помочь!", "да ладно, пустяки!",
        ])

    def _handle_compliment(self, message: str) -> str:
        return random.choice([
            "спасибо, ты тоже!", "ой, спасибо!",
            "стараюсь!", "приятно слышать!", "ещё бы! 😎",
        ])

    def _handle_identity(self, message: str) -> str:
        return random.choice([
            "я боб — твой чат-бот!",
            "я боб 🤖 умею общаться, показывать погоду и считать",
            "боб на связи! чем помочь?",
        ])

    def _handle_history(self, message: str) -> str:
        if len(self.conversation_history) < 2:
            return "история пустая"
        history = "последние сообщения:\n"
        for i, msg in enumerate(self.conversation_history[-5:], 1):
            history += f"{i}. {msg}\n"
        return history

    def _handle_clear_history(self, message: str) -> str:
        self.conversation_history.clear()
        return "история очищена ✨"

    def _handle_logs(self, message: str) -> str:
        try:
            log_dir  = "logs"
            log_files = os.listdir(log_dir)
            if not log_files:
                return "логов пока нет"
            latest_log = sorted(log_files)[-1]
            with open(os.path.join(log_dir, latest_log), 'r', encoding='utf-8') as f:
                lines = f.readlines()[-10:]
            return "последние 10 записей:\n" + "".join(l.strip() + "\n" for l in lines)
        except Exception as e:
            self.logger.error(f"Ошибка при чтении логов: {e}")
            return "не могу прочитать логи"


    def _handle_wait_city(self, message: str, uid: int, nlp_analysis) -> str:
        city_raw = self.nlp_engine.extract_city(message) or message.strip()
        city     = self.nlp_engine.normalize_city(city_raw)
        is_forecast = self.dialog.get_context(uid, 'is_forecast') or False

        if is_forecast:
            self.dialog.set_context(uid, 'city', city)
            self.dialog.set_state(uid, DialogState.WAIT_DATE)
            return "на какую дату?"

        self.dialog.reset(uid)
        if nlp_analysis:
            self.pg_db.save_nlp_query(uid, message, nlp_analysis, "weather")
        return self.weather_service.get_current(city)

    def _handle_wait_date(self, message: str, uid: int) -> str:
        city = self.dialog.get_context(uid, 'city') or config.DEFAULT_CITY
        self.dialog.reset(uid)
        if any(w in message.lower() for w in ['завтра', 'tomorrow']):
            return self.weather_service.get_forecast(city)
        return self.weather_service.get_current(city)


    def _do_name_intro(self, message: str, name: str) -> str:
        self.user_name = name
        self.user_id   = self.pg_db.save_user(self.user_name)
        self._log_action("представился", f"Имя: {self.user_name}")
        return f"приятно познакомиться, {self.user_name}!"

    def _calculate(self, expression: str) -> str | None:
        try:
            match = self.calc_pattern.search(expression)
            if match:
                num1 = float(match.group(1))
                op   = match.group(2)
                num2 = float(match.group(3))
                if op == '+':   result = num1 + num2
                elif op == '-': result = num1 - num2
                elif op == '*': result = num1 * num2
                elif op == '/':
                    if num2 == 0:
                        return "на ноль делить нельзя!"
                    result = num1 / num2
                else:
                    return None
                return f"= {int(result)}" if result == int(result) else f"= {round(result, 2)}"
        except Exception as e:
            self.logger.error(f"Ошибка вычисления: {e}")
        return None

    def _log_action(self, action: str, details: str = ""):
        user_info = f"Пользователь: {self.user_name or 'Неизвестный'}"
        self.logger.info(f"{user_info} - {action} - {details}")

    def _save_log(self, message: str, response: str):
        self.pg_db.save_log(self.user_id, message, response)

    def close(self):
        self.pg_db.close()
        self.logger.info("Бот завершил работу")
