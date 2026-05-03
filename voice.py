import re
import threading
import queue
import warnings
import logging

warnings.filterwarnings("ignore", category=UserWarning)
logging.getLogger("torch").setLevel(logging.ERROR)


class VoiceService:
    def __init__(self, enabled: bool = True, speaker: str = 'xenia',
                 sample_rate: int = 48000, device: str = 'cpu'):
        self.enabled     = enabled
        self.speaker     = speaker
        self.sample_rate = sample_rate
        self.model       = None
        self._queue      = queue.Queue()
        self._worker     = None

        if not enabled:
            return

        self._load_model(device)

        if self.model:
            self._worker = threading.Thread(target=self._play_loop, daemon=True)
            self._worker.start()

    def _load_model(self, device: str):
        try:
            import torch
            import sounddevice as sd

            print("🔊 Загрузка голосовой модели Silero...")
            torch_device = torch.device(device)

            self.model, _ = torch.hub.load(
                repo_or_dir='snakers4/silero-models',
                model='silero_tts',
                language='ru',
                speaker='v5_ru',
                trust_repo=True,
            )
            self.model.to(torch_device)
            self._torch  = torch
            self._sd     = sd
            self._device = torch_device
            print(f"   ✓ Голос: {self.speaker} | {self.sample_rate}Hz")

        except ImportError as e:
            print(f"⚠️  Установи зависимости: pip install torch torchaudio sounddevice\n   {e}")
            self.model = None
        except Exception as e:
            print(f"⚠️  Не удалось загрузить голосовую модель: {e}")
            self.model = None

    def _play_loop(self):
        while True:
            text = self._queue.get()
            if text is None:
                break
            self._synthesize_and_play(text)
            self._queue.task_done()

    def _synthesize_and_play(self, text: str):
        try:
            audio = self.model.apply_tts(
                text=text,
                speaker=self.speaker,
                sample_rate=self.sample_rate,
            )
            self._sd.play(audio.numpy(), self.sample_rate)
            self._sd.wait()
        except Exception as e:
            print(f"⚠️  Ошибка озвучки: {e}")

    def speak(self, text: str):
        if not self.enabled or not self.model:
            return
        clean = self._clean_text(text)
        if clean.strip():
            self._queue.put(clean)

    DIGITS = {
        '0': 'ноль', '1': 'один', '2': 'два', '3': 'три', '4': 'четыре',
        '5': 'пять', '6': 'шесть', '7': 'семь', '8': 'восемь', '9': 'девять',
        '10': 'десять', '11': 'одиннадцать', '12': 'двенадцать',
        '13': 'тринадцать', '14': 'четырнадцать', '15': 'пятнадцать',
        '16': 'шестнадцать', '17': 'семнадцать', '18': 'восемнадцать',
        '19': 'девятнадцать', '20': 'двадцать', '30': 'тридцать',
        '40': 'сорок', '50': 'пятьдесят', '60': 'шестьдесят',
        '70': 'семьдесят', '80': 'восемьдесят', '90': 'девяносто',
        '100': 'сто', '200': 'двести', '300': 'триста', '400': 'четыреста',
        '500': 'пятьсот', '1000': 'тысяча',
    }

    SYMBOLS = {
        '+': 'плюс', '-': 'минус', '*': 'умножить на', '/': 'делить на',
        '=': 'равно', '%': 'процентов', 'N': 'номер',
        ':': '', ';': '', '|': '', '_': ' ',
    }

    @classmethod
    def _number_to_words(cls, n: int) -> str:
        if str(n) in cls.DIGITS:
            return cls.DIGITS[str(n)]
        if n < 0:
            return 'минус ' + cls._number_to_words(-n)
        if n < 100:
            tens = (n // 10) * 10
            ones = n % 10
            return (cls.DIGITS.get(str(tens), '') + ' ' + cls.DIGITS.get(str(ones), '')).strip()
        if n < 1000:
            hundreds = (n // 100) * 100
            rest = n % 100
            result = cls.DIGITS.get(str(hundreds), str(hundreds))
            if rest:
                result += ' ' + cls._number_to_words(rest)
            return result.strip()
        return ' '.join(cls.DIGITS.get(d, d) for d in str(n))

    @classmethod
    def _clean_text(cls, text: str) -> str:
        emoji_pattern = re.compile(
            "["
            "\U0001F600-\U0001F64F"
            "\U0001F300-\U0001F5FF"
            "\U0001F680-\U0001F6FF"
            "\U0001F1E0-\U0001F1FF"
            "\U00002700-\U000027BF"
            "\U0001F900-\U0001F9FF"
            "]+",
            flags=re.UNICODE
        )
        text = emoji_pattern.sub('', text)
        text = re.sub(r'^\s*[•\*]\s*', '', text, flags=re.MULTILINE)

        def replace_float(m):
            parts = re.split(r'[.,]', m.group())
            return cls._number_to_words(int(parts[0])) + ' целых ' + cls._number_to_words(int(parts[1]))
        text = re.sub(r'\b\d+[.,]\d+\b', replace_float, text)

        def replace_int(m):
            return cls._number_to_words(int(m.group()))
        text = re.sub(r'\b\d+\b', replace_int, text)

        for symbol, word in cls.SYMBOLS.items():
            text = text.replace(symbol, f' {word} ' if word else ' ')

        text = re.sub(r'\s+', ' ', text).strip()
        if len(text) > 500:
            text = text[:500] + '...'
        return text

    def toggle(self) -> bool:
        self.enabled = not self.enabled
        state = "включена" if self.enabled else "выключена"
        print(f"Озвучка {state}")
        return self.enabled

    def set_speaker(self, speaker: str):
        available = ['aidar', 'baya', 'kseniya', 'xenia', 'eugene', 'random']
        if speaker in available:
            self.speaker = speaker
            print(f"Голос изменён на: {speaker}")
        else:
            print(f"Доступные голоса: {', '.join(available)}")

    def close(self):
        if self._worker and self._worker.is_alive():
            self._queue.put(None)