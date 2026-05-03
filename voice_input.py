import re
import time
import numpy as np
import sounddevice as sd


class VoiceInput:
    def __init__(self, enabled: bool = True, model_size: str = 'base',
                 language: str = 'ru', device: str = 'cpu'):
        self.enabled    = enabled
        self.language   = language
        self.model      = None
        self.samplerate = 16000
        self.channels   = 1

        if not enabled:
            return

        self._load_model(model_size, device)

    HF_CACHE_NAMES = {
        'tiny':   'models--Systran--faster-whisper-tiny',
        'base':   'models--Systran--faster-whisper-base',
        'small':  'models--Systran--faster-whisper-small',
        'medium': 'models--Systran--faster-whisper-medium',
    }

    @staticmethod
    def _find_cached_model(model_size: str) -> str | None:
        import os
        cache_dir = os.path.join(os.path.expanduser('~'), '.cache', 'huggingface', 'hub')
        folder = VoiceInput.HF_CACHE_NAMES.get(model_size)
        if not folder:
            return None
        full_path = os.path.join(cache_dir, folder)
        return full_path if os.path.isdir(full_path) else None

    def _load_model(self, model_size: str, device: str):
        try:
            import os
            from faster_whisper import WhisperModel

            cached = self._find_cached_model(model_size)

            if cached:
                print(f"🎤 Загрузка модели из кэша ({model_size})...")
                os.environ['HF_HUB_OFFLINE'] = '1'
            else:
                print(f"🎤 Скачиваю модель распознавания речи ({model_size})...")
                print("   Первый запуск — потребуется интернет (~150MB для base)")

            self.model = WhisperModel(model_size, device=device, compute_type='int8')
            print(f"   ✓ Распознавание речи готово ({model_size})")

        except ImportError:
            print("⚠️  Установи: pip install faster-whisper")
            self.model = None
        except Exception as e:
            print(f"⚠️  Не удалось загрузить модель: {e}")
            if self._find_cached_model(model_size):
                print("   Пробую загрузить из кэша принудительно...")
                try:
                    import os
                    from faster_whisper import WhisperModel
                    os.environ['HF_HUB_OFFLINE'] = '1'
                    self.model = WhisperModel(model_size, device=device, compute_type='int8')
                    print("   ✓ Загружено из кэша!")
                except Exception as e2:
                    print(f"⚠️  Кэш тоже не помог: {e2}")
                    self.model = None
            else:
                self.model = None

    IGNORE_PHRASES = {'алло', 'ало', 'э', 'м', 'хм', 'ага', 'угу', 'ну'}

    def listen(self, duration: int = 5, pre_delay: float = 1.5) -> str | None:
        if not self.enabled or not self.model:
            return None

        try:
            time.sleep(pre_delay)
            print(f"🎤 Слушаю... (говори, {duration} сек)")
            audio = sd.rec(
                int(duration * self.samplerate),
                samplerate=self.samplerate,
                channels=self.channels,
                dtype='float32',
            )
            sd.wait()
            print("   Распознаю...")

            segments, info = self.model.transcribe(
                audio.flatten(),
                language=self.language,
                beam_size=5,
                vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=500),
            )

            text = ' '.join(seg.text.strip() for seg in segments).strip()

            if text and text.lower().strip('.,!? ') not in self.IGNORE_PHRASES:
                text = self._normalize_math(text)
                print(f"   Ты сказал: {text}")
                return text
            else:
                print("   Не расслышал, попробуй ещё раз")
                return None

        except Exception as e:
            print(f"⚠️  Ошибка записи: {e}")
            return None

    NUMBERS = {
        'ноль': '0', 'нуль': '0', 'один': '1', 'одна': '1', 'одно': '1',
        'два': '2', 'две': '2', 'три': '3', 'четыре': '4', 'пять': '5',
        'шесть': '6', 'семь': '7', 'восемь': '8', 'девять': '9', 'десять': '10',
        'одиннадцать': '11', 'двенадцать': '12', 'тринадцать': '13',
        'четырнадцать': '14', 'пятнадцать': '15', 'шестнадцать': '16',
        'семнадцать': '17', 'восемнадцать': '18', 'девятнадцать': '19',
        'двадцать': '20', 'тридцать': '30', 'сорок': '40', 'пятьдесят': '50',
        'шестьдесят': '60', 'семьдесят': '70', 'восемьдесят': '80',
        'девяносто': '90', 'сто': '100', 'двести': '200', 'триста': '300',
        'четыреста': '400', 'пятьсот': '500', 'тысяча': '1000',
    }

    OPERATORS = {
        'умножить на': '*', 'разделить на': '/', 'поделить на': '/',
        'помножить на': '*', 'плюс': '+', 'прибавить': '+', 'добавить': '+',
        'минус': '-', 'вычесть': '-', 'отнять': '-',
        'умножить': '*', 'разделить': '/', 'поделить': '/',
    }

    @staticmethod
    def _normalize_math(text: str) -> str:
        result = text.lower()
        for word, symbol in sorted(VoiceInput.OPERATORS.items(), key=lambda x: -len(x[0])):
            result = result.replace(word, f' {symbol} ')
        for word, digit in sorted(VoiceInput.NUMBERS.items(), key=lambda x: -len(x[0])):
            result = re.sub(rf'\b{word}\b', digit, result)
        return re.sub(r'\s+', ' ', result).strip()

    def toggle(self) -> bool:
        self.enabled = not self.enabled
        state = "включён" if self.enabled else "выключён"
        print(f"Голосовой ввод {state}")
        return self.enabled

    @property
    def is_ready(self) -> bool:
        return self.model is not None and self.enabled