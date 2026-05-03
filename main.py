import re
import time
from datetime import datetime
from bot import Bot
from voice import VoiceService
from voice_input import VoiceInput

def main():
    bot       = Bot()
    voice_out = VoiceService(enabled=True, speaker='xenia', sample_rate=48000)
    voice_in  = VoiceInput(enabled=True, model_size='base', language='ru')
    voice_in.enabled = False  # модель загружена, но микрофон выключен до команды

    print("\nбоб готов!")
    print("команды:")
    print("  'микрофон'     — вкл/выкл голосовой ввод")
    print("  'голос'        — вкл/выкл озвучку ответов")
    print("  'голос aidar'  — сменить голос (xenia/aidar/baya/kseniya/eugene)")
    print()

    # Приветственная фраза при старте
    greeting = "привет, я боб!"
    print("боб:", greeting)
    voice_out.speak(greeting)

    farewell_pattern = re.compile(
        r'\b(?:пока|до свидания|прощай|bye|goodbye|чао|увидимся|до встречи|покеда|всего доброго)\b',
        re.IGNORECASE
    )

    session_start = datetime.now()
    bot.logger.info(f"Новая сессия начата в {session_start}")

    try:
        while True:
            try:
                if voice_in.is_ready:
                    user_input = voice_in.listen(duration=5)
                    if not user_input:
                        continue
                else:
                    user_input = input("\nВы: ").strip()
                    if not user_input:
                        continue

                if user_input.lower() in ('микрофон', 'mic', 'голосовой ввод'):
                    if not voice_in.is_ready and voice_in.model is None:
                        print("боб: модель распознавания не загружена")
                    else:
                        state = voice_in.toggle()
                        msg = "голосовой ввод включён" if state else "голосовой ввод выключен"
                        print("боб:", msg)
                        voice_out.speak(msg)
                    continue

                if user_input.lower() in ('голос', 'voice', 'озвучка'):
                    state = voice_out.toggle()
                    msg = "озвучка включена" if state else "озвучка выключена"
                    print("боб:", msg)
                    continue

                if user_input.lower().startswith('голос '):
                    speaker = user_input.split(' ', 1)[1].strip()
                    voice_out.set_speaker(speaker)
                    print(f"боб: голос изменён на {speaker}")
                    continue


                response = bot.process_message(user_input)
                print("боб:", response)
                voice_out.speak(response)

                if farewell_pattern.search(user_input):
                    duration = datetime.now() - session_start
                    bot.logger.info(f"Сессия завершена. Длительность: {duration}")
                    print("\nчат завершен")

                    voice_out._queue.join()
                    break

            except KeyboardInterrupt:
                bot.logger.warning("Сессия прервана пользователем (Ctrl+C)")
                print("\n\nчат прерван")
                break
            except Exception as e:
                bot.logger.error(f"Неожиданная ошибка: {e}")
                print(f"произошла ошибка: {e}")
    finally:
        voice_out.close()
        bot.close()


if __name__ == '__main__':
    main()