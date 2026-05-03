import sys
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from train_model import main as train_main
from predict import IntentClassifier


def interactive_chat():
    clf = IntentClassifier()
    if not clf.is_ready:
        print("❌ Модель не загрузилась!")
        return

    print("\n" + "=" * 60)
    print("💬 ИНТЕРАКТИВНЫЙ ТЕСТ")
    print("   'exit' — выход  |  'top' — вкл/выкл топ-5")
    print("=" * 60)

    show_top = False
    while True:
        try:
            text = input("\n👤 Ты: ").strip()
            if not text:
                continue
            if text.lower() == 'exit':
                print("👋 Пока!")
                break
            if text.lower() == 'top':
                show_top = not show_top
                print(f"   Топ-5: {'ВКЛ' if show_top else 'ВЫКЛ'}")
                continue

            result = clf.predict_detailed(text)
            conf = result['confidence']
            emoji = '🟢' if conf >= 0.7 else ('🟡' if conf >= 0.35 else '🔴')
            action = 'ML' if conf >= 0.35 else 'FALLBACK'
            print(f"   {emoji} {result['intent']:15} | {conf*100:5.1f}% | {action}")

            if show_top and result['probabilities']:
                for name, prob in sorted(
                    result['probabilities'].items(),
                    key=lambda x: x[1], reverse=True
                )[:5]:
                    bar = '█' * int(prob * 30)
                    print(f"      {name:15} {bar} {prob*100:5.1f}%")

        except (KeyboardInterrupt, EOFError):
            print("\n👋 Пока!")
            break


if __name__ == '__main__':
    train_main()
    if '--chat' in sys.argv:
        interactive_chat()
