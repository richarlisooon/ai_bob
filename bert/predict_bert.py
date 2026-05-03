#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Модуль предсказания интентов через fine-tuned RuBERT.

Загружает обученную модель из bert/intent_model/ и предоставляет API:
  - predict_intent(text) → (intent, confidence)
  - predict_detailed(text) → dict со всеми вероятностями

Использование в боте:
  from bert.predict_bert import BertIntentClassifier
  classifier = BertIntentClassifier(logger)
  intent, conf = classifier.predict("привет как дела")
"""

import os
import json
import logging

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(SCRIPT_DIR, 'intent_model')


class BertIntentClassifier:
    """Обёртка над fine-tuned RuBERT для классификации интентов."""

    def __init__(self, logger: logging.Logger | None = None):
        self.logger = logger or logging.getLogger(__name__)
        self.model = None
        self.tokenizer = None
        self.id2label = {}
        self.label2id = {}
        self._load()

    def _load(self):
        """Загрузка модели, токенизатора и маппинга меток."""
        try:
            import torch
            import transformers

            if not os.path.exists(MODEL_DIR):
                self.logger.error(
                    f"BERT модель не найдена в {MODEL_DIR}! "
                    "Запустите: python bert/train_bert.py"
                )
                return

            self.logger.info(f"Загрузка BERT модели из {MODEL_DIR}...")
            self.tokenizer = transformers.AutoTokenizer.from_pretrained(MODEL_DIR)
            self.model = transformers.AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
            self.model.eval()

            # Сохраняем torch для predict
            self._torch = torch

            # Загружаем label_map
            labels_path = os.path.join(MODEL_DIR, 'label_map.json')
            if os.path.exists(labels_path):
                with open(labels_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                self.label2id = data['label2id']
                self.id2label = {int(k): v for k, v in data['id2label'].items()}
            else:
                self.id2label = self.model.config.id2label
                self.label2id = self.model.config.label2id

            self.logger.info(
                f"BERT модель загружена: {len(self.id2label)} классов"
            )

        except ImportError as e:
            self.logger.error(
                f"transformers и/или torch не установлены: {e}"
            )
        except Exception as e:
            import traceback
            self.logger.error(
                f"Ошибка загрузки BERT модели: {e}\n{traceback.format_exc()}"
            )

    @property
    def is_ready(self) -> bool:
        return self.model is not None and self.tokenizer is not None

    def predict(self, text: str) -> tuple[str, float]:
        """
        Предсказать интент для текста.

        Returns:
            (intent, confidence) — название интента и уверенность 0..1
        """
        if not self.is_ready:
            return 'unknown', 0.0

        try:
            inputs = self.tokenizer(
                text, return_tensors="pt", truncation=True, max_length=64
            )

            with self._torch.no_grad():
                outputs = self.model(**inputs)

            logits = outputs.logits
            probs = self._torch.softmax(logits, dim=1)[0]
            predicted_class = self._torch.argmax(logits, dim=1).item()
            confidence = probs[predicted_class].item()

            intent = self.id2label.get(predicted_class, 'unknown')
            return intent, confidence

        except Exception as e:
            self.logger.error(f"Ошибка предсказания BERT: {e}")
            return 'unknown', 0.0

    def predict_detailed(self, text: str) -> dict:
        """
        Расширенное предсказание со всеми вероятностями.
        """
        if not self.is_ready:
            return {
                'text': text, 'intent': 'unknown',
                'confidence': 0.0, 'probabilities': {}
            }

        try:
            inputs = self.tokenizer(
                text, return_tensors="pt", truncation=True, max_length=64
            )

            with self._torch.no_grad():
                outputs = self.model(**inputs)

            logits = outputs.logits
            probs = self._torch.softmax(logits, dim=1)[0]
            predicted_class = self._torch.argmax(logits, dim=1).item()
            confidence = probs[predicted_class].item()
            intent = self.id2label.get(predicted_class, 'unknown')

            probabilities = {}
            for idx, prob in enumerate(probs):
                label = self.id2label.get(idx, f'class_{idx}')
                probabilities[label] = float(prob)

            return {
                'text': text,
                'intent': intent,
                'confidence': confidence,
                'probabilities': probabilities,
            }

        except Exception as e:
            self.logger.error(f"Ошибка детального предсказания BERT: {e}")
            return {
                'text': text, 'intent': 'unknown',
                'confidence': 0.0, 'probabilities': {}
            }

    def is_confident(self, text: str, threshold: float = 0.5) -> bool:
        """Достаточно ли модель уверена."""
        _, conf = self.predict(text)
        return conf >= threshold


# ── Удобный глобальный API ──

_classifier: BertIntentClassifier | None = None


def get_classifier(logger=None) -> BertIntentClassifier:
    global _classifier
    if _classifier is None:
        _classifier = BertIntentClassifier(logger)
    return _classifier


def predict_intent(text: str) -> tuple[str, float]:
    return get_classifier().predict(text)


# ── Интерактивный режим ──

if __name__ == '__main__':
    clf = BertIntentClassifier()
    if not clf.is_ready:
        print("❌ BERT модель не найдена!")
        print("   Запустите: python train_bert.py")
        exit(1)

    print("=" * 60)
    print("🤖 RuBERT Intent Classifier — интерактивный тест")
    print("   'exit' — выход")
    print("=" * 60)

    while True:
        try:
            text = input("\n📝 Текст: ").strip()
            if text.lower() == 'exit':
                print("👋")
                break
            if not text:
                continue

            result = clf.predict_detailed(text)
            print(f"🎯 Интент:      {result['intent']}")
            print(f"📊 Уверенность: {result['confidence'] * 100:.1f}%")

            sorted_p = sorted(
                result['probabilities'].items(),
                key=lambda x: x[1], reverse=True
            )[:5]
            for name, prob in sorted_p:
                bar = '█' * int(prob * 25)
                print(f"   {name:15} {bar} {prob * 100:5.1f}%")

        except (KeyboardInterrupt, EOFError):
            print("\n👋")
            break
