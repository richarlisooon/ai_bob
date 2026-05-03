import os
import logging

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, 'intent_model.pkl')
VECTORIZER_PATH = os.path.join(SCRIPT_DIR, 'intent_vectorizer.pkl')


class IntentClassifier:
    def __init__(self, logger=None):
        self.logger = logger or logging.getLogger(__name__)
        self.pipeline = None
        self.model = None
        self.vectorizer = None
        self._load()

    def _load(self):
        try:
            import joblib as _joblib

            loaded = _joblib.load(MODEL_PATH)

            if type(loaded).__name__ == 'Pipeline':
                self.pipeline = loaded
                classifier = loaded.named_steps.get('classifier', None)
                n = len(classifier.classes_) if hasattr(classifier, 'classes_') else '?'
                self.logger.info(f"ML pipeline загружен: {n} классов")
            else:
                self.model = loaded
                self.vectorizer = _joblib.load(VECTORIZER_PATH)
                self.logger.info(
                    f"ML модель загружена: {len(self.model.classes_)} классов"
                )
        except FileNotFoundError:
            self.logger.error("ML-модель не найдена! Запустите ml_model/train_model.py")
        except Exception as e:
            self.logger.error(f"Ошибка загрузки ML-модели: {e}")

    @property
    def is_ready(self):
        return self.pipeline is not None or (
            self.model is not None and self.vectorizer is not None
        )

    def _get_classifier(self):
        if self.pipeline:
            return self.pipeline.named_steps.get('classifier', self.pipeline)
        return self.model

    def predict(self, text):
        if not self.is_ready:
            return 'unknown', 0.0

        processed = text.lower().strip()
        try:
            if self.pipeline:
                intent = self.pipeline.predict([processed])[0]
                if hasattr(self.pipeline, 'predict_proba'):
                    probs = self.pipeline.predict_proba([processed])[0]
                    confidence = float(max(probs))
                else:
                    confidence = 0.99
            else:
                vec = self.vectorizer.transform([processed])
                intent = self.model.predict(vec)[0]
                probs = self.model.predict_proba(vec)[0]
                confidence = float(max(probs))

            return intent, confidence
        except Exception as e:
            self.logger.error(f"Ошибка предсказания: {e}")
            return 'unknown', 0.0

    def predict_detailed(self, text):
        if not self.is_ready:
            return {
                'text': text, 'intent': 'unknown',
                'confidence': 0.0, 'probabilities': {}
            }

        processed = text.lower().strip()
        try:
            if self.pipeline:
                intent = self.pipeline.predict([processed])[0]
                if hasattr(self.pipeline, 'predict_proba'):
                    probs = self.pipeline.predict_proba([processed])[0]
                else:
                    probs = []
            else:
                vec = self.vectorizer.transform([processed])
                intent = self.model.predict(vec)[0]
                probs = self.model.predict_proba(vec)[0]

            classifier = self._get_classifier()
            classes = classifier.classes_ if hasattr(classifier, 'classes_') else []

            probabilities = {}
            if len(probs) > 0 and len(classes) > 0:
                probabilities = {
                    cls: float(p) for cls, p in zip(classes, probs)
                }

            return {
                'text': text,
                'intent': intent,
                'confidence': float(max(probs)) if len(probs) > 0 else 0.99,
                'probabilities': probabilities,
            }
        except Exception as e:
            self.logger.error(f"Ошибка предсказания: {e}")
            return {
                'text': text, 'intent': 'unknown',
                'confidence': 0.0, 'probabilities': {}
            }

    def is_confident(self, text, threshold=0.35):
        _, conf = self.predict(text)
        return conf >= threshold
