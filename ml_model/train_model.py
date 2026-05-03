import os
import random
import re
import pandas as pd
import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.model_selection import (
    train_test_split, cross_val_score, StratifiedKFold
)
from sklearn.metrics import classification_report, accuracy_score
import warnings

warnings.filterwarnings('ignore')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(SCRIPT_DIR, 'dataset.csv')
MODEL_PATH = os.path.join(SCRIPT_DIR, 'intent_model.pkl')
VECTORIZER_PATH = os.path.join(SCRIPT_DIR, 'intent_vectorizer.pkl')
LABELS_PATH = os.path.join(SCRIPT_DIR, 'intent_labels.pkl')

random.seed(42)
np.random.seed(42)

TYPO_MAP = {
    'а': 'о', 'о': 'а', 'е': 'и', 'и': 'е',
    'д': 'т', 'т': 'д', 'б': 'п', 'п': 'б',
    'г': 'к', 'к': 'г', 'в': 'ф', 'ф': 'в',
    'з': 'с', 'с': 'з', 'ж': 'ш', 'ш': 'ж',
}


def augment_text(text: str) -> list[str]:
    words = text.split()
    results = []

    # 1. Перестановка двух случайных слов
    if len(words) >= 2:
        shuffled = words.copy()
        i, j = random.sample(range(len(shuffled)), 2)
        shuffled[i], shuffled[j] = shuffled[j], shuffled[i]
        results.append(' '.join(shuffled))

    # 2. Удаление случайного слова
    if len(words) >= 3:
        idx = random.randint(0, len(words) - 1)
        results.append(' '.join(words[:idx] + words[idx + 1:]))

    # 3. Дублирование слова
    if len(words) >= 2:
        idx = random.randint(0, len(words) - 1)
        results.append(' '.join(words[:idx] + [words[idx], words[idx]] + words[idx + 1:]))

    # 4. Опечатка — замена одной буквы
    if len(text) >= 4:
        chars = list(text)
        pos = random.randint(1, len(chars) - 2)  # не трогаем первую/последнюю
        if chars[pos] in TYPO_MAP:
            chars[pos] = TYPO_MAP[chars[pos]]
            results.append(''.join(chars))

    # 5. Пропуск буквы
    if len(text) >= 5:
        chars = list(text)
        pos = random.randint(1, len(chars) - 2)
        if chars[pos] != ' ':
            del chars[pos]
            results.append(''.join(chars))

    # 6. Добавление слова-паразита в начало/конец
    fillers = ['ну', 'эм', 'а', 'э', 'ой', 'хм', 'так', 'ну вот', 'слушай']
    if random.random() < 0.5:
        results.append(random.choice(fillers) + ' ' + text)
    else:
        results.append(text + ' ' + random.choice(fillers))

    return results


def augment_dataset(df: pd.DataFrame, target_per_class: int = 80) -> pd.DataFrame:

    print(f"\n Аугментация (цель: {target_per_class}/класс)...")
    new_rows = []

    for intent in df['intent'].unique():
        texts = df[df['intent'] == intent]['text'].tolist()
        current = len(texts)
        if current >= target_per_class:
            continue

        needed = target_per_class - current
        existing = set(texts)
        added = 0

        for _ in range(needed * 5):
            if added >= needed:
                break
            source = random.choice(texts)
            for variant in augment_text(source):
                v = variant.lower().strip()
                if v and v not in existing and added < needed:
                    new_rows.append({'text': v, 'intent': intent})
                    existing.add(v)
                    added += 1

        print(f"   {intent:15} {current:3} → {current + added:3} (+{added})")

    if new_rows:
        df = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
    return df


def load_dataset():
    print("\n📥 Загрузка датасета...")
    df = pd.read_csv(DATASET_PATH)
    df = df.dropna().drop_duplicates(subset=['text'])
    df['text'] = df['text'].str.lower().str.strip()
    print(f"   ✓ {len(df)} уникальных примеров, {df['intent'].nunique()} классов")
    return df


def show_stats(df, title="СТАТИСТИКА"):
    print(f"\n{'=' * 60}")
    print(f"📊 {title}")
    print('=' * 60)
    counts = df['intent'].value_counts().sort_values(ascending=False)
    for intent, count in counts.items():
        pct = count / len(df) * 100
        bar = '█' * int(pct) + '░' * (15 - int(pct))
        print(f"  {intent:15} {bar} {count:3} ({pct:4.1f}%)")
    print(f"  {'─'*45}")
    print(f"  Итого: {len(df)} примеров, {df['intent'].nunique()} классов")

# обучение

def build_vectorizer():
    return FeatureUnion([
        ('char', TfidfVectorizer(
            analyzer='char_wb',
            ngram_range=(2, 4),
            max_features=500,
            sublinear_tf=True,
        )),
        ('word', TfidfVectorizer(
            analyzer='word',
            ngram_range=(1, 2),
            max_features=300,
            sublinear_tf=True,
        )),
    ])


def train_and_evaluate(X, y):
    print("\n" + "=" * 60)
    print("🤖 ОБУЧЕНИЕ")
    print("=" * 60)

    vectorizer = build_vectorizer()

    # Оценка на split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )
    print(f"\n📂 Оценка: Train={len(X_train)} | Test={len(X_test)}")

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    print(f"📈 Признаков: {X_train_vec.shape[1]}")

    # Модель для оценки
    svc = LinearSVC(C=1.0, class_weight='balanced', max_iter=5000,
                    dual='auto', random_state=42)
    eval_model = CalibratedClassifierCV(svc, cv=3)
    eval_model.fit(X_train_vec, y_train)

    y_pred = eval_model.predict(X_test_vec)
    test_acc = accuracy_score(y_test, y_pred)
    print(f"\n📋 Test Accuracy (split): {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(classification_report(y_test, y_pred, digits=3, zero_division=0))

    # Кросс-валидация на всех данных
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    X_all_vec = vectorizer.fit_transform(X)

    svc_cv = LinearSVC(C=1.0, class_weight='balanced', max_iter=5000,
                       dual='auto', random_state=42)
    cv_scores = cross_val_score(svc_cv, X_all_vec, y, cv=cv, scoring='accuracy')
    print(f"🔄 5-fold CV (все данные): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    for i, s in enumerate(cv_scores, 1):
        print(f"   Fold {i}: {s:.4f}")

    # Финальная модель на ВСЕХ данных
    print("\n🏆 Обучаю финальную модель на ВСЕХ данных...")
    final_vectorizer = build_vectorizer()
    X_final = final_vectorizer.fit_transform(X)

    final_svc = LinearSVC(C=1.0, class_weight='balanced', max_iter=5000,
                          dual='auto', random_state=42)
    final_model = CalibratedClassifierCV(final_svc, cv=5)
    final_model.fit(X_final, y)

    train_pred = final_model.predict(X_final)
    train_acc = accuracy_score(y, train_pred)
    print(f"   Train Accuracy (sanity): {train_acc:.4f} ({train_acc*100:.2f}%)")

    return final_model, final_vectorizer, test_acc, cv_scores.mean()

# экспорт

def save_artifacts(model, vectorizer):
    pipeline = Pipeline([
        ('vectorizer', vectorizer),
        ('classifier', model),
    ])
    joblib.dump(pipeline, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)

    classes = list(model.classes_) if hasattr(model, 'classes_') else []
    joblib.dump(classes, LABELS_PATH)

    print(f"\n💾 Сохранено:")
    print(f"   • {MODEL_PATH}")
    print(f"   • {VECTORIZER_PATH}")
    print(f"   • {LABELS_PATH}")
    print(f"   Классы ({len(classes)}): {', '.join(sorted(classes))}")


def demo(model, vectorizer):
    print("\n" + "=" * 60)
    print("🧪 ДЕМО")
    print("=" * 60)

    examples = [
        'привет как дела', 'какая погода в питере', 'сколько время',
        'посчитай 5+3', 'пока', 'помоги мне', 'меня зовут артём',
        'спасибо большое', 'ты молодец', 'кто ты такой',
        'что мы обсуждали', 'забудь всё', 'покажи логи',

        'какая температура завтра', 'привет боб', 'калькулятор',
        'благодарочка', 'ты крутой', 'удали историю', 'ты нейросеть',
        'я влад', 'огонь',

        'прввт', 'здрвствуйте', 'прагноз пагоды', 'скока время',
        'пасчитай', 'чё умеешь', 'покажь логи', 'здаров',

        'ну здарова', 'чё там по погоде', 'который щас час',
        'давай считать', 'ну пока давай', 'хелп ми',
    ]

    for text in examples:
        processed = text.lower().strip()
        vec = vectorizer.transform([processed])
        intent = model.predict(vec)[0]
        if hasattr(model, 'predict_proba'):
            conf = max(model.predict_proba(vec)[0]) * 100
        else:
            conf = 99.0
        emoji = '🟢' if conf >= 70 else ('🟡' if conf >= 40 else '🔴')
        print(f"  {emoji} {text:35} → {intent:15} ({conf:5.1f}%)")


def main():
    print("=" * 60)
    print("🚀 ОБУЧЕНИЕ МОДЕЛИ")
    print("=" * 60)

    df = load_dataset()
    show_stats(df, "ИСХОДНЫЙ ДАТАСЕТ")

    df = augment_dataset(df, target_per_class=80)
    df = df.drop_duplicates(subset=['text'])
    show_stats(df, "ПОСЛЕ АУГМЕНТАЦИИ")

    X = df['text'].tolist()
    y = df['intent'].tolist()

    model, vectorizer, test_acc, cv_acc = train_and_evaluate(X, y)
    save_artifacts(model, vectorizer)
    demo(model, vectorizer)

    print("\n" + "=" * 60)
    print(f"✨ ФИНАЛ: Test={test_acc:.4f} | CV={cv_acc:.4f}")
    print("=" * 60 + "\n")


if __name__ == '__main__':
    main()
