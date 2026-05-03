import os
import re
import json
import random
import argparse

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
)

MODEL_NAME = "DeepPavlov/rubert-base-cased"

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(SCRIPT_DIR, '..', 'ml_model', 'dataset.csv')
OUTPUT_DIR   = os.path.join(SCRIPT_DIR, 'intent_model')
RESULTS_DIR  = os.path.join(SCRIPT_DIR, 'results')
LOGS_DIR     = os.path.join(SCRIPT_DIR, 'logs')


DEFAULT_EPOCHS  = 5
BATCH_SIZE      = 8
LEARNING_RATE   = 2e-5
MAX_SEQ_LEN     = 64
TEST_SIZE       = 0.2
LABEL_SMOOTHING = 0.1
WARMUP_RATIO    = 0.15
TARGET_PER_CLASS = 150
EARLY_STOP_PATIENCE = 2

random.seed(42)
np.random.seed(42)

def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s\+\-\*\/\=\?\!]', '', text)
    return text

TYPO_MAP = {
    'а': 'о', 'о': 'а', 'е': 'и', 'и': 'е',
    'д': 'т', 'т': 'д', 'б': 'п', 'п': 'б',
    'г': 'к', 'к': 'г', 'в': 'ф', 'ф': 'в',
    'з': 'с', 'с': 'з', 'ж': 'ш', 'ш': 'ж',
}

SYNONYM_MAP = {
    'привет':     ['здравствуй', 'хай', 'приветик', 'здорово', 'здравствуйте'],
    'пока':       ['до свидания', 'давай', 'бывай', 'чао', 'до встречи'],
    'погода':     ['температура', 'прогноз', 'климат', 'осадки'],
    'время':      ['час', 'который час', 'сколько времени', 'часы'],
    'посчитай':   ['вычисли', 'подсчитай', 'сколько будет', 'реши'],
    'помоги':     ['помощь', 'подскажи', 'что умеешь', 'что можешь'],
    'спасибо':    ['благодарю', 'благодарочка', 'спс', 'сенкс', 'мерси'],
    'молодец':    ['умница', 'красавчик', 'крутой', 'огонь', 'топ'],
    'кто':        ['что', 'какой', 'расскажи о себе'],
    'забудь':     ['удали', 'очисти', 'сотри', 'убери'],
    'история':    ['переписка', 'разговор', 'диалог', 'беседа'],
    'логи':       ['журнал', 'лог', 'записи', 'отчёт'],
}

FILLERS = ['ну', 'эм', 'а', 'слушай', 'так', 'хм', 'ой', 'эй', 'короче']


def augment_text(text: str) -> list[str]:
    words = text.split()
    results = []

    # 1. Перестановка двух слов
    if len(words) >= 2:
        w = words.copy()
        i, j = random.sample(range(len(w)), 2)
        w[i], w[j] = w[j], w[i]
        results.append(' '.join(w))

    # 2. Удаление случайного слова
    if len(words) >= 3:
        idx = random.randint(0, len(words) - 1)
        results.append(' '.join(words[:idx] + words[idx+1:]))

    # 3. Дублирование слова
    if len(words) >= 2:
        idx = random.randint(0, len(words) - 1)
        results.append(' '.join(words[:idx] + [words[idx], words[idx]] + words[idx+1:]))

    # 4. Опечатка — замена одной буквы
    if len(text) >= 4:
        chars = list(text)
        pos = random.randint(1, len(chars) - 2)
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

    # 6. Слово-паразит в начало или конец
    filler = random.choice(FILLERS)
    results.append(filler + ' ' + text if random.random() < 0.5 else text + ' ' + filler)

    # 7. Замена слова синонимом
    for word, synonyms in SYNONYM_MAP.items():
        if word in text:
            syn = random.choice(synonyms)
            results.append(text.replace(word, syn, 1))
            break

    return results


def augment_dataset(df: pd.DataFrame, target: int = TARGET_PER_CLASS) -> pd.DataFrame:
    print(f"\n Аугментация (цель: {target} на класс)...")
    new_rows = []

    for intent in df['intent'].unique():
        texts  = df[df['intent'] == intent]['text'].tolist()
        current = len(texts)
        if current >= target:
            continue

        needed  = target - current
        existing = set(texts)
        added   = 0

        for _ in range(needed * 8):
            if added >= needed:
                break
            source = random.choice(texts)
            for variant in augment_text(source):
                v = normalize_text(variant)
                if v and v not in existing and added < needed:
                    new_rows.append({'text': v, 'intent': intent})
                    existing.add(v)
                    added += 1

        print(f"   {intent:15} {current:3} → {current + added:3} (+{added})")

    if new_rows:
        df = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
    print(f"   Итого после аугментации: {len(df)} примеров")
    return df


# датасет

class IntentDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels    = labels

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)



def load_and_prepare_data():
    print("\n📥 Загрузка датасета...")
    df = pd.read_csv(DATASET_PATH)
    df = df.dropna().drop_duplicates(subset=['text'])
    df['text'] = df['text'].apply(normalize_text)
    df = df.drop_duplicates(subset=['text'])
    print(f"   ✓ {len(df)} примеров, {df['intent'].nunique()} классов")

    # Аугментация
    df = augment_dataset(df)
    df = df.drop_duplicates(subset=['text']).sample(frac=1, random_state=42).reset_index(drop=True)

    # Маппинг меток
    label2id = {label: idx for idx, label in enumerate(sorted(df['intent'].unique()))}
    id2label = {v: k for k, v in label2id.items()}
    df['label'] = df['intent'].map(label2id)

    num_labels = len(label2id)
    print(f"\n📊 Классы ({num_labels}):")
    for label, idx in sorted(label2id.items(), key=lambda x: x[1]):
        count = len(df[df['intent'] == label])
        print(f"   {idx:2}: {label:15} ({count} примеров)")

    # Разделение
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        df['text'].tolist(),
        df['label'].tolist(),
        test_size=TEST_SIZE,
        random_state=42,
        stratify=df['label'].tolist(),
    )
    print(f"\n📂 Train: {len(train_texts)} | Val: {len(val_texts)}")

    return (train_texts, val_texts, train_labels, val_labels,
            label2id, id2label, num_labels)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    f1  = f1_score(labels, preds, average='macro', zero_division=0)
    return {"accuracy": acc, "f1_macro": f1}


def train_model(num_epochs: int = DEFAULT_EPOCHS):
    print("=" * 65)
    print("🚀 FINE-TUNING RuBERT")
    print("=" * 65)
    print(f"   Модель:          {MODEL_NAME}")
    print(f"   Эпохи:           {num_epochs}")
    print(f"   Batch size:      {BATCH_SIZE}")
    print(f"   Learning rate:   {LEARNING_RATE}")
    print(f"   Label smoothing: {LABEL_SMOOTHING}")
    print(f"   Early stopping:  {EARLY_STOP_PATIENCE} эпохи без улучшения")

    # ── 1. Данные ──
    (train_texts, val_texts, train_labels, val_labels,
     label2id, id2label, num_labels) = load_and_prepare_data()

    # ── 2. Токенизатор ──
    print(f"\n📦 Загрузка токенизатора: {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("🔤 Токенизация...")
    train_enc = tokenizer(train_texts, padding=True, truncation=True,
                          max_length=MAX_SEQ_LEN, return_tensors="pt")
    val_enc   = tokenizer(val_texts,   padding=True, truncation=True,
                          max_length=MAX_SEQ_LEN, return_tensors="pt")

    train_dataset = IntentDataset(train_enc, train_labels)
    val_dataset   = IntentDataset(val_enc,   val_labels)

    # ── 3. Модель ──
    print(f"\n🤖 Загрузка модели: {MODEL_NAME} ({num_labels} классов)...")
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
        hidden_dropout_prob=0.2,          # дропаут в скрытых слоях
        attention_probs_dropout_prob=0.2, # дропаут в attention
    )

    # ── 4. Параметры обучения ──
    use_cpu = not torch.cuda.is_available()
    if use_cpu:
        print("⚠️  CUDA не найдена — обучение на CPU (будет медленнее)")
    else:
        print(f"✅ GPU: {torch.cuda.get_device_name(0)}")

    training_args = TrainingArguments(
        output_dir=RESULTS_DIR,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=10,
        learning_rate=LEARNING_RATE,
        weight_decay=0.01,
        warmup_ratio=WARMUP_RATIO,
        label_smoothing_factor=LABEL_SMOOTHING,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        save_total_limit=2,
        report_to="none",
        use_cpu=use_cpu,
        seed=42,
    )

    # ── 5. Trainer с early stopping ──
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=EARLY_STOP_PATIENCE)],
    )

    # ── 6. Обучение ──
    print("\n" + "=" * 65)
    print("🏋️  НАЧИНАЮ ОБУЧЕНИЕ...")
    print("=" * 65)
    trainer.train()

    # ── 7. Финальная оценка ──
    print("\n" + "=" * 65)
    print("📋 ФИНАЛЬНАЯ ОЦЕНКА")
    print("=" * 65)

    eval_result = trainer.evaluate()
    acc = eval_result['eval_accuracy']
    f1  = eval_result['eval_f1_macro']
    print(f"\n   Val Accuracy: {acc:.4f} ({acc * 100:.2f}%)")
    print(f"   Val F1 macro: {f1:.4f} ({f1 * 100:.2f}%)")
    print(f"   Val Loss:     {eval_result['eval_loss']:.4f}")

    # Подробный classification report
    predictions = trainer.predict(val_dataset)
    preds  = np.argmax(predictions.predictions, axis=-1)
    labels = predictions.label_ids
    target_names = [id2label[i] for i in range(num_labels)]
    print("\n" + classification_report(labels, preds,
                                       target_names=target_names,
                                       digits=4, zero_division=0))

    # ── 8. Сохранение ──
    print(f"\n💾 Сохраняю модель в {OUTPUT_DIR}...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    labels_path = os.path.join(OUTPUT_DIR, 'label_map.json')
    with open(labels_path, 'w', encoding='utf-8') as f:
        json.dump({
            'label2id': label2id,
            'id2label': {str(k): v for k, v in id2label.items()},
        }, f, ensure_ascii=False, indent=2)

    print(f"   ✓ Модель:    {OUTPUT_DIR}")
    print(f"   ✓ Label map: {labels_path}")
    print("\n" + "=" * 65)
    print(f"✨ ГОТОВО! Val Accuracy: {acc:.4f} | F1: {f1:.4f}")
    print("=" * 65)

    return model, tokenizer, label2id, id2label


# ═══════════════════════════════════════════════════════════════
# ПРЕДСКАЗАНИЕ
# ═══════════════════════════════════════════════════════════════

def predict_intent(text: str, model, tokenizer, id2label: dict) -> tuple[str, float]:
    text = normalize_text(text)
    inputs = tokenizer(text, return_tensors="pt",
                       truncation=True, max_length=MAX_SEQ_LEN)
    with torch.no_grad():
        outputs = model(**inputs)
    probs = torch.softmax(outputs.logits, dim=1)[0]
    predicted_class = torch.argmax(outputs.logits, dim=1).item()
    return id2label[predicted_class], probs[predicted_class].item()


# ═══════════════════════════════════════════════════════════════
# ИНТЕРАКТИВНЫЙ ТЕСТ
# ═══════════════════════════════════════════════════════════════

def interactive_test(model, tokenizer, id2label):
    print("\n" + "=" * 65)
    print("💬 ИНТЕРАКТИВНЫЙ ТЕСТ RuBERT")
    print("   'exit' — выход")
    print("=" * 65)

    demo_texts = [
        'привет как дела', 'какая погода в москве', 'сколько время',
        'посчитай 5+3', 'пока', 'помоги мне', 'меня зовут артём',
        'спасибо большое', 'ты молодец', 'кто ты такой',
        'что мы обсуждали', 'забудь всё', 'покажи логи',
        'прввт',           # опечатка
        'пагода в питере', # опечатка
        'чё умеешь',       # сленг
        'здаров',          # сленг
    ]

    print("\n🧪 Демо:")
    for text in demo_texts:
        intent, conf = predict_intent(text, model, tokenizer, id2label)
        emoji = '🟢' if conf >= 0.8 else ('🟡' if conf >= 0.5 else '🔴')
        print(f"  {emoji} {text:35} → {intent:15} ({conf * 100:5.1f}%)")

    print("\n📝 Введи текст:")
    while True:
        try:
            text = input("\n👤 Ты: ").strip()
            if not text:
                continue
            if text.lower() == 'exit':
                print("👋 Пока!")
                break
            intent, conf = predict_intent(text, model, tokenizer, id2label)
            emoji = '🟢' if conf >= 0.8 else ('🟡' if conf >= 0.5 else '🔴')
            print(f"   {emoji} Интент: {intent:15} | Уверенность: {conf * 100:.1f}%")
        except (KeyboardInterrupt, EOFError):
            print("\n👋 Пока!")
            break


# ═══════════════════════════════════════════════════════════════
# ЗАГРУЗКА ГОТОВОЙ МОДЕЛИ
# ═══════════════════════════════════════════════════════════════

def load_saved_model():
    if not os.path.exists(OUTPUT_DIR):
        return None, None, None, None

    print(f"📥 Загрузка модели из {OUTPUT_DIR}...")
    tokenizer = AutoTokenizer.from_pretrained(OUTPUT_DIR)
    model     = AutoModelForSequenceClassification.from_pretrained(OUTPUT_DIR)
    model.eval()

    labels_path = os.path.join(OUTPUT_DIR, 'label_map.json')
    with open(labels_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    label2id = data['label2id']
    id2label = {int(k): v for k, v in data['id2label'].items()}
    print(f"   ✓ Загружено: {len(id2label)} классов")
    return model, tokenizer, label2id, id2label


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description='Fine-tune RuBERT для интентов')
    parser.add_argument('--epochs', type=int, default=DEFAULT_EPOCHS,
                        help=f'Количество эпох (по умолчанию {DEFAULT_EPOCHS})')
    parser.add_argument('--test',   action='store_true',
                        help='Запустить интерактивный тест после обучения')
    parser.add_argument('--load',   action='store_true',
                        help='Загрузить сохранённую модель (без обучения)')
    args = parser.parse_args()

    if args.load:
        model, tokenizer, label2id, id2label = load_saved_model()
        if model is None:
            print("❌ Модель не найдена! Запустите обучение без --load.")
            return
        if args.test:
            interactive_test(model, tokenizer, id2label)
    else:
        model, tokenizer, label2id, id2label = train_model(args.epochs)
        if args.test:
            interactive_test(model, tokenizer, id2label)


if __name__ == '__main__':
    main()