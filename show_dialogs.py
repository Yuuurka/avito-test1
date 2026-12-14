import csv, json

def show_dialog(rid):
    text = ""
    with open('val.csv', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            if row['chat_id'] == rid:
                text += f"\n--- Диалог {row['chat_id']}. Категория {row['vertical']} ---\n"
                for msg in json.loads(row['payload']):
                    role = "Покупатель" if msg['side'] is False else "Продавец"
                    text += f"{role}: {msg['text']}\n"
    print(text)
    return text