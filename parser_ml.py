import csv
import json
import re
from collections.abc import Sequence, Mapping
from decimal import Decimal
from pathlib import Path
from typing import Any

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

_NUMBER = r"(?:\d{1,3}(?:[ \u00a0.,'’]\d{3})+|\d+)(?:[,.]\d+)?"
_UNIT = (
    r"(?:тысяч(?:а|и)?|тыщ\w*|тыс\.?|тр\.?|т(?:\s*\.?\s*р\.?)?|к|"
    r"млн|мл|мил(?:лион(?:а|ов)?)?|лям(?:чик)?|"
    r"руб(?:лей|ля|ль|\.?)?|р\.?|₽|доллар(?:а|ов)?|€|\$)"
)
_PRICE_PATTERN = re.compile(
    rf"(?P<number>{_NUMBER})"
    rf"(?P<unit>\s*{_UNIT}(?![A-Za-zА-Яа-я]))?"
    rf"(?P<extra>\s+\d{{1,3}})?"
    rf"(?P<currency>\s*(?:руб(?:лей|ля|ль|\.?)?|р\.?|₽)(?![A-Za-zА-Яа-я]))?"
    rf"(?P<period>\s*/\s*(?:мес(?:яц(?:а|ев)?)?|год))?",
    re.IGNORECASE,
)

_WORD_NUMBER = (
    r"(?:один|одна|одно|одну|одного|два|две|двух|три|тр[её]х|"
    r"четыре|пять|шесть|семь|восемь|девять|десять|"
    r"одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|"
    r"шестнадцать|семнадцать|восемнадцать|девятнадцать|"
    r"двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|"
    r"восемьдесят|девяносто|сто|сотку|сотня|сотню|двести|"
    r"тр[её]хсот|триста|четыреста|пятьсот|шестьсот|семьсот|"
    r"восемьсот|девятьсот|тысяча|тысячу|тыщу|тыщи|тыщ|тысяч|"
    r"миллион\w*|мильон\w*|миллиончик|лям\w*|лимон|"
    r"полмиллиона|полтора|полторы|полтинник|десятку|единичку|"
    r"косарь|пят[её]рку|двестиписят)"
)
_WORD_AMOUNT_PATTERN = re.compile(
    rf"\b(?P<amount>{_WORD_NUMBER}(?:[\s-]+{_WORD_NUMBER}){{0,3}}"
    rf"(?:\s+{_UNIT})?)\b",
    re.IGNORECASE,
)

_PRICE_CUE = re.compile(
    r"\b(?:за|максимум|макс\.?|максимальн\w*|бюджет\w*|"
    r"не\s+(?:более|больше|выше|дороже)|предлага\w*|предлож\w*|"
    r"могу|можем|готов\w*|согласен|согласна|устроит|подходит|договор\w*|"
    r"приемлем\w*|рассчитыва\w*|потрачу|заберу|возьму|куплю|"
    r"заплачу|заплатить|отдам|дать|дам|сделайте|сможем|договор\w*|"
    r"уступ\w*|продад\w*|отдад\w*|цен\w*|стоимост\w*|сумм\w*|"
    r"торг\w*|край\w*|сниз\w*|в\s+пределах|рассмотр\w*|подум\w*|"
    r"платить|оплатить|купить|моя\s+цена|у\s+меня|интересн\w*|"
    r"купил\w*|забрал\w*|обсуждаем\w*|по\s+рукам|обговор\w*|думал\w*|"
    r"в\s+районе|нормальн\w*|пойд[её]т)\b",
    re.IGNORECASE,
)
_WORD_PRICE_CUE = re.compile(
    r"\b(?:за|бюджет\w*|максимум|макс\.?|предлага\w*|предлож\w*|"
    r"цен\w*|сумм\w*|устроит|приемлем\w*|могу|готов\w*|заберу|"
    r"отдам|куплю|стоимост\w*|сколько\s+за|по\s+рукам)\b",
    re.IGNORECASE,
)
_SELLER_PRICE_PROMPT = re.compile(
    r"\b(?:бюджет|цен[ауы]|сумм[ауы]|торг|сколько\s+готов|"
    r"какой\s+порядок|последн\w*\s+цен|напишите.*(?:цен|бюджет))\b",
    re.IGNORECASE,
)
_SELLER_PRICE_RESPONSE = re.compile(
    r"\d[\d\s.,’']*(?:тыс|т\.?р?\.?|к|млн|мил|руб|₽)|"
    r"^\s*\d+(?:[.,]\d+)?(?:\s+(?:и\s+он\s+твой|край))?\s*[.!?]?\s*$",
    re.IGNORECASE,
)
_QUOTED_PRICE = re.compile(r"\b(?:у\s+вас\s+цен\w*|у\s+другого)\b", re.IGNORECASE)
_PRICE_REJECTION = re.compile(
    r"\b(?:дорого|не\s+(?:подходит|устраивает|готов(?:а|ы)?|приемлем\w*)|"
    r"обычно|в\s+среднем|просят|рынок|видел|слышал|удачи)\b",
    re.IGNORECASE,
)
_NON_PRICE_CUE = re.compile(
    r"\b(?:скидк\w*|доставк\w*|доплат\w*|обмен\w*|пробег\w*|"
    r"модел\w*|артикул\w*|двигател\w*|атмосфер\w*|свап\w*|"
    r"айфон|iphone|андроид|диаметр\w*|размер\w*|вес\w*|рост\w*|чел\w*|чис\w*|год\w*|"
    r"кв\.?\s*м|мм\b|см\b|км\b|гб\b|мл\b|метр\w*|этаж\w*|"
    r"комнат\w*|штук\w*|\bшт\b|"
    r"(?:январ\w*|феврал\w*|март\w*|апрел\w*|май\b|июн\w*|июл\w*|август\w*|"
    r"сентябр\w*|октябр\w*|ноябр\w*|декабр\w*)"
    r"(?:\s+(?:с\s+)?\d{1,2}(?:\s*(?:-|–|—|до)\s*\d{1,2})?)?|"
    r"телефон\w*|номер\w*|посетител\w*|комисси\w*|"
    r"час\w*|минут\w*|процент\w*|какие\b|остал\w*)",
    re.IGNORECASE,
)
_RANGE_SEPARATOR = re.compile(r"^\s*(?:-|–|—|до)\s*$", re.IGNORECASE)
_WORD_VALUES = {
    "один": 1, "одна": 1, "одно": 1, "одну": 1, "одного": 1,
    "два": 2, "две": 2, "двух": 2, "три": 3, "трех": 3, "трёх": 3,
    "четыре": 4, "пять": 5, "шесть": 6, "семь": 7, "восемь": 8,
    "девять": 9, "десять": 10, "одиннадцать": 11, "двенадцать": 12,
    "тринадцать": 13, "четырнадцать": 14, "пятнадцать": 15,
    "шестнадцать": 16, "семнадцать": 17, "восемнадцать": 18,
    "девятнадцать": 19, "двадцать": 20, "тридцать": 30, "сорок": 40,
    "пятьдесят": 50, "шестьдесят": 60, "семьдесят": 70,
    "восемьдесят": 80, "девяносто": 90, "сто": 100, "сотку": 100,
    "сотня": 100, "сотню": 100, "двести": 200, "трехсот": 300,
    "трёхсот": 300, "триста": 300, "четыреста": 400, "пятьсот": 500,
    "шестьсот": 600, "семьсот": 700, "восемьсот": 800,
    "девятьсот": 900, "тысяча": 1_000, "тысячу": 1_000,
    "тыщу": 1_000, "тыщи": 1_000, "тыщ": 1_000, "тысяч": 1_000,
    "миллион": 1_000_000, "мильон": 1_000_000, "лям": 1_000_000,
    "лимон": 1_000_000, "полмиллиона": 500_000, "полтинник": 50,
    "десятку": 10, "единичку": 1, "косарь": 1_000, "пятёрку": 5,
    "пятерку": 5, "двестиписят": 250, "полтора": 1.5, "полторы": 1.5,
}
_REDACTED_OR_ESCAPE = re.compile(r"<[^>]*>|\\u[0-9a-f]{4,8}", re.IGNORECASE)


def _numeric_value(match: re.Match[str]) -> Decimal:
    number = match.group("number")
    if re.fullmatch(r"\d{1,3}(?:[ \u00a0.,'’]\d{3})+", number):
        normalized = re.sub(r"[ \u00a0.,'’]", "", number)
    else:
        normalized = number.replace(",", ".")

    value = Decimal(normalized)
    unit = (match.group("unit") or "").lower().strip()

    if re.search(r"(?:тыс|тысяч|тыщу|тыщи|тр\.?|т(?:\s*\.?\s*р\.?)?|к)$", unit):
        value *= 1_000
    elif re.search(r"(?:млн|мил|лям|лимон)", unit):
        value *= 1_000_000

    if match.group("extra"):
        value += Decimal(match.group("extra")) * 1_000

    return value


def _word_value(text: str) -> Decimal:
    words = re.findall(r"[а-яё]+", text.lower())

    values = [_WORD_VALUES[word] for word in words if word in _WORD_VALUES]

    if not values:
        return Decimal(0)

    return Decimal(sum(values))


def _short_message(text: str) -> bool:
    cleaned = re.sub(r"<[^>]+>", " ", text)
    cleaned = re.sub(r"[^\w\s]", " ", cleaned, flags=re.UNICODE)
    words = cleaned.split()

    fillers = {
        "здравствуйте", "добрый", "доброе", "день", "вечер", "утро",
        "привет", "спасибо", "пожалуйста", "ок", "ага",
    }

    return len([word for word in words if word.lower() not in fillers]) <= 5


def _matching_text(text: str) -> str:
    return _REDACTED_OR_ESCAPE.sub(lambda match: " " * len(match.group()), text)


_TRAILING_UNIT_DOT = re.compile(
    r"(?:^|\s)(?:р|руб(?:лей|ля|ль)?|тыс(?:\.?)?|тысяч(?:а|и|у|ей)?|"
    r"т(?:\s*\.?\s*р)?|млн(?:\.?)?|мил(?:лион(?:а|ов)?)?)\s*\.$",
    re.IGNORECASE,
)


def _normalize_amount_format(amount: str) -> str:
    if _TRAILING_UNIT_DOT.search(amount):
        return amount[:-1].rstrip()
    return amount


def _find_candidates(messages: Sequence[Mapping[str, Any]]) -> list[tuple[Decimal, int, str]]:
    candidates: list[tuple[Decimal, int, str]] = []
    global_position = 0

    for index, message in enumerate(messages):
        if message.get("side") is not False:
            global_position += len(str(message.get("text", ""))) + 1
            continue

        text = message.get("text", "")
        if not isinstance(text, str):
            raise TypeError("Текст сообщения должен быть строкой")

        matching_text = _matching_text(text)

        matches: list[tuple[int, int, str, Decimal, re.Match[str] | None]] = []

        for match in _PRICE_PATTERN.finditer(matching_text):
            matches.append(
                (match.start(), match.end(), text[match.start():match.end()].strip(), _numeric_value(match), match)
            )

        numeric_spans = [(start, end) for start, end, *_ in matches]

        for match in _WORD_AMOUNT_PATTERN.finditer(matching_text):
            if any(start < match.end() and match.start() < end for start, end in numeric_spans):
                continue
            matches.append(
                (match.start(), match.end(), text[match.start():match.end()].strip(),
                 _word_value(match.group("amount")), None)
            )

        matches.sort(key=lambda item: (item[0], -(item[1] - item[0])))

        for match_index, (start, end, amount, value, numeric_match) in enumerate(matches):
            nearby_start = max(0, start-45)
            nearby_end = min(len(text), end+45)
            context = matching_text[nearby_start:nearby_end]
            before = matching_text[max(0, start-32):start]
            after = matching_text[end:min(len(text), end+32)]

            if _QUOTED_PRICE.search(before):
                continue

            if _QUOTED_PRICE.search(after):
                continue

            non_price_after = _NON_PRICE_CUE.search(after)
            non_price_before = _NON_PRICE_CUE.search(before)

            price_before = _PRICE_CUE.search(before)

            if non_price_before or (
                    non_price_after
                    and not price_before
                    and not _PRICE_PATTERN.search(after, non_price_after.end())
                    and not _WORD_AMOUNT_PATTERN.search(after, non_price_after.end())
            ):
                continue

            if _PRICE_REJECTION.search(context):
                continue

            if match_index + 1 < len(matches):
                next_start = matches[match_index + 1][0]
                between = text[end:next_start]

                if _RANGE_SEPARATOR.fullmatch(between):
                    continue

            explicit_price_context = bool(_PRICE_CUE.search(context))

            question_context = "?" in matching_text[max(0, start - 8):min(len(text), end + 8)]

            previous_seller = next(
                (
                    str(previous.get("text", "")) for previous in reversed(messages[:index]) if previous.get("side") is True
                ), ""
            )

            previous_seller_context = " ".join(
                str(previous.get("text", "")) for previous in messages[:index] if previous.get("side") is True
            )

            next_seller = next(
                (
                    str(following.get("text", "")) for following in messages[index + 1:] if following.get("side") is True
                ), ""
            )

            seller_prompt = bool(_SELLER_PRICE_PROMPT.search(previous_seller))
            seller_prompt = seller_prompt or bool(_SELLER_PRICE_PROMPT.search(previous_seller_context[-500:]))

            seller_price_reply = bool(_SELLER_PRICE_RESPONSE.search(_matching_text(next_seller)))

            next_buyer_offer = (
                index + 1 < len(messages) and messages[index + 1].get("side") is False
                and bool(_PRICE_CUE.search(str(messages[index + 1].get("text", ""))))
            )

            bare_amount = (
                numeric_match is not None and len(re.sub(r"\D", "", numeric_match.group("number"))) >= 2
                and re.fullmatch(r"[\W_]*" + re.escape(amount) + r"[\W_]*", matching_text) is not None
            )

            short_offer = _short_message(text) and (
                question_context or seller_prompt or seller_price_reply or next_buyer_offer or bare_amount
            )

            if numeric_match is None:
                explicit_price_context = bool(_WORD_PRICE_CUE.search(context))

            if not (explicit_price_context or short_offer):
                continue

            if not explicit_price_context and not short_offer:
                continue

            candidates.append(
                (value, global_position + start, _normalize_amount_format(amount))
            )

        global_position += len(text) + 1

    return candidates


_MODEL_PATH = Path(__file__).with_name("price_model.joblib")


def _normalize_price(text: str) -> Decimal | None:
    if text == "NONE":
        return None

    numeric_match = _PRICE_PATTERN.search(text)
    if numeric_match:
        return _numeric_value(numeric_match)

    word_match = _WORD_AMOUNT_PATTERN.search(text)
    if word_match:
        return _word_value(word_match.group("amount"))

    return None


def _candidate_features(
    messages: Sequence[Mapping[str, Any]],
    vertical: str = "",
) -> tuple[list[str], list[list[float]], list[tuple[Decimal, int, str]]]:
    candidates = _find_candidates(messages)
    texts: list[str] = []
    numerics: list[list[float]] = []

    dialogue_text = " ".join(
        str(message.get("text", ""))
        for message in messages
        if isinstance(message.get("text"), str)
    )
    buyer_text = " ".join(
        str(message.get("text", ""))
        for message in messages
        if message.get("side") is False and isinstance(message.get("text"), str)
    )
    total_chars = max(sum(len(str(message.get("text", ""))) for message in messages), 1)

    for value, position, amount in candidates:
        texts.append(f"{vertical}\n{buyer_text}\n{amount}\n{dialogue_text}")
        numerics.append([
            float(value.log10() if value > 0 else Decimal(0)),
            position / total_chars,
            len(candidates),
        ])

    return texts, numerics, candidates


def _build_model() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=50_000,
            sublinear_tf=True,
        )),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=1_000,
            C=1.0,
        )),
    ])


def train_ml_model(
    input_path: str | Path = "train.csv",
    model_path: str | Path = _MODEL_PATH,
) -> Pipeline:
    texts: list[str] = []
    numerics: list[list[float]] = []
    labels: list[int] = []

    with open(input_path, encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            messages = json.loads(row["payload"])
            target = _normalize_price(str(row["target"]).strip())
            candidate_texts, candidate_numbers, candidates = _candidate_features(
                messages,
                str(row.get("vertical", "")),
            )

            for text, numeric, candidate in zip(
                candidate_texts,
                candidate_numbers,
                candidates,
            ):
                candidate_value = candidate[0]
                texts.append(text)
                numerics.append(numeric)
                labels.append(int(target is not None and candidate_value == target))

    if not texts:
        raise RuntimeError("В train.csv не найдено ни одной цены кандидата")
    if not any(labels):
        raise RuntimeError("Обучающие данные не содержат положительных ценовых кандидатов")

    model = _build_model()
    model.fit([text + "\n" + repr(numeric) for text, numeric in zip(texts, numerics)], labels)

    joblib.dump({"model": model, "version": 1}, model_path)
    return model


def _load_ml_model() -> Pipeline | None:
    if not _MODEL_PATH.exists():
        return None

    try:
        payload = joblib.load(_MODEL_PATH)
        return payload.get("model")
    except (OSError, EOFError, AttributeError, KeyError):
        return None


_ML_MODEL = _load_ml_model()


def extract_price(messages: Sequence[Mapping[str, Any]]) -> str:
    candidates = _find_candidates(messages)

    if not candidates:
        return "NONE"

    rule_result = max(candidates, key=lambda candidate: (candidate[0], candidate[1]))[2]

    if _ML_MODEL is None:
        return rule_result

    candidate_texts, candidate_numbers, ml_candidates = _candidate_features(messages)
    if not ml_candidates:
        return rule_result

    features = [
        text + "\n" + repr(numeric)
        for text, numeric in zip(candidate_texts, candidate_numbers)
    ]

    try:
        probabilities = _ML_MODEL.predict_proba(features)[:, 1]
    except (AttributeError, ValueError):
        return rule_result

    best_index = int(probabilities.argmax())
    if probabilities[best_index] < 0.30:
        return "NONE"

    return ml_candidates[best_index][2]


def write_predictions(
    input_path: str | Path = "test.csv",
    output_path: str | Path = "answer.csv",
) -> None:
    with open(input_path, encoding="utf-8", newline="") as source:
        rows = csv.DictReader(source)
        with open(output_path, "w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(
                output,
                fieldnames=["chat_id", "target_price"],
                quoting=csv.QUOTE_MINIMAL,
            )
            writer.writeheader()
            for row in rows:
                messages = json.loads(row["payload"])
                target_price = extract_price(messages)
                writer.writerow(
                    {"chat_id": str(row["chat_id"]), "target_price": target_price}
                )


if __name__ == "__main__":
    if not _MODEL_PATH.exists():
        train_ml_model("train.csv", _MODEL_PATH)
    write_predictions()

