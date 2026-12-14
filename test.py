import csv
import json
import tempfile
import unittest
from pathlib import Path

from main import extract_price, write_predictions
from parser_ml import extract_price as extract_price_ml


def message(side, text):
    return {"side": side, "text": text}


class ExtractPriceTests(unittest.TestCase):
    def test_seller_price_and_buyer_disagreement_are_not_a_buyer_price(self):
        messages = [
            message(False, "Торг возможен?"),
            message(True, "За 14 тысяч отдам"),
            message(False, "Дорого"),
        ]
        self.assertEqual(extract_price(messages), "NONE")

    def test_buyer_maximum_counts_even_if_seller_does_not_accept(self):
        messages = [
            message(True, "За 14 тысяч отдам"),
            message(False, "У меня максимум 12 тысяч"),
            message(True, "Нет, дешевле не продам"),
        ]
        self.assertEqual(extract_price(messages), "12 тысяч")

    def test_range_uses_upper_endpoint_and_preserves_format(self):
        messages = [
            message(False, "Мой бюджет — от 10 000 до 12 500 руб.?"),
        ]
        self.assertEqual(extract_price(messages), "12 500 руб.")

    def test_short_counteroffer_keeps_only_the_price(self):
        messages = [message(False, "За 12 000 рублей?")]
        self.assertEqual(extract_price(messages), "12 000 рублей")

    def test_short_price_question_is_detected(self):
        messages = [message(False, "7000?")]
        self.assertEqual(extract_price(messages), "7000")

    def test_price_spelling_and_case_are_preserved(self):
        messages = [message(False, "За 12,5К заберу")]
        self.assertEqual(extract_price(messages), "12,5К")

    def test_alternate_thousands_notation_is_preserved(self):
        messages = [
            message(False, "За 300 т р рассматриваете продажу?"),
        ]
        self.assertEqual(extract_price(messages), "300 т р")

    def test_word_price_is_extracted(self):
        messages = [message(False, "За сто заберу?")]
        self.assertEqual(extract_price(messages), "сто")

    def test_highest_of_buyer_offers_is_returned(self):
        messages = [
            message(False, "За 12,5К заберу"),
            message(True, "Не подходит"),
            message(False, "Могу максимум 13 тысяч"),
        ]
        self.assertEqual(extract_price(messages), "13 тысяч")

    def test_discount_delivery_and_trade_in_surcharge_are_not_prices(self):
        messages = [
            message(
                False,
                "За 12,5к заберу, скидка 2 тыс., доставка 500 руб., "
                "при обмене доплата 3 тыс.",
            ),
        ]
        self.assertEqual(extract_price(messages), "12,5к")

    def test_agreement_does_not_adopt_seller_price(self):
        messages = [
            message(True, "Отдам за 14 тысяч"),
            message(False, "Договорились"),
        ]
        self.assertEqual(extract_price(messages), "NONE")

    def test_empty_dialogue_returns_none(self):
        self.assertEqual(extract_price([]), "NONE")

    def test_buyer_offer_after_za_is_parsed(self):
        messages = [
            message(False, "Здравствуйте за 700 куплю"),
            message(True, "Ой, как хорошо"),
            message(True, "За 500 отдам"),
        ]
        self.assertEqual(extract_price_ml(messages), "700")

    def test_ml_parser_removes_dot_after_price_unit(self):
        cases = {
            "За 2000 р.": "2000 р",
            "За 2500 руб.": "2500 руб",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(
                    extract_price_ml([message(False, text)]),
                    expected,
                )

        dialogue = [
            message(False, "Здравствуйте! Торг возможен?"),
            message(True, "Не интересно."),
            message(False, "А Вы какой минимум видите?"),
            message(False, "2000 р."),
        ]
        self.assertEqual(extract_price_ml(dialogue), "2000 р")

    def test_csv_output_preserves_string_ids_and_quotes_comma_prices(self):
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "test.csv"
            output_path = Path(directory) / "answer.csv"
            with input_path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=["chat_id", "vertical", "payload"])
                writer.writeheader()
                writer.writerow(
                    {
                        "chat_id": "007",
                        "vertical": "Goods",
                        "payload": json.dumps(
                            [message(False, "За 12,5к заберу")], ensure_ascii=False
                        ),
                    }
                )

            write_predictions(input_path, output_path)

            with output_path.open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(rows, [{"chat_id": "007", "target_price": "12,5к"}])
            self.assertIn('"12,5к"', output_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
