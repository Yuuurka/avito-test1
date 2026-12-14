import csv
from typing import Any
from show_dialogs import show_dialog
from parser_ml import write_predictions

write_predictions()

def check_accuracy(
    result: list[tuple[str, Any]],
    target: list[tuple[str, Any]],
) -> None:
    target_map: dict[str, Any] = {row[0].strip(): row[1] for row in target}

    total = matched = 0
    mismatches: list[tuple[str, Any, Any]] = []
    missing_in_target: list[str] = []

    for rid, rval in result:
        rid = rid.strip()
        total += 1
        if rid not in target_map:
            missing_in_target.append(rid)
            continue
        tval = target_map[rid]
        if rval == tval:
            matched += 1
        else:
            mismatches.append((rid, rval, tval))

    accuracy = (matched / total * 100) if total else 0.0

    with open("accuracy.txt", "w", encoding="utf-8") as f:
        f.write(f"Всего пар:   {total}\n")
        f.write(f"Совпадений:  {matched}\n")
        f.write(f"Точность:    {accuracy:.2f}%\n")
        if mismatches:
            f.write(f"\nНе сошлись ({len(mismatches)}):")
            for rid, rval, tval in mismatches:
                f.write(show_dialog(rid))
                print(f"  id={rid!r}: result={rval!r} != target={tval!r}")
                f.write(f"  id={rid!r}: result={rval!r} != target={tval!r}")

        if missing_in_target:
            f.write(f"\nЕсть в result, но нет в target ({len(missing_in_target)}):")
            for rid in missing_in_target:
                print(f"  id={rid!r}")
                f.write(f"  id={rid!r}")

    print(f"Всего пар:   {total}")
    print(f"Совпадений:  {matched}")
    print(f"Точность:    {accuracy:.2f}%")

with open("answer.csv", "r", encoding="utf-8", newline="") as r:
    reader = csv.reader(r)
    next(reader, None)  # пропускаем заголовок
    result = [(row[0], row[1]) for row in reader if len(row) >= 2]

with open("val.csv", "r", encoding="utf-8", newline="") as v:
    reader = csv.reader(v)
    next(reader, None)  # пропускаем заголовок
    target = [(row[0], row[3]) for row in reader if len(row) >= 4]

check_accuracy(result, target)