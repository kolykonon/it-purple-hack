import os
import csv
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"


class DataLoader:
    """
    Класс для подгрузки словарей микрокатегорий и данных в целом при
    запуске сервера
    """

    def __init__(self, data_dir: str):
        self.data_dir: str = data_dir

        self.categories: dict[int, dict] = self.serialize_categories()
        self.examples: dict[str, dict] = self.serialize_examples()

    def _load_file(self, filename: str, id_field_title: str) -> dict[int, dict]:
        """
        Метод для загрузки файлов из csv.
        """
        data = {}
        filepath = self.validate_path_existance(filename)
        parsed_data = self.parse_csv(filepath)
        if not parsed_data:
            return data

        # Попробуем найти реальное имя колонки с учетом регистров и лишних пробелов
        keys = list(parsed_data[0].keys())
        key_map = {k.lower(): k for k in keys}
        id_key = None

        # точное совпадение
        if id_field_title in keys:
            id_key = id_field_title
        elif id_field_title.lower() in key_map:
            id_key = key_map[id_field_title.lower()]
        else:
            # поиск по вхождению
            for lk, ak in key_map.items():
                if id_field_title.lower() in lk:
                    id_key = ak
                    break

        # fallback на общие варианты
        if id_key is None:
            for candidate in ("itemid", "id", "mcid"):
                if candidate in key_map:
                    id_key = key_map[candidate]
                    break

        if id_key is None:
            raise ValueError(f"Колонка ID '{id_field_title}' не найдена в файле {filename}")

        for item in parsed_data:
            id_raw = item.get(id_key)
            if id_raw is None:
                continue
            id_str = str(id_raw).strip()
            if not id_str or id_str.lower() in ("null", "none", "-"):
                continue
            try:
                data[int(id_str)] = item
            except ValueError:
                # некорректный id -> пропускаем
                continue
        return data

    def validate_path_existance(self, filename: str) -> str:
        """
        Функция проверки существования пути
        """
        filepath: str = os.path.join(self.data_dir, filename)
        if not os.path.exists(filepath):
            raise ValueError("Ошибка обработки пути к данным.")
        return filepath

    def parse_csv(self, filepath: str) -> list[csv.DictReader]:
        """
        Функция для парсинга сырых данных из csv в словарь.

        Нормализуем имена колонок (strip & lower) и значения (strip), но сохраняем "" для пустых
        полей — чтобы последующая логика могла с ними работать.
        Пытаемся автоматически определить разделитель.
        """
        with open(file=filepath, mode="r", encoding="utf-8-sig", newline='') as file:
            try:
                sample = file.read(4096)
                file.seek(0)
                try:
                    dialect = csv.Sniffer().sniff(sample)
                    reader = csv.DictReader(file, dialect=dialect)
                except Exception:
                    file.seek(0)
                    reader = csv.DictReader(file)
                rows: list[dict] = []
                for raw_row in reader:
                    clean_row: dict = {}
                    for raw_key, raw_val in raw_row.items():
                        if raw_key is None:
                            continue
                        key = raw_key.strip().lower()
                        # Keep empty strings as-is (""), but strip surrounding spaces
                        val = raw_val.strip() if isinstance(raw_val, str) else raw_val
                        clean_row[key] = val
                    rows.append(clean_row)
                return rows
            except Exception as e:
                raise ValueError(f"Ошибка обработки CSV-файла: {e}")

    def serialize_categories(self) -> dict[int, dict]:
        """
        Функция для сериализации микрокатегорий.
        Превращает ключевые фразы из строки в python-список.

        Учитываем, что парсер нормализует имена колонок в lower().
        Сохраняем результат в полях "mcId", "mcTitle" и "keyPhrases" для совместимости с остальным кодом.
        """
        categories = self._load_file("rnc_mic_key_phrases.csv", "mcId")
        serialized = {}
        for id_key, data in categories.items():
            # raw phrases may be under several names
            raw_phrases = (
                data.get("keyphrases")
                or data.get("key_phrases")
                or data.get("key phrases")
                or data.get("phrases")
                or data.get("keyphrase")
                or ""
            )
            if raw_phrases is None:
                raw_phrases = ""
            phrases = [p.strip() for p in str(raw_phrases).split(";") if p and p.strip()]

            # canonical fields expected by rest of code
            # mcId: prefer explicit, otherwise use id_key
            mcid_raw = data.get("mcid") or data.get("mc_id") or data.get("id") or id_key
            try:
                mcid = int(str(mcid_raw).strip())
            except Exception:
                mcid = int(id_key)

            # mcTitle: try several variants
            mctitle = (
                data.get("mctitle")
                or data.get("mc_title")
                or data.get("title")
                or data.get("name")
                or data.get("mcname")
                or ""
            )

            # write canonicalized fields
            data["mcId"] = mcid
            data["mcTitle"] = str(mctitle)
            data["keyPhrases"] = phrases

            serialized[mcid] = data
        return serialized

    def serialize_examples(self) -> dict[int, dict]:
        """
        Функция для сериализации данных из датасета.
        Преобразует микрокатегории в python-списки.
        ID примера и микрокатегории в int.
        ShouldSplit -> bool.

        Робастная работа с названиями колонок после нормализации.
        """
        examples = self._load_file(filename="rnc_dataset_markup.csv", id_field_title="itemId")
        serialized = {}
        for id, data in examples.items():
            detected_raw = data.get("targetdetectedmcids") or data.get("target_detected_mc_ids") or data.get("targetdetectedmcids") or ""
            split_raw = data.get("targetsplitmcids") or data.get("target_split_mc_ids") or ""

            detected_ids = self.format_list_from_csv(list_str=detected_raw or "")
            split_ids = self.format_list_from_csv(list_str=split_raw or "")

            data["detectedMcIds"] = detected_ids
            data["targetSplitMcIds"] = split_ids

            should_raw = data.get("shouldsplit") or data.get("should_split") or ""
            data["shouldSplit"] = str(should_raw).strip().lower() == "true"

            # sourceMcId и itemId могут быть в разных вариантах названия колонок — пытаемся прочитать
            try:
                source_raw = data.get("sourcemcid") or data.get("source_mcid") or data.get("sourcemcid") or data.get("sourcemcid") or ""
                data["sourceMcId"] = int(str(source_raw).strip()) if str(source_raw).strip() else None
            except Exception:
                data["sourceMcId"] = None

            try:
                item_raw = data.get("itemid") or data.get("item_id") or data.get("itemid") or ""
                data["itemId"] = int(str(item_raw).strip()) if str(item_raw).strip() else None
            except Exception:
                data["itemId"] = None

            serialized[id] = data
        return serialized

    @staticmethod
    def format_list_from_csv(list_str: str) -> list[int]:
        """
        Превращает строку из csv файла в валидный python-список.
        """
        formated_str = list_str.replace("[", "").replace("]", "").strip()
        formated_list = []
        for id in formated_str.split(","):
            if id := id.strip():
                formated_list.append(int(id))
            else:
                continue
        return formated_list


data_loader = DataLoader(DATA_DIR)
