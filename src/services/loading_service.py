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
        for item in parsed_data:
            if id := item.get(id_field_title):
                data[int(id)] = item
            else:
                raise ValueError(f"Ошибка обработки ID")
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
        """
        with open(file=filepath, mode="r", encoding="utf-8-sig") as file:
            try:
                dict_data = csv.DictReader(file)
                return list(dict_data)
            except Exception as e:
                raise ValueError(f"Ошибка обработки CSV-файла: {e}")

    def serialize_categories(self) -> dict[int, dict]:
        """
        Функция для сериализации микрокатегорий.
        Превращает ключевые фразы из строки в python-список.
        """
        categories = self._load_file("rnc_mic_key_phrases.csv", "mcId")
        serialized = {}
        for id, data in categories.items():
            data["keyPhrases"] = [
                phrase.strip() for phrase in data["keyPhrases"].split(";")
            ]
            serialized[id] = data
        return serialized

    def serialize_examples(self) -> dict[int, dict]:
        """
        Функция для сериализации данных из датасета.
        Преобразует микрокатегории в python-списки.
        ID примера и микрокатегории в int.
        ShouldSplit -> bool.
        """
        examples = self._load_file(filename="rnc_dataset.csv", id_field_title="itemId")
        serialized = {}
        for id, data in examples.items():
            detected_ids = self.format_list_from_csv(
                list_str=data["targetDetectedMcIds"]
            )
            split_ids = self.format_list_from_csv(list_str=data["targetSplitMcIds"])
            data["targetDetectedMcIds"] = detected_ids
            data["targetSplitMcIds"] = split_ids
            data["shouldSplit"] = data["shouldSplit"].strip().lower() == "true"
            data["sourceMcId"] = int(data["sourceMcId"])
            data["itemId"] = int(data["itemId"])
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
