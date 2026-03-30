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

        self.categories: dict[int, dict] = {}

    def load_all(self):
        self.categories = self._load_file("rnc_mic_key_phrases.csv", "mcId")

    def _load_file(self, filename: str, id_field_title: str) -> list:
        data = {}
        filepath = self.validate_path_existance(filename)

        with open(file=filepath, mode="r", encoding="utf-8-sig") as file:
            try:
                reader = csv.DictReader(file)
                for item in reader:
                    if not isinstance((id := item[id_field_title]), str):
                        raise ValueError("Ошибка обработки ID")
                    data[id] = item
                return data
            except Exception as e:
                raise ValueError(f"Ошибка обработки файла: {e}")

    def validate_path_existance(self, filename: str) -> str:
        filepath: str = os.path.join(self.data_dir, filename)

        if not os.path.exists(filepath):
            raise ValueError("Ошибка обработки пути к данным.")
        return filepath


loader = DataLoader(DATA_DIR)
