import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from src.services.loading_service import data_loader

print("=== КАТЕГОРИИ ===")
print(f"Количество: {len(data_loader.categories)}")
first_id = list(data_loader.categories.keys())[0]
first_cat = data_loader.categories[first_id]
print(f"Пример (id={first_id}):")
print(f"  Ключи: {list(first_cat.keys())}")
print(f"  mcId: {first_cat['mcId']} (тип: {type(first_cat['mcId'])})")
print(f"  mcTitle: {first_cat['mcTitle']}")
print(f"  keyPhrases: {first_cat['keyPhrases'][:3]}... (тип: {type(first_cat['keyPhrases'])})")

# Примеры (эталон)
print(f"\n=== ПРИМЕРЫ (эталон) ===")
print(f"Количество: {len(data_loader.examples)}")
first_ex_id = list(data_loader.examples.keys())[0]
first_ex = data_loader.examples[first_ex_id]
print(f"Пример (id={first_ex_id}):")
print(f"  Ключи: {list(first_ex.keys())}")
for key, value in first_ex.items():
    val_str = str(value)[:100]
    print(f"  {key}: {val_str} (тип: {type(value).__name__})")