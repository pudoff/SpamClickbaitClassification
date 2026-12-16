"""Синхронизировать самодостаточную ячейку Colab с demo/data.py.

Запуск: python FinalProject/tools/sync_notebook_data.py; --check проверяет без записи.
"""

import argparse
import hashlib
import json
from pathlib import Path


def synchronize(root: Path, check: bool = False) -> bool:
    source = (root / "demo/data.py").read_text(encoding="utf-8")
    path = root / "notebooks/demo_solution.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    generated = "# Сгенерировано из FinalProject/demo/data.py; изменения вносите в модуль.\n" + source
    old = "".join(notebook["cells"][3]["source"]).split("# Поиск выборки:", 1)[0].rstrip()
    expected_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()
    if check:
        return old == generated.rstrip() and notebook["metadata"].get("demo_data_sha256") == expected_hash
    usage = """
# Поиск выборки: репозиторий, папка ноутбука, затем загрузка в Colab.
candidates = [Path("../data/demo_sample.csv"), Path("FinalProject/data/demo_sample.csv"), Path("demo_sample.csv")]
data_path = next((p for p in candidates if p.exists()), None)
if data_path is None:
    if IN_COLAB:
        from google.colab import files
        uploaded = files.upload()
        data_path = Path(next(iter(uploaded)))
    else:
        raise FileNotFoundError("demo_sample.csv не найден; откройте ноутбук из папки проекта")
raw, clean, y, load_report = load_dataset(data_path)
print("Файл:", data_path)
print("Версия предобработки:", PREPROCESSING_VERSION)
print("Отчёт загрузки:", json.dumps(load_report.as_dict(), ensure_ascii=False))
print("Баланс классов:", {LABEL_NAMES[k]: int(v) for k, v in zip(*np.unique(y, return_counts=True))})
"""
    notebook["cells"][3]["source"] = (generated.rstrip() + "\n" + usage).splitlines(keepends=True)
    for cell_index, marker in [(4, "validation = validate_dataset"), (6, "fit_idx, dev_idx, test_idx = group_split")]:
        original = "".join(notebook["cells"][cell_index]["source"])
        notebook["cells"][cell_index]["source"] = original[original.index(marker) :].splitlines(keepends=True)
    notebook["metadata"]["demo_data_sha256"] = expected_hash
    notebook["metadata"]["preprocessing_version"] = "demo-pandas-v2"
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
            cell.get("metadata", {}).pop("execution", None)
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not synchronize(Path(__file__).resolve().parents[1], check=args.check):
        parser.exit(1, "Ячейка данных устарела. Запустите sync_notebook_data.py без --check.\n")
