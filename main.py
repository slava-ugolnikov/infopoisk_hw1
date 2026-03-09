"""
Запускает поиск.
"""
from search_engine import search


def main() -> None:
    """Главная функция."""

    # Имена индексов ещё раз: freq_dict, bm25_dict, freq_matrix, bm25_matrix
    results = search(
        "RussianPoetry.csv",
        "Ваш запрос",
        "freq_dict",
        10,
    )
    return results

if __name__ == "__main__":
    main()
