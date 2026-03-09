"""
search_engine.py — главный модуль поискового движка.

Единая точка входа: функция search().
"""

import pandas as pd

from corpus import load_corpus
from preprocessing import preprocess
from index_dict import FrequencyIndexDict, BM25IndexDict
from index_matrix import FrequencyIndexMatrix, BM25IndexMatrix


IndexType = ["freq_dict", "bm25_dict", "freq_matrix", "bm25_matrix"]


class SearchEngine:
    """
    Поисковый движок по корпусу текстов.

    4 вида индексов:
    freq_dict: TF-IDF через словари
    bm25_dict: BM-25 через словари
    freq_matrix: TF-IDF через матрицы
    bm25_matrix: BM-25 через матрицы
    """

    def __init__(self, csv_path: str, text_column: str = "text",
                 sample_size: int = 2000):
        """
        Параметры
        csv_path (str): Путь к CSV-файлу с корпусом.
        text_column (str): Название столбца с текстами.
        sample_size (int): Максимальное число документов.
        """
        self.csv_path = csv_path
        self.text_column = text_column
        self.sample_size = sample_size

        # Данные корпуса
        self.raw_docs = []
        self.processed_docs = []
        self.df = None

        # Индексы
        self.freq_dict_index = None
        self.bm25_dict_index = None
        self.freq_matrix_index = None
        self.bm25_matrix_index = None

    def load(self) -> None:
        """Загружает и предобрабатывает корпус."""
        self.raw_docs, self.processed_docs, self.df = load_corpus(
            self.csv_path,
            text_column=self.text_column,
            sample_size=self.sample_size
        )

    def build_indexes(self) -> None:
        """Строит все четыре индекса."""
        if not self.raw_docs:
            self.load()

        print("\nПостроение индексов")

        self.freq_dict_index = FrequencyIndexDict()
        self.freq_dict_index.build(self.processed_docs)

        self.bm25_dict_index = BM25IndexDict()
        self.bm25_dict_index.build(self.processed_docs)

        self.freq_matrix_index = FrequencyIndexMatrix()
        self.freq_matrix_index.build(self.processed_docs)

        self.bm25_matrix_index = BM25IndexMatrix()
        self.bm25_matrix_index.build(self.processed_docs)

        print("Все индексы построены\n")

    def search(self, query: str, index_type: IndexType = "bm25_dict",
               top_k: int = 10) -> list[tuple[int, float, str]]:
        """
        Находит документы по текстовому запросу.

        Параметры:
        query (str): Текст запроса на русском языке.
        index_type (str): Тип индекса: "freq_dict", "bm25_dict", "freq_matrix", "bm25_matrix".
        top_k (int): Количество возвращаемых результатов.

        Возвращает:
        list of (doc_id, score, raw_text)
        """
        # Предобрабатываем запрос так же, как документы
        query_tokens = preprocess(query)

        if not query_tokens:
            print("Запрос пустой")
            return []

        print(f"Запрос: '{query}'")
        print(f"Токены запроса: {query_tokens}")
        print(f"Индекс: {index_type}\n")

        # Выбираем нужный индекс
        index_map = {
            "freq_dict": self.freq_dict_index,
            "bm25_dict": self.bm25_dict_index,
            "freq_matrix": self.freq_matrix_index,
            "bm25_matrix": self.bm25_matrix_index,
        }

        index = index_map.get(index_type)
        if index is None:
            raise ValueError(
                f"Неизвестный тип индекса: '{index_type}'. "
                f"Доступны: {list(index_map.keys())}"
            )

        raw_results = index.search(query_tokens, top_k=top_k)

        results = [
            (doc_id, score, self.raw_docs[doc_id])
            for doc_id, score in raw_results
        ]
        return results

    def print_results(self, results: list[tuple[int, float, str]],
                      preview_len: int = 200) -> None:
        """
        Выводит результаты поиска в читаемом формате.

        Параметры:
        results (list): Список (doc_id, score, raw_text) из метода search().
        preview_len (int): Длина превью текста документа, чтобы терминал не был перегружен.
        """
        if not results:
            print("Результаты не найдены.")
            return

        print(f"Найдено результатов: {len(results)}")

        for rank, (doc_id, score, text) in enumerate(results, start=1):
            # Метаданные из датафрейма, если доступны
            meta = ""
            if self.df is not None and doc_id < len(self.df):
                row = self.df.iloc[doc_id]
                author = row.get("author", "")
                name = row.get("name", "")
                index = row.get("index", "")

                if pd.notna(author):
                    meta += f"Автор: {author}"
                if pd.notna(name):
                    meta += f"\nНазвание: {name}"

            preview = text[:preview_len]
            if len(text) > preview_len:
                preview += "..."

            print(f"\n#{rank} [doc_id={doc_id}] score={score:.4f}")
            if meta:
                print(f"{meta}")
            print(f"ID в оригинальном корпусе: {index+1}\n")
            print(f"{preview}")


        print(f"\nВсё!")


def search(csv_path: str, query: str,
           index_type: IndexType,
           top_k: int,
           text_column: str = "text",
           sample_size: int = 2000) -> list[tuple[int, float, str]]:
    """
    Функциональный интерфейс — единая точка входа.

    Создаёт движок, строит индексы и возвращает результаты за один вызов.

    Параметры:
    csv_path (str): Путь к CSV-файлу с корпусом.
    query (str): Поисковый запрос.
    index_type (str): Тип индекса: "freq_dict", "bm25_dict", "freq_matrix", "bm25_matrix".
    top_k (int): Количество результатов.
    text_column (str): Название столбца с текстами в CSV.
    sample_size (int): Максимальное число документов для индексации.

    Возвращает:
    list of (doc_id, score, raw_text)
    """
    engine = SearchEngine(csv_path, text_column=text_column,
                          sample_size=sample_size)
    engine.build_indexes()
    results = engine.search(query, index_type=index_type, top_k=top_k)
    engine.print_results(results)
    return results
