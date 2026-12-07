from typing import Dict, Tuple, List
from .char_stats import CharStats


class FrequencyAnalyzer:
    """Анализ частот символов"""

    def __init__(self, stats: CharStats):
        self.stats = stats

    def calculate_frequencies(self) -> Dict[str, float]:
        """Рассчитать частоту каждого символа в процентах"""
        frequencies = {}
        total = self.stats.total_chars

        if total == 0:
            return frequencies

        for char, count in self.stats.stats.items():
            frequencies[char] = round((count / total) * 100, 4)

        return frequencies

    def get_sorted_frequencies(self) -> List[Tuple[str, float]]:
        """Получить отсортированный список по частоте"""
        freq = self.calculate_frequencies()
        return sorted(freq.items(), key=lambda x: x[1], reverse=True)

    def split_top_and_others(self, top_n: int = 10) -> Tuple[List[Tuple[str, float]], List[Tuple[str, float]]]:
        """
        Разделить частоты на топ-N и остальные
        Возвращает кортеж: (top_n_list, others_list)
        """
        sorted_freq = self.get_sorted_frequencies()

        # 🔥 ИСПРАВЛЕНИЕ: Используем разные имена переменных
        top_list = sorted_freq[:top_n]  # Список топ-N элементов
        others_list = sorted_freq[top_n:]  # Список остальных элементов

        return top_list, others_list

    def filter_by_threshold(self, threshold: float = 0.01) -> Dict[str, float]:
        """Фильтрация по порогу"""
        freq = self.calculate_frequencies()
        return {k: v for k, v in freq.items() if v >= threshold}

    def get_summary(self, top_n: int = 10) -> Dict:
        """Получить сводную статистику"""
        # Получаем разделенные данные
        top_list, others_list = self.split_top_and_others(top_n)

        return {
            'total_chars': self.stats.total_chars,
            'unique_chars': self.stats.unique_chars,
            'top_10': top_list,
            'top_10_total_percent': round(sum(freq for _, freq in top_list), 2),
            'others_count': len(others_list),
            'others_total_percent': round(sum(freq for _, freq in others_list), 2),
            'others': others_list
        }