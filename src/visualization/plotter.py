import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from typing import Dict, List, Tuple, Optional
from pathlib import Path

from src.core.config import CHARTS_DIR, TOP_N


class Plotter:
    """Визуализация статистики"""

    POS_NAMES = {
        "NOUN": "Существительные", "VERB": "Глаголы", "ADJ": "Прилагательные",
        "ADV": "Наречия", "PREP": "Предлоги", "CONJ": "Союзы",
        "PRON": "Местоимения", "NUM": "Числительные", "PART": "Частицы",
    }

    @staticmethod
    def create_pos_chart(pos_dist: Dict[str, int],
                         filename: str = "pos_distribution.png") -> Path:
        """Круговая диаграмма частей речи; доли меньше 2% — в «Прочие»"""
        total = sum(pos_dist.values())
        labels, values, other = [], [], 0
        for pos, count in sorted(pos_dist.items(), key=lambda x: -x[1]):
            if count / total < 0.02:
                other += count
            else:
                labels.append(Plotter.POS_NAMES.get(pos, pos))
                values.append(count)
        if other:
            labels.append("Прочие")
            values.append(other)

        plt.figure(figsize=(9, 9))
        plt.pie(values, labels=labels, autopct="%1.1f%%", startangle=90)
        plt.title("Распределение частей речи", fontsize=14, fontweight="bold")
        output_path = CHARTS_DIR / filename
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        return output_path

    @staticmethod
    def _display_char(char: str) -> str:
        special_chars = {'\n': '\\n', '\t': '\\t', '\r': '\\r', ' ': '(sp)'}
        return special_chars.get(char, char)

    # ─── Существующие диаграммы ───────────────────────────────────────────

    @staticmethod
    def create_top_n_chart(top_n: List[Tuple[str, float]],
                           filename: str = "top_10_frequency.png") -> Path:
        """Столбчатая диаграмма топ-N символов"""
        chars = [Plotter._display_char(c) for c, _ in top_n]
        values = [f for _, f in top_n]

        plt.figure(figsize=(12, 6))
        plt.bar(chars, values, color='steelblue', edgecolor='black', linewidth=1.2)
        plt.xlabel('Символ', fontsize=12, fontweight='bold')
        plt.ylabel('Частота (%)', fontsize=12, fontweight='bold')
        plt.title(f'Топ-{len(top_n)} наиболее частых символов', fontsize=14, fontweight='bold')
        plt.xticks(rotation=45)
        plt.grid(axis='y', alpha=0.3, linestyle='--')

        for i, v in enumerate(values):
            plt.text(i, v + 0.1, f'{v:.2f}%', ha='center', fontsize=9, fontweight='bold')

        plt.tight_layout()
        output_path = CHARTS_DIR / filename
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        return output_path

    @staticmethod
    def create_others_chart(others: List[Tuple[str, float]],
                            filename: str = "others_frequency.png") -> Optional[Path]:
        """Столбчатая диаграмма остальных символов"""
        if not others:
            return None

        chars = [Plotter._display_char(c) for c, _ in others]
        values = [f for _, f in others]

        plt.figure(figsize=(14, 6))
        plt.bar(chars, values, color='coral', edgecolor='black', linewidth=1.2, alpha=0.8)
        plt.xlabel('Символ', fontsize=12, fontweight='bold')
        plt.ylabel('Частота (%)', fontsize=12, fontweight='bold')
        plt.title(f'Остальные символы ({len(others)} шт.)', fontsize=14, fontweight='bold')
        plt.xticks(rotation=45)
        plt.grid(axis='y', alpha=0.3, linestyle='--')

        for i, v in enumerate(values):
            if v > 0.5:
                plt.text(i, v + 0.05, f'{v:.2f}%', ha='center', fontsize=7)

        plt.tight_layout()
        output_path = CHARTS_DIR / filename
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        return output_path

    @staticmethod
    def create_comparison_chart(top_n: List[Tuple[str, float]],
                                others: List[Tuple[str, float]],
                                filename: str = "comparison_chart.png") -> Path:
        """Круговая диаграмма: топ-N vs остальные"""
        top_total = sum(f for _, f in top_n)
        others_total = sum(f for _, f in others)

        plt.figure(figsize=(8, 8))
        plt.pie(
            [top_total, others_total],
            labels=[f'Топ-{len(top_n)}', 'Остальные'],
            autopct='%1.2f%%',
            colors=['steelblue', 'coral'],
            startangle=90,
            explode=(0.05, 0),
        )
        plt.title(f'Распределение частот: Топ-{len(top_n)} vs Остальные',
                  fontsize=14, fontweight='bold')
        plt.axis('equal')

        output_path = CHARTS_DIR / filename
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        return output_path

    # ─── Новые диаграммы ──────────────────────────────────────────────────

    @staticmethod
    def create_bigram_heatmap(chars: List[str], matrix: np.ndarray,
                              filename: str = "bigram_heatmap.png") -> Path:
        """
        Тепловая карта биграмм: строка — текущий символ, столбец — следующий.
        Чем темнее клетка, тем чаще такое сочетание встречается в тексте.
        """
        labels = [Plotter._display_char(c) for c in chars]
        n = len(labels)
        fig_size = max(10, n * 0.55)

        fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))
        im = ax.imshow(matrix, cmap='Blues', aspect='auto')
        plt.colorbar(im, ax=ax, label='Количество вхождений')

        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel('Следующий символ', fontsize=12, fontweight='bold')
        ax.set_ylabel('Текущий символ', fontsize=12, fontweight='bold')
        ax.set_title('Тепловая карта биграмм (топ-20 символов)',
                     fontsize=14, fontweight='bold')

        plt.tight_layout()
        output_path = CHARTS_DIR / filename
        plt.savefig(output_path, dpi=200, bbox_inches='tight')
        plt.close()
        return output_path

    @staticmethod
    def create_per_file_comparison(per_file_data: Dict[str, List[Tuple[str, float]]],
                                   filename: str = "per_file_comparison.png") -> Path:
        """
        Сравнение топ-N символов по каждому файлу отдельно.
        Каждый файл — отдельный subplot.
        """
        n_files = len(per_file_data)
        if n_files == 0:
            return None

        cols = min(n_files, 2)
        rows = (n_files + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 8, rows * 5))

        # Нормализуем axes к плоскому списку
        if n_files == 1:
            axes = [axes]
        elif rows == 1:
            axes = list(axes)
        else:
            axes = [ax for row in axes for ax in row]

        colors = ['steelblue', 'seagreen', 'darkorange', 'mediumpurple', 'crimson']

        for i, (fname, freqs) in enumerate(per_file_data.items()):
            ax = axes[i]
            chars = [Plotter._display_char(c) for c, _ in freqs]
            values = [f for _, f in freqs]
            color = colors[i % len(colors)]

            ax.bar(chars, values, color=color, edgecolor='black', linewidth=0.8, alpha=0.85)
            ax.set_title(fname, fontsize=11, fontweight='bold')
            ax.set_xlabel('Символ', fontsize=9)
            ax.set_ylabel('Частота (%)', fontsize=9)
            ax.tick_params(axis='x', rotation=45, labelsize=8)
            ax.grid(axis='y', alpha=0.3, linestyle='--')

            for j, v in enumerate(values):
                ax.text(j, v + 0.05, f'{v:.1f}%', ha='center', fontsize=7)

        # Скрываем лишние подграфики
        for i in range(n_files, len(axes)):
            axes[i].set_visible(False)

        fig.suptitle('Сравнение частот символов по файлам', fontsize=14, fontweight='bold', y=1.01)
        plt.tight_layout()
        output_path = CHARTS_DIR / filename
        plt.savefig(output_path, dpi=200, bbox_inches='tight')
        plt.close()
        return output_path

    @staticmethod
    def create_word_frequency_chart(top_words: List[Tuple[str, float]],
                                    filename: str = "word_frequency.png") -> Path:
        """Горизонтальная столбчатая диаграмма топ-N слов"""
        if not top_words:
            return None

        words = [w for w, _ in reversed(top_words)]
        values = [f for _, f in reversed(top_words)]

        plt.figure(figsize=(10, max(5, len(words) * 0.4)))
        bars = plt.barh(words, values, color='mediumseagreen', edgecolor='black', linewidth=0.8)
        plt.xlabel('Частота (%)', fontsize=12, fontweight='bold')
        plt.title(f'Топ-{len(top_words)} наиболее частых слов', fontsize=14, fontweight='bold')
        plt.grid(axis='x', alpha=0.3, linestyle='--')

        for bar, v in zip(bars, values):
            plt.text(v + 0.02, bar.get_y() + bar.get_height() / 2,
                     f'{v:.2f}%', va='center', fontsize=9)

        plt.tight_layout()
        output_path = CHARTS_DIR / filename
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        return output_path