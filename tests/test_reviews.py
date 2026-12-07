import pytest

from review_analyzer.reviews import read_reviews


@pytest.mark.parametrize("data", [
    "id,text\n1,\"Всё отлично, спасибо\"\n2,\n".encode(),
    "id;Отзыв\n1;Всё отлично, спасибо\n".encode("utf-8-sig"),
    "id;text\n1;Всё отлично, спасибо\n".encode("cp1251"),
    "id\ttext\n1\tВсё отлично, спасибо\n".encode("utf-16"),
])
def test_reads_the_text_column(data):
    assert read_reviews(data) == ["Всё отлично, спасибо"]


def test_first_column_when_no_known_name():
    assert read_reviews("комментарий,оценка\nПлохо,1\n".encode()) == ["Плохо"]


def test_semicolon_inside_single_column_is_kept():
    assert read_reviews("text\nДолго; дорого\n".encode()) == ["Долго; дорого"]


def test_empty_file():
    assert read_reviews(b"") == []


def test_binary_file_is_rejected():
    with pytest.raises(ValueError):
        read_reviews(b"\x89PNG\x00\x00\x00")


def test_unquoted_comma_in_single_column_is_kept():
    assert read_reviews("text\nДолго, дорого\n\"В кавычках, тоже\"\n".encode()) == [
        "Долго, дорого", "В кавычках, тоже"]
