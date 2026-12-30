from tts.utils.text_utils.split_text import chunk_text_chinesev2, chunk_text_english


def test_english_overlong_sentence_is_hard_split():
    words = [f"word{i}" for i in range(300)]
    text = " ".join(words)  # no punctuation at all
    chunks = chunk_text_english(text, max_chars=130)
    assert len(chunks) > 1
    assert all(len(c.encode("utf-8")) <= 130 for c in chunks)
    # word order/content fully preserved across chunks
    assert " ".join(chunks).split() == words


def test_english_single_overlong_word_is_sliced():
    chunks = chunk_text_english("a" * 300, max_chars=130)
    assert all(len(c.encode("utf-8")) <= 130 for c in chunks)
    assert "".join(chunks) == "a" * 300


def test_english_short_text_single_chunk():
    chunks = chunk_text_english("Hello world. How are you?", max_chars=130)
    assert chunks == ["Hello world. How are you?"]


def test_english_empty_text():
    assert chunk_text_english("") == []


def test_english_sentence_boundary_chunking_still_works():
    text = "First sentence here. Second sentence follows! " * 10
    chunks = chunk_text_english(text, max_chars=60)
    assert len(chunks) > 1
    assert all(len(c.encode("utf-8")) <= 60 for c in chunks)


def test_chinese_decimal_and_thousands_not_rewritten():
    result = chunk_text_chinesev2("价格是3.50元，一共1,234元。")
    joined = "".join(result)
    assert "3.50" in joined
    assert "1,234" in joined
    assert "3。50" not in joined
    assert "1，234" not in joined


def test_chinese_long_no_punct_splits():
    text = "这是一个没有标点的长句" * 30
    result = chunk_text_chinesev2(text)
    assert len(result) > 1
    assert "".join(result) == text
