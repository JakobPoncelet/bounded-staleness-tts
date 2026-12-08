"""CPU-only checks for chunking, span tiling and the commit schedule."""
from bstts.chunking import allocate_spans, chunk_text, is_cjk_text
from bstts.model import stock_schedule


def test_word_groups_preserve_text():
    text = "The quick brown fox jumps over the lazy dog and runs away."
    chunks = chunk_text(text, 4)
    assert " ".join(chunks).split() == text.split()
    assert all(len(c.split()) >= 2 for c in chunks)


def test_single_word_tail_is_merged():
    assert chunk_text("one two three four five", 4) == ["one two three four five"]


def test_whole_is_one_chunk():
    assert chunk_text("a b c d e f g h", 4, whole=True) == ["a b c d e f g h"]


def test_cjk_chunks_concatenate_to_input():
    text = "昨天傍晚我们慢慢地走过车站附近那座安静的公园，一边聊着平常的小事。"
    assert is_cjk_text(text)
    chunks = chunk_text(text, 4)
    assert "".join(chunks) == text and len(chunks) > 1


def test_spans_tile_canvas():
    chunks = chunk_text("This is a short test sentence with a few more words in it.", 4)
    spans = allocate_spans(chunks, 97)
    assert spans[0][0] == 0 and spans[-1][1] == 97
    assert all(a < b for a, b in spans)
    assert all(spans[i][1] == spans[i + 1][0] for i in range(len(spans) - 1))


def test_schedule_sums_and_is_back_loaded():
    sched = stock_schedule(8 * 50, 16, 0.1)
    assert len(sched) == 16 and sum(sched) == 400
    assert sched[0] < sched[-1]
