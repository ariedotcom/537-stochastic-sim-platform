"""Model file upload (spec section 5: "plus file upload (.txt/.ant)"; team
decision: .txt only, since the Export tab's .ant file is full Antimony).

read_model_file turns an uploaded file into model text; the Model tab puts it
in the text box, where Check model checks it like typed text. (Streamlit's
test runner cannot upload files, so the button itself is a hand check:
docs/acceptance/M16.md.)
Run with:  pytest tests/test_model_file_upload.py -v
"""

from stochsim.checker import check_model
from stochsim.examples import EXAMPLE_MODEL
from ui.model_tab import MAX_MODEL_FILE_BYTES, read_model_file


def test_plain_file_is_read_unchanged():
    text, problem = read_model_file(EXAMPLE_MODEL.encode("utf-8"))
    assert problem is None and text == EXAMPLE_MODEL
    assert check_model(text).ok


def test_windows_line_endings_and_byte_order_mark():
    data = "﻿".encode("utf-8") + "A -> ; k\r\nA = 3\r\nk = 1\r\n".encode("utf-8")
    text, problem = read_model_file(data)
    assert problem is None and text == "A -> ; k\nA = 3\nk = 1\n"
    assert check_model(text).ok


def test_old_mac_line_endings():
    text, _ = read_model_file(b"A -> ; k\rA = 3\rk = 1")
    assert text == "A -> ; k\nA = 3\nk = 1"


def test_not_a_text_file_is_refused():
    text, problem = read_model_file(bytes([0xFF, 0xFE, 0x00, 0x81, 0x9C]))
    assert text == "" and "not a plain text file" in problem


def test_huge_file_is_refused():
    text, problem = read_model_file(b"#" * (MAX_MODEL_FILE_BYTES + 1))
    assert text == "" and "too large" in problem


def test_full_antimony_text_is_reported_by_check_model():
    # Full Antimony is not the model language: if such text arrives (e.g.
    # pasted, or in a .txt file), Check model lists its lines as errors.
    from stochsim.export_antimony import to_antimony
    antimony = to_antimony(check_model(EXAMPLE_MODEL))
    text, problem = read_model_file(antimony.encode("utf-8"))
    assert problem is None
    assert not check_model(text).ok


def test_model_tab_offers_txt_only_and_states_the_syntax_rule():
    import ast
    from pathlib import Path
    source = (Path(__file__).resolve().parent.parent / "ui" / "model_tab.py").read_text()
    assert 'type=["txt"]' in source and '"ant"' not in source
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file("../app.py", default_timeout=30).run()
    note = [c.value for c in app.caption if "example model" in c.value][0]
    rule = "Uploaded or entered models must follow the same syntax as the example model."
    assert rule in note and note.index(rule) < note.index("Lines starting with #")
