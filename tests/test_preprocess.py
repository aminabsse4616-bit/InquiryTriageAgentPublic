from src.preprocess import clean_text, normalize_roman_urdu


def test_clean_text_lowercases_and_strips_emojis():
    assert clean_text("  Hello SIR 🙏🙏  ") == "hello sir"


def test_clean_text_handles_non_string():
    assert clean_text(None) == ""


def test_elongation_is_squeezed():
    assert "pleasee" in clean_text("pleaseeeee")


def test_roman_urdu_variants_are_unified():
    a = normalize_roman_urdu("mujhy UK jana hy plz")
    b = normalize_roman_urdu("mujhe uk jana hai please")
    assert a == b


def test_numbers_and_currency_symbols_are_preserved():
    out = normalize_roman_urdu("IELTS 6.5, budget £12,000 and 78%")
    assert "6.5" in out and "12,000" in out and "£" in out and "%" in out


def test_lakh_spellings_normalised():
    assert normalize_roman_urdu("20 lac") == normalize_roman_urdu("20 lakh")
