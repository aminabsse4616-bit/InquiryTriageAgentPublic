import pytest

from src.extractor import (extract_budget, extract_country, extract_gpa, extract_ielts, extract_profile,
                           format_budget)


@pytest.mark.parametrize("text,expected", [
    ("mujhe UK mein masters karna hai, IELTS 6.5, budget 20 lakh", "6.5"),
    ("ielts mein 7 bands aaye hain", "7.0"),
    ("IELTS L7 R6.5 W6 S6.5 overall 6.5", "6.5"),
    ("writing mein 5.5 aya hai baqi sab 6.5, overall 6", "6.0"),
    ("Got 7.5 overall in IELTS academic", "7.5"),
    ("I scored band 6.5 but my university wants 7 overall", "6.5"),
    ("ilets 6 and cgpa 3.2", "6.0"),
])
def test_ielts_found(text, expected):
    assert extract_ielts(text) == expected


@pytest.mark.parametrize("text", [
    "no IELTS yet, cgpa 3.5",
    "ielts abhi nahi diya",
    "mujhe ielts mein 7 bands chahiye",       # target, not achieved score
    "Can I use my PTE 65 instead?",
    "listening 8 reading 7 writing 6",          # sub-scores without an overall band
    "CGPA: 3.5 and no IELTS yet",
])
def test_ielts_absent(text):
    assert extract_ielts(text) is None


@pytest.mark.parametrize("text,expected", [
    ("CGPA 3.2", "3.20"),
    ("my gpa is 3.45/4", "3.45"),
    ("3.8 CGPA in BS Biotech", "3.80"),
    ("cgpa 2.9 hai mera", "2.90"),
    ("intermediate 81% hai", "81%"),
    ("72 percent marks in bachelors", "72%"),
    ("cgpa 3.00 out of 4, ilets 5.5", "3.00"),
    ("ielts 8 band 2.9 cgpa", "2.90"),
])
def test_gpa_found(text, expected):
    assert extract_gpa(text) == expected


@pytest.mark.parametrize("text", [
    "IELTS 6.5 overall",                 # band is not a GPA
    "50% scholarship mil sakti hai?",    # percentage that is not academic
    "visa success ratio 90%?",
])
def test_gpa_absent(text):
    assert extract_gpa(text) is None


@pytest.mark.parametrize("text,expected", [
    ("mujhe UK jana hai", "UK"),
    ("masters in Scotland", "UK"),
    ("amreeka ka visa", "USA"),
    ("my US visa got refused", "USA"),
    ("cnada mein admission", "Canada"),
    ("Canadian study permit", "Canada"),
    ("Irish embassy", "Ireland"),
    ("study in germnay", "Germany"),        # fuzzy typo
    ("UK ya Canada?", "UK"),                # first mention wins
])
def test_country_found(text, expected):
    assert extract_country(text) == expected


@pytest.mark.parametrize("text", [
    "can you call us back",               # pronoun "us"
    "budget 30k canadian dollars",        # currency, not a destination
    "british council se test book karun?",
    "Lahore branch timings?",
])
def test_country_absent(text):
    assert extract_country(text) is None


@pytest.mark.parametrize("text,expected", [
    ("budget 20 lakh", "2000000 PKR"),
    ("35 lac tak kharcha kar sakte hain", "3500000 PKR"),
    ("total budget 1.5 crore", "15000000 PKR"),
    ("budget PKR 3,500,000", "3500000 PKR"),
    ("budget Rs 25,00,000", "2500000 PKR"),
    ("my budget is $15,000", "15000 USD"),
    ("budget around 12k pounds", "12000 GBP"),
    ("budget approx 20k euros", "20000 EUR"),
    ("within £18k", "18000 GBP"),
])
def test_budget_found(text, expected):
    assert extract_budget(text) == expected


@pytest.mark.parametrize("text", [
    "I paid Rs 25,000 yesterday",
    "Bank transfer kar diya hai 50k, but abhi tak confirmation nahi aya",
    "refund of 40,000 kab milega",
    "Fall 2027 intake",
    "call me on 0300-1234567",
])
def test_budget_absent(text):
    assert extract_budget(text) is None


def test_full_profile_example_from_proposal():
    p = extract_profile("mujhe UK mein masters karna hai, IELTS 6.5, budget 20 lakh")
    assert p == {"ielts_band": "6.5", "gpa": None, "country": "UK", "budget": "2000000 PKR"}


def test_format_budget():
    assert format_budget("2000000 PKR") == "PKR 2,000,000"
    assert format_budget(None) is None
