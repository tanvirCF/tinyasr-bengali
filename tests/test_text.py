import pytest

from tinyasr_bn.data.text import normalize_for_scoring, normalize_label


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  এই   দম্পতির\u00a0সন্তান ", "এই দম্পতির সন্তান"),
        ("তিনি “ভালো” আছেন।", "তিনি «ভালো» আছেন।"),
        ('তিনি "ভালো" আছেন।', "তিনি «ভালো» আছেন।"),
        ('"ভালো", তিনি বলেন।', "«ভালো», তিনি বলেন।"),
        ("রায়৷", "রায়।"),
        ("ক\u200bখ", "কখ"),
    ],
)
def test_normalize_label(raw, expected):
    assert (
        normalize_label(raw) == normalize_label(expected) == expected.replace("য়", "\u09af\u09bc")
    )


def test_labels_never_contain_the_end_of_utterance_quote():
    assert '"' not in normalize_label('ক "খ" গ" "')


def test_scoring_ignores_punctuation_but_keeps_vowel_signs():
    assert normalize_for_scoring("কি, BBC-তে?") == normalize_for_scoring("কি bbc তে")
    assert normalize_for_scoring("কি") != normalize_for_scoring("কা")


def test_scoring_treats_both_encodings_of_a_letter_as_equal():
    assert normalize_for_scoring("\u09df") == normalize_for_scoring("\u09af\u09bc")
