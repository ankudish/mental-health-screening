import pandas as pd

from src.data.cleaning import (MAX_WORDS, clean_dataframe, clean_text, is_informative, normalize_label,
                               remove_cross_dataset_leakage)


def test_clean_text_normalises():
    s = clean_text("Heyyyyy @bob I’m sooo TIRED!!! see https://x.com &amp; mail me a@b.com")
    assert s == "heyyy user i'm sooo tired!!! see url & mail me email"


def test_clean_text_missing_and_truncation():
    assert clean_text(None) == ""
    assert clean_text(float("nan")) == ""
    long = " ".join(["word"] * (MAX_WORDS + 50))
    assert len(clean_text(long).split()) == MAX_WORDS


def test_is_informative():
    assert is_informative("i am sad")
    assert not is_informative("!!! ??? 123")


def test_normalize_label():
    assert normalize_label(" depression ") == "Depression"
    assert normalize_label("Bipolar") is None
    assert normalize_label(None) is None


def _raw():
    return pd.DataFrame({
        "raw_id": [1, 2, 3, 4, 5, 6, 7],
        "dataset": ["unbalanced"] * 6 + ["combined_test"],
        "text": ["I am sad", "I am SAD", "fine day", "fine day", None, "!!!", "fine day"],
        "status": ["Depression", "Depression", "Normal", "Anxiety", "Normal", "Normal", "Normal"],
    })


def test_clean_dataframe_steps():
    out, rep = clean_dataframe(_raw())
    assert rep["dropped_missing_text"] == 1
    assert rep["dropped_uninformative"] == 1
    assert rep["dropped_conflicting_label_duplicates"] == 2      # 'fine day' Normal vs Anxiety
    assert rep["dropped_exact_duplicates"] == 1                   # 'i am sad' twice
    assert set(out["post_id"]) == {1, 7}
    assert out.loc[out.post_id == 1, "is_disorder"].item() == 1


def test_cross_dataset_leakage():
    df = pd.DataFrame({"dataset": ["unbalanced", "unbalanced", "combined_test"],
                       "text_clean": ["a b", "c d", "a b"]})
    out, n = remove_cross_dataset_leakage(df)
    assert n == 1 and len(out) == 2
