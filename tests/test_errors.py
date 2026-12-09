import warnings
import pytest
from preprocess_dbs import errors
from preprocess_dbs.errors import CODES, ErnaError, ErnaWarning, warn


def test_every_code_is_unique_well_formed_and_has_a_next_step():
    assert CODES, "no codes registered"
    for code, cls in CODES.items():
        assert cls.code == code
        assert code[0] == ("E" if issubclass(cls, ErnaError) else "W")
        assert len(code) == 4 and code[1:].isdigit()
        assert cls.next_step and cls.next_step.strip()
        assert cls.__doc__ and cls.__doc__.strip(), f"{cls.__name__} has no docstring"


def test_error_text_has_code_message_and_next_step():
    error = errors.NoUsablePair("lead2 has no usable bipolar pair.")
    assert str(error) == f"[E302] lead2 has no usable bipolar pair. Next step: {errors.NoUsablePair.next_step}"
    assert error.code == "E302" and error.message == "lead2 has no usable bipolar pair"


def test_a_case_can_override_the_next_step():
    error = errors.NoUsablePair("lead2 has no usable bipolar pair", next_step="ask Harrison")
    assert str(error).endswith("Next step: ask Harrison")
    assert errors.NoUsablePair.next_step != "ask Harrison" #the class keeps its own


def test_errors_are_still_value_errors():
    #callers that catch ValueError keep working when a bare ValueError becomes a coded one
    with pytest.raises(ValueError, match=r"\[E302\]"):
        raise errors.NoUsablePair("x")


def test_warn_gives_a_coded_user_warning():
    with pytest.warns(errors.NoUsableEcog, match=r"^\[W301\] no ECoG here\. Next step: ") as caught:
        warn(errors.NoUsableEcog, "no ECoG here")
    assert issubclass(caught[0].category, UserWarning)
    with pytest.warns(UserWarning, match="Next step: look again"):
        warn(errors.NoUsableEcog, "no ECoG here", next_step="look again")


def test_warn_refuses_anything_but_a_coded_warning():
    for bad in (UserWarning, ErnaWarning, "W301", errors.NoUsablePair):
        with pytest.raises(TypeError):
            warn(bad, "x")


def test_a_reused_or_badly_shaped_code_is_refused():
    with pytest.raises(TypeError, match="already used"):
        class Twin(ErnaError):
            """A second E302."""
            code = "E302"
            next_step = "x"
    with pytest.raises(TypeError, match="must look like E123"):
        class Shaped(ErnaError):
            """A warning-shaped code on an error."""
            code = "W999"
            next_step = "x"
    with pytest.raises(TypeError, match="needs a next_step"):
        class Stepless(ErnaWarning):
            """No next step."""
            code = "W998"
    with pytest.raises(TypeError, match="must look like E123"):
        class Superscript(ErnaError):
            """Digits that str.isdigit accepts but aren't 0-9."""
            code = "E\u00b9\u00b2\u00b3"
            next_step = "x"
    with pytest.raises(TypeError, match="needs a next_step"):
        class Blank(ErnaError):
            """A next step of spaces only."""
            code = "E997"
            next_step = "   "
    with pytest.raises(TypeError, match="inherits code E302"):
        class Child(errors.NoUsablePair):
            """Would report under its parent's code."""
    assert not {"W998", "W999", "E997"} & set(CODES)


def test_warnings_filter_by_class():
    #a caller can silence one kind and keep the rest
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.filterwarnings("ignore", category=errors.NoUsableEcog)
        warn(errors.NoUsableEcog, "quiet")
        warn(errors.NoUsableEmg, "loud")
    assert [w.category for w in caught] == [errors.NoUsableEmg]


def test_an_error_survives_pickling_unchanged():
    #errors cross process boundaries in a worker pool; the text must not gain a second code and next step
    import pickle
    error = errors.NoUsablePair("lead2 has none", next_step="ask Harrison")
    copy = pickle.loads(pickle.dumps(error))
    assert type(copy) is errors.NoUsablePair
    assert str(copy) == str(error)
    assert copy.message == "lead2 has none" and copy.next_step == "ask Harrison"
