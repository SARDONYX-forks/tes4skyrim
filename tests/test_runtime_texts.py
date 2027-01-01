"""The runtime DLL shows no fixed English: its words are settings a translation can replace.

See: docs/commentary/morrowind_runtime.md#runtime-own-texts
"""
import re

import pytest

from tools.generators import gen_runtime_texts as texts

#: A call that shows its text.
SHOWS = re.compile(r'\b(?:Notify|SetText|SetClassText|SetMenuText|ShowBox|AddCategory)\((?:[^;"]|"(?:[^"\\]|\\.)*")*;')
LITERAL = re.compile(r'"((?:[^"\\]|\\.)*)"')
#: Words with a space between, which no field or sprite name has.
SENTENCE = re.compile(r"[A-Za-z']{2,} [A-Za-z']{2,}")


def test_the_list_is_what_the_source_shows():
    """`python tools/generators/gen_runtime_texts.py` writes it anew."""
    assert texts.TARGET.read_text(encoding='utf-8') == texts.rendered()


def test_every_setting_named_has_its_english_beside_it():
    """A setting without one would show nothing in an install without a translation."""
    named = set()
    for path in texts.RUNTIME.glob('*/**/*.cpp'):
        named |= set(re.findall(r'"(sRuntime\w+)"', path.read_text(encoding='utf-8')))
    assert named - {'sRuntime'} == set(texts.read_texts())


@pytest.mark.parametrize('path', sorted(texts.RUNTIME.glob('*/**/*.cpp')), ids=lambda p: p.name)
def test_no_sentence_is_shown_without_a_setting(path):
    """Every literal sentence handed to the screen is the fallback of a setting."""
    if path.name.endswith('_test.cpp') or path.name.startswith('test_'):
        pytest.skip('a test')
    for call in SHOWS.findall(path.read_text(encoding='utf-8')):
        literals = [found.group(1) for found in LITERAL.finditer(call.split('Log(')[0])]
        for before, text in zip(['', *literals], literals):
            assert not SENTENCE.search(text) or re.fullmatch(r's[A-Z]\w+', before), f'{path.name}: {text}'
