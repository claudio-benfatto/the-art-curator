"""The model's Markdown as Telegram HTML (`clients/telegram_format.py`). Pure: no network."""

import pytest

from art_curator.clients.telegram_format import to_telegram_html


@pytest.mark.parametrize(
    ("markdown", "html"),
    [
        ("plain words", "plain words"),
        ("**MACBA** first", "<b>MACBA</b> first"),
        ("an *italic* word", "an <i>italic</i> word"),
        ("**bold with *italic* inside**", "<b>bold with <i>italic</i> inside</b>"),
        ("run `search_events`", "run <code>search_events</code>"),
        ("`**not bold**`", "<code>**not bold**</code>"),
        ("## This weekend", "<b>This weekend</b>"),
        ("- one\n- two", "• one\n• two"),
        ("* one\n* two", "• one\n• two"),
        (
            "[Fundació Miró](https://www.fmirobcn.org/ca/?a=1&b=2)",
            '<a href="https://www.fmirobcn.org/ca/?a=1&amp;b=2">Fundació Miró</a>',
        ),
        ("**[Bold link](https://x.cat)**", '<b><a href="https://x.cat">Bold link</a></b>'),
    ],
)
def test_paired_markers_become_tags(markdown, html):
    assert to_telegram_html(markdown) == html


@pytest.mark.parametrize(
    ("markdown", "html"),
    [
        # Escaped, always: these are what Telegram's HTML parser reads as markup.
        ("Art & Design <3 > 2", "Art &amp; Design &lt;3 &gt; 2"),
        ("<b>not ours</b>", "&lt;b&gt;not ours&lt;/b&gt;"),
        # Unpaired, or not markers at all: left as they are.
        ("**Expo", "**Expo"),
        ("2 * 3 * 4", "2 * 3 * 4"),
        ("a ** b", "a ** b"),
        ("snake_case and __dunder__ and _x_", "snake_case and __dunder__ and _x_"),
        ("https://example.cat/a_b_c", "https://example.cat/a_b_c"),
        ("[a link](javascript:alert(1))", "[a link](javascript:alert(1))"),
        # A pair does not reach across a line break.
        ("**one\ntwo**", "**one\ntwo**"),
    ],
)
def test_everything_else_stays_text(markdown, html):
    assert to_telegram_html(markdown) == html


def test_a_quote_in_a_link_cannot_end_its_attribute():
    assert to_telegram_html('[x](https://a.cat/"onclick)') == (
        '<a href="https://a.cat/&quot;onclick">x</a>'
    )
