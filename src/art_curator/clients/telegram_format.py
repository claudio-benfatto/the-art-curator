"""The model's Markdown as Telegram HTML (`parse_mode="HTML"`), for the bot's replies.

The curator writes Markdown: `**bold**` most of all, sometimes `*italic*`, `` `code` ``,
`[text](url)`, a `# heading` or a `- ` list. Sent as plain text, Telegram shows the markers.
Telegram's own Markdown modes would refuse the whole message over one unpaired `*` or `_`, so the
reply goes as HTML instead: every `&`, `<` and `>` is escaped, and only markers that come in pairs
on one line become tags. An unpaired marker stays as it is, so a reply still being written (a
draft) shows `**Expo` until the closing `**` arrives.

Not converted: `_italic_` and `__bold__`, since underscores are common in URLs and names; fenced
code blocks; tables. Converting markers that cross (`**a *b** c*`) gives tags that cross, which
Telegram refuses: the bot then sends the reply as plain text (`telegram_bot.send_markdown`).

The backend knows nothing of this (CLAUDE.md § 3): a web client would render the same Markdown its
own way.
"""

import html
import re

# `` `code` `` on one line. Its content is left as it is: no bold or links inside code.
CODE = re.compile(r"`([^`\n]+)`")
# `[text](https://…)`. Only http(s) links: Telegram refuses other schemes in a link.
LINK = re.compile(r"\[([^\]\n]+)\]\((https?://[^)\s]+)\)")
BOLD = re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*")
# `*italic*`: not part of `**`, and not `2 * 3 * 4`, which has spaces inside the stars.
ITALIC = re.compile(r"(?<![*\w])\*(?=[^\s*])(.+?)(?<=[^\s*])\*(?![*\w])")
HEADING = re.compile(r"^#{1,6}[ \t]+(.+?)[ \t#]*$", re.MULTILINE)
BULLET = re.compile(r"^([ \t]*)[-*+][ \t]+", re.MULTILINE)


def to_telegram_html(markdown: str) -> str:
    """`markdown` as Telegram HTML: escaped, with paired markers turned into tags."""
    text = html.escape(markdown, quote=False)
    # Line by line first: a heading becomes a bold line, a `- `/`* ` item a bullet (before the
    # italic pass, which would otherwise read `* item … *` as italic).
    text = BULLET.sub(r"\1• ", text)
    text = HEADING.sub(r"<b>\1</b>", text)
    # Then inline markers, outside code spans only. `split` with a group in the pattern puts the
    # code spans' contents at the odd positions.
    pieces = CODE.split(text)
    for at, piece in enumerate(pieces):
        if at % 2:
            pieces[at] = f"<code>{piece}</code>"
        else:
            pieces[at] = _inline(piece)
    return "".join(pieces)


def _inline(text: str) -> str:
    """Links, bold and italic in a stretch of escaped text with no code in it."""
    text = LINK.sub(_link, text)
    text = BOLD.sub(r"<b>\1</b>", text)
    return ITALIC.sub(r"<i>\1</i>", text)


def _link(match: re.Match[str]) -> str:
    label, url = match.groups()
    # The URL is already escaped for `&`, `<` and `>`; inside the attribute `"` must be too.
    href = url.replace('"', "&quot;")
    return f'<a href="{href}">{label}</a>'
