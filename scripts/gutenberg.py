"""Project Gutenberg books behind the LM word list and word pairs (build_words.py, build_bigrams.py).

BOOKS is the English part of Project Gutenberg's "Top 100 EBooks yesterday" list taken on 2026-12-15
(https://www.gutenberg.org/browse/scores/top), in its order: an outside ranking, not a hand pick, so
the choice of books was not made by looking at the typing corpus. Before counting, any book that
shares a run of RUN words with the typing corpus (corpus/v1.txt) is dropped: the list contains
Lincoln's collected papers (the Gettysburg Address) and books quoting the Declaration of
Independence, which would hand the decoder the test text. Only word counts are kept, no text.
"""

from __future__ import annotations

import re
import sys
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from keytremor import corpus  # noqa: E402

MIRROR = "https://gutenberg.pglaf.org/cache/epub"
RUN = 6  # words in a row shared with corpus/v1.txt that drop a book
START = re.compile(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", re.S)
END = re.compile(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG")
BOOKS = {  # Gutenberg ebook id: title (public domain in the US)
    1342: "Pride and Prejudice",
    11: "Alice's Adventures in Wonderland",
    84: "Frankenstein; or, The modern Prometheus",
    2701: "Moby Dick; Or, The Whale",
    19942: "Candide",
    18637: "The Constitution of the United States of America: Analysis and Interpretation",
    1661: "The Adventures of Sherlock Holmes",
    100: "The Complete Works of William Shakespeare",
    46: "A Christmas Carol in Prose; Being a Ghost Story of Christmas",
    345: "Dracula",
    98: "A Tale of Two Cities",
    145: "Middlemarch",
    2600: "War and Peace",
    1260: "Jane Eyre: An Autobiography",
    174: "The Picture of Dorian Gray",
    1513: "Romeo and Juliet",
    205: "Walden, and On The Duty Of Civil Disobedience",
    64317: "The Great Gatsby",
    1400: "Great Expectations",
    1184: "The Count of Monte Cristo",
    34122: "Roman Society from Nero to Marcus Aurelius",
    2554: "Crime and Punishment",
    2680: "Meditations",
    37106: "Little Women; Or, Meg, Jo, Beth, and Amy",
    1232: "The Prince",
    5200: "Metamorphosis",
    2641: "A Room with a View",
    74: "The Adventures of Tom Sawyer, Complete",
    1952: "The Yellow Wallpaper",
    43: "The strange case of Dr. Jekyll and Mr. Hyde",
    135: "Les Miserables",
    6593: "History of Tom Jones, a Foundling",
    16389: "The Enchanted April",
    67979: "The Blue Castle: a novel",
    35: "The Time Machine",
    394: "Cranford",
    4300: "Ulysses",
    3207: "Leviathan",
    28054: "The Brothers Karamazov",
    76: "Adventures of Huckleberry Finn",
    1259: "Twenty years after",
    768: "Wuthering Heights",
    120: "Treasure Island",
    55: "The Wonderful Wizard of Oz",
    2160: "The Expedition of Humphry Clinker",
    1080: "A Modest Proposal",
    4085: "The Adventures of Roderick Random",
    45: "Anne of Green Gables",
    10: "The King James Version of the Bible",
    6761: "The Adventures of Ferdinand Count Fathom - Complete",
    5197: "My Life - Volume 1",
    1727: "The Odyssey",
    158: "Emma",
    514: "Little Women",
    3300: "An Inquiry into the Nature and Causes of the Wealth of Nations",
    1497: "The Republic",
    2591: "Grimms' Fairy Tales",
    54488: "The Secret Doctrine, Vol. 2 of 4",
    44884: "The Geography of Strabo, Volume 1 (of 3)",
    23: "Narrative of the Life of Frederick Douglass, an American Slave",
    844: "The Importance of Being Earnest: A Trivial Comedy for Serious People",
    1998: "Thus Spake Zarathustra: A Book for All and None",
    36: "The war of the worlds",
    3296: "The Confessions of St. Augustine",
    7256: "The Gift of the Magi",
    57333: "Project Gutenberg Compilation of Short Stories by Chekhov",
    1228: "On the Origin of Species By Means of Natural Selection",
    132: "The Art of War",
    25344: "The Scarlet Letter",
    2542: "A Doll's House : a play",
    1399: "Anna Karenina",
    7370: "Second Treatise of Government",
    996: "Don Quixote",
    69300: "Korea and her neighbors",
    20203: "Autobiography of Benjamin Franklin",
    16: "Peter Pan",
    161: "Sense and Sensibility",
    34901: "On Liberty",
    36034: "White nights, and other stories",
    105: "Persuasion",
    244: "A Study in Scarlet",
    2852: "The Hound of the Baskervilles",
    219: "Heart of Darkness",
    41360: "The Elementary Forms of the Religious Life",
    8492: "The King in Yellow",
    4363: "Beyond Good and Evil",
    2981: "The Memoirs of Jacques Casanova de Seingalt, 1725-1798. Complete",
    3600: "Essays of Michel de Montaigne - Complete",
    47001: "De Officiis",
    2814: "Dubliners",
    1023: "Bleak House",
    26184: "Simple Sabotage Field Manual",
    766: "David Copperfield",
    215: "The call of the wild",
    3253: "The Papers and Writings of Abraham Lincoln, Complete",
    408: "The Souls of Black Folk",
}


def body(text: str) -> str:
    """Text between the Gutenberg START and END markers (licence boilerplate removed)."""
    m = START.search(text)
    text = text[m.end():] if m else text
    m = END.search(text)
    return text[:m.start()] if m else text


def runs(text: str) -> set[str]:
    """Every run of RUN consecutive words, after the word list's normalisation."""
    ws = [w for w in re.split(r"[ .,]+", corpus.normalize(re.sub(r"['’]", "", text))) if w]
    return {" ".join(ws[i:i + RUN]) for i in range(len(ws) - RUN + 1)}


def shares_typing_text(text: str) -> bool:
    """True when the book's body has RUN consecutive words in common with corpus/v1.txt."""
    return not runs(corpus.load("v1")).isdisjoint(runs(body(text)))


def load(books_dir: Path | None) -> dict[int, str]:
    """Raw text of every book in BOOKS (downloaded, or <id>.txt from books_dir) that passes
    shares_typing_text; the dropped ones are printed."""
    out = {}
    for i in BOOKS:
        if books_dir:
            text = (Path(books_dir) / f"{i}.txt").read_text(errors="replace")
        else:
            with urllib.request.urlopen(f"{MIRROR}/{i}/pg{i}.txt", timeout=120) as r:
                text = r.read().decode("utf-8", "replace")
        if shares_typing_text(text):
            print(f"dropped {i} ({BOOKS[i]}): shares {RUN} words in a row with corpus/v1.txt")
            continue
        out[i] = text
    return out
