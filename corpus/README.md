# Corpus

`v1.txt` is fixed: never edit it, add `v2.txt` instead, so sessions stay comparable.
It is normalized by `keytremor.corpus.normalize` (lowercase, `a-z`, space, `.`, `,`).

Sources (public domain): the Gettysburg Address (A. Lincoln, 1863, Bliss copy), the
opening of the Declaration of Independence (1776), and common English pangrams, added so
every letter class has enough samples. Enter is typed at the end of each prompt line.

`v2.txt` is for training the per-key model, not for reading:
real English words picked by `scripts/build_v2.py` (deterministic) from `words.txt` so every key
class is at least half its fair share (v1: the rarest, `x`, is about a sixth). Prose spends most
typed minutes on space/e/t, which the model already knows; v2 makes `q x j z k . ,` as common as
the other letters, and favours words that put a rare letter next to a new neighbour (more
digraph variety for the context model). It reads as word salad in short comma/period phrases, so
word accuracy and CER are never scored on v2 lines: `scripts/record_attack.sh` ends every
session with a few v1 prose lines and eval scores words only on those. The coverage numbers
(class shares, rare-letter neighbours) are generated into `reports/attack.md`.

`words.txt` (LM word list with counts, used by `keytremor.lm` and `keytremor.wordbeam`) is built
from public-domain Project Gutenberg books (Alice's Adventures in Wonderland, The Adventures of
Tom Sawyer, Frankenstein, A Tale of Two Cities; see its header). It is never built from `v1.txt`,
so the decoder does not see the test text.
