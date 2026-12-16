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

`words.txt` (LM word list with counts, used by `keytremor.lm` and `keytremor.wordbeam`) and
`bigrams.txt` (word pairs, `keytremor.bigram`) are built from public-domain Project Gutenberg books:
the English books of Gutenberg's own top-100 list (2026-12-15), see `scripts/gutenberg.py` and the
file headers. They are never built from `v1.txt`, and any book that shares 6 words in a row with
`v1.txt` is dropped before counting (the list holds Lincoln's collected papers, which contain the
Gettysburg Address, and books quoting the Declaration of Independence), so the decoder does not see
the test text. Until 2026-12-16 both came from 10 novels; `v2.txt` was generated from that earlier
word list and stays as it is.
