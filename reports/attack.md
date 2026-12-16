# Phase 1: attack report

Generated 2026-11-26T04:17:18+00:00 by `scripts/report_attack.py` from `results/attack.json`.
Machine: Mac17,3, macOS 26.6.2. Windows: 20 ms before to 110 ms after each key-down, resampled to 800 Hz, high-passed at 20 Hz.


**In plain words.** An attacker who already has a recording of this typist (other sessions, same laptop) and listens to the accelerometer during a new session guesses the right key 33.4% of the time (the right key is in its top 3 guesses 58.3% of the time; guessing blindly gives 3.2%). After the language model, 22.3% of whole words come out right and the character error rate is 58.1%. Balanced accuracy by surface: desk 18.4%, lap 38.7%, towel 21.6%. With the gyroscope as well (the 7 sessions that recorded it, same strict hold-out), top-1 is 67.8%, 76.7% of words come out right and character accuracy after the LM is 91.0%. On the easier paper-style split (the test session is also in training), per-key top-1 reaches 76.8% and character accuracy after the LM 94.0%; that is not the headline (see below).

## Baseline vs best

| | top-1 | top-3 | balanced |
|---|---|---|---|
| baseline (cnn) | 27.8% | 51.9% | 20.2% |
| best (nested) | 33.4% | 58.3% | 26.9% |

## Data

| session | typist | surface | keystrokes |
|---|---|---|---|
| `owner/atk-20261125-014915-desk` | owner | desk | 1544 |
| `owner/atk-20261125-015326-desk` | owner | desk | 1557 |
| `owner/atk-20261125-015748-desk` | owner | desk | 1557 |
| `owner/atk-20261125-020214-lap` | owner | lap | 1601 |
| `owner/atk-20261125-183038-lap` | owner | lap | 1146 |
| `owner/atk-20261125-191607-lap` | owner | lap | 1169 |
| `owner/atk-20261125-191945-lap` | owner | lap | 1154 |
| `owner/atk-20261125-192308-lap` | owner | lap | 1230 |
| `owner/atk-20261125-192659-towel` | owner | towel | 1168 |
| `owner/atk-20261125-193130-desk` | owner | desk | 1183 |
| `owner/atk-20261125-193503-desk` | owner | desk | 1162 |
| `owner/p0-20261124-210125-typing` | owner | desk | 2987 |

Hold-out scheme: **leave-one-session-out**: each session is tested by a model trained on the same typist's other sessions.

## Per-key accuracy (same typist)

| model | n | top-1 | top-3 | balanced | majority chance | uniform chance |
|---|---|---|---|---|---|---|
| knn | 17458 | 12.1% | 25.8% | 7.2% | 15.3% | 3.2% |
| cnn | 17458 | 27.8% | 51.9% | 20.2% | 15.3% | 3.2% |
| nested | 17458 | 33.4% | 58.3% | 26.9% | 15.3% | 3.2% |

Top-1 is inflated by the most common key (space); balanced accuracy (mean per-class recall) is the number to compare with uniform chance. knn and cnn use a fixed recipe; `nested` picks its model on the training sessions only (next section). Nothing was tuned on these folds.

![confusion](img/attack_confusion_nested.png)

## Model selection (nested, by session)

Each outer fold picks one candidate using only its training sessions (2 session-disjoint inner folds, metric: balanced accuracy); the pick is retrained as a 3-seed ensemble and scored once on the held-out session. Candidate rows are single-seed scores on the same outer folds, for comparison only: choosing the best row would be tuning on the test folds.

| Model | Top-1 | Top-3 | Balanced | Δ balanced vs baseline | Note |
|---|---|---|---|---|---|
| cnn | 27.8% | 51.9% | 20.2% | +0.0 pp | baseline: 3-block CNN, 20+110 ms, key-aligned |
| cnn+aug | 28.2% | 52.2% | 19.9% | -0.3 pp | gain/noise/time-warp augmentation |
| cnn+aug+norm | 28.5% | 52.0% | 21.2% | +1.0 pp | per-session normalisation |
| cnn+aug+onset | 25.6% | 48.9% | 18.6% | -1.6 pp | windows on the IMU onset |
| cnn+aug+long | 27.2% | 50.6% | 19.9% | -0.3 pp | 30+170 ms window |
| rescnn+aug | 31.4% | 56.3% | 25.0% | +4.8 pp | residual CNN |
| inception+aug | 30.3% | 54.3% | 23.2% | +3.0 pp | InceptionTime, as in BRUTUS (arXiv 2609.21569) |
| ctx+aug | 31.8% | 56.9% | 26.4% | +6.2 pp | shared encoder over previous/current/next keystroke |
| gbm | 26.7% | 48.3% | 13.9% | -6.3 pp | STFT log-power + gradient boosting |
| nested (single seed) | 31.5% | 56.1% | 25.5% | +5.3 pp | chosen per fold on training sessions only |
| nested + ensemble | 33.4% | 58.3% | 26.9% | +6.7 pp | chosen model, 3-seed ensemble |

Chosen per fold: owner/atk-20261125-014915-desk → rescnn+aug, owner/atk-20261125-015326-desk → rescnn+aug, owner/atk-20261125-015748-desk → rescnn+aug, owner/atk-20261125-020214-lap → rescnn+aug, owner/atk-20261125-183038-lap → rescnn+aug, owner/atk-20261125-191607-lap → rescnn+aug, owner/atk-20261125-191945-lap → ctx+aug, owner/atk-20261125-192308-lap → ctx+aug, owner/atk-20261125-192659-towel → rescnn+aug, owner/atk-20261125-193130-desk → rescnn+aug, owner/atk-20261125-193503-desk → rescnn+aug, owner/p0-20261124-210125-typing → rescnn+aug.

## Gyroscope ablation

Model `rescnn+aug`, 3-seed ensemble, leave-one-session-out over the sessions that recorded the gyroscope; every arm uses the same folds, seeds and keystrokes. Generated 2026-12-16T00:05:28+00:00.

| setup | sessions | keystrokes | channels | top-1 | top-3 | balanced | words (LM) | char acc (LM) |
|---|---|---|---|---|---|---|---|---|
| accel | 7 | 8212 | 3 | 38.7% | 64.1% | 32.2% | 41.0% | 58.7% |
| accel+gyro | 7 | 8212 | 6 | 67.8% | 88.4% | 61.4% | 76.7% | 91.0% |
| accel+gyro+adabn | 7 | 8212 | 6 | 70.2% | 90.3% | 64.1% | 81.8% | 93.0% |

Adding the gyroscope changes balanced accuracy by +29.2 points.

## Paper-style score

**Paper-style (easier: same session seen in training).** For comparison with papers that split keystrokes at random (e.g. BRUTUS, arXiv 2609.21569). Split: 5-fold stratified by key, keystrokes shuffled across sessions (seed 0). Every test keystroke's own session (same day, posture and chassis contact) is in the training set, so these numbers are higher than the leave-one-session-out headline and must be read next to it.

| setup | sessions | keystrokes | channels | top-1 | top-3 | balanced | words (LM) | char acc (LM) |
|---|---|---|---|---|---|---|---|---|
| all sessions, accel | 12 | 17458 | 3 | 40.7% | 67.2% | 33.5% | 29.5% | 51.7% |
| gyro sessions, accel | 7 | 8212 | 3 | 45.9% | 71.1% | 39.8% | 44.2% | 66.9% |
| gyro sessions, accel+gyro | 7 | 8212 | 6 | 76.8% | 93.7% | 71.9% | 81.2% | 94.0% |

## Words

Decoded backspaces erase the previous character before scoring; words are scored against the final typed text, lines cut at the true Enter keys. CER = character edits (Levenshtein) over typed characters. *Char beam*: character n-gram beam search. *Word LM*: a dynamic program that places word boundaries where the classifier's space/comma/period probability and the words on both sides agree, then picks each word from a word-frequency list built from public-domain Gutenberg novels (never from the typing corpus); unlisted words fall back to the top letters. LM weights were set on simulated classifier noise, not on these sessions.

| model | words | word acc, raw | word acc, char beam | word acc, word LM | CER, raw | CER, char beam | CER, word LM |
|---|---|---|---|---|---|---|---|
| knn | 2001 | 0.3% | 4.1% | 4.9% | 82.8% | 78.9% | 78.3% |
| cnn | 2001 | 0.9% | 14.8% | 15.2% | 73.7% | 67.2% | 65.9% |
| nested | 2001 | 1.6% | 18.4% | 22.3% | 70.6% | 60.7% | 58.1% |

Word accuracy and CER are scored on 191 natural-prose lines; 84 lines of the letter-flattened corpus (v2) are left out (they train the per-key model, but they are word salad).

## Keystroke detection

Energy detector, threshold picked by blocked CV per session (see phase0): precision 75.1%, recall 76.2%, F1 75.7% (n=17458).

## By surface

| model | surface | n | top-1 | balanced |
|---|---|---|---|---|
| knn | desk | 9990 | 10.7% | 5.9% |
| knn | lap | 6300 | 14.7% | 9.0% |
| knn | towel | 1168 | 10.8% | 6.3% |
| cnn | desk | 9990 | 22.9% | 13.1% |
| cnn | lap | 6300 | 36.3% | 29.2% |
| cnn | towel | 1168 | 23.7% | 18.3% |
| nested | desk | 9990 | 27.5% | 18.4% |
| nested | lap | 6300 | 43.8% | 38.7% |
| nested | towel | 1168 | 28.6% | 21.6% |

## Typing errors and corrections

| keystroke type | n | knn top-1 | cnn top-1 | nested top-1 |
|---|---|---|---|---|
| ok | 15655 | 11.4% | 26.3% | 31.6% |
| typo | 90 | 10.0% | 25.6% | 28.9% |
| fixed | 547 | 11.5% | 20.5% | 26.5% |
| erased | 167 | 14.4% | 26.9% | 34.7% |
| backspace | 724 | 25.7% | 55.8% | 69.1% |
| enter | 275 | 22.2% | 54.5% | 58.9% |

| model | backspace recall | backspace precision | enter recall | enter precision |
|---|---|---|---|---|
| knn | 25.7% (n=724) | 21.1% | 22.2% (n=275) | 32.4% |
| cnn | 55.8% (n=724) | 46.5% | 54.5% (n=275) | 46.9% |
| nested | 69.1% (n=724) | 65.7% | 58.9% (n=275) | 71.1% |

## Cross-typist

Only one typist (owner): no cross-typist result.

## Learning curve

| model | fraction | training keystrokes | top-1 | balanced |
|---|---|---|---|---|
| knn | 10% | 1600 | 11.1% | 6.5% |
| knn | 20% | 3200 | 11.2% | 6.6% |
| knn | 50% | 8001 | 11.3% | 6.9% |
| knn | 100% | 16003 | 12.1% | 7.2% |
| cnn | 10% | 1600 | 20.0% | 10.8% |
| cnn | 20% | 3200 | 22.0% | 13.7% |
| cnn | 50% | 8001 | 24.9% | 18.1% |
| cnn | 100% | 16003 | 27.8% | 20.2% |
| nested | 10% | 1600 | 20.4% | 13.0% |
| nested | 20% | 3200 | 23.3% | 16.5% |
| nested | 50% | 8001 | 27.5% | 21.8% |
| nested | 100% | 16003 | 31.5% | 25.5% |

Rule: if balanced accuracy gains less than 1.0 points from 50% to 100% of the training data, the curve has levelled off; otherwise more data still helps.

- **knn: levelled off** (+0.3 points from 50% to 100%).
- **cnn: more data still helps** (+2.1 points from 50% to 100%).
- **nested: more data still helps** (+3.7 points from 50% to 100%).

![learning curve](img/attack_learning_curve.png)

## Data-collection efficiency

Generated by `keytremor efficiency` 2026-11-25T14:22:46+00:00; leave-one-session-out, mean of 3 seeds (± = sd over seeds). Question: per minute of typing, which data helps most? Nothing here picks a model.

### Class-balanced vs prose-distributed training data

Each training fold is cut to a fraction, either uniformly at random (the prose mix) or spread as evenly as possible over the 31 keys (what the letter-flattened corpus v2 gives). Training on balanced data also shifts the model's class prior, which can raise balanced accuracy by itself; the *prior-corrected* column divides the uniform runs' probabilities by their training prior (free, no new data). Each verdict's baseline is the better of the uniform run's raw and prior-corrected scores. The balanced subsample can only reuse the few rare-key windows prose produced, so it understates what a corpus that really types more rare keys would give.

| model | training set | fraction | training keystrokes | top-1 | balanced | balanced, prior-corrected |
|---|---|---|---|---|---|---|
| cnn | balanced | 25% | 1823 | 11.1% | 9.2% ± 0.4 | 8.6% |
| cnn | uniform | 25% | 1823 | 17.6% | 8.5% ± 0.3 | 7.5% |
| cnn | balanced | 50% | 3647 | 13.2% | 10.6% ± 0.2 | 9.5% |
| cnn | uniform | 50% | 3647 | 20.1% | 9.8% ± 0.1 | 7.7% |
| cnn | balanced | 75% | 5470 | 16.0% | 11.0% ± 0.2 | 9.2% |
| cnn | uniform | 75% | 5470 | 20.5% | 10.3% ± 0.1 | 8.3% |
| cnn | full | 100% | 7294 | 21.0% | 10.5% ± 0.2 | 9.0% |
| ctx+aug | balanced | 25% | 1823 | 10.9% | 10.4% ± 0.3 | 10.3% |
| ctx+aug | uniform | 25% | 1823 | 16.6% | 9.7% ± 0.2 | 8.2% |
| ctx+aug | balanced | 50% | 3647 | 14.0% | 12.2% ± 0.3 | 11.9% |
| ctx+aug | uniform | 50% | 3647 | 19.0% | 11.3% ± 0.4 | 10.6% |
| ctx+aug | balanced | 75% | 5470 | 16.7% | 12.9% ± 0.4 | 12.4% |
| ctx+aug | uniform | 75% | 5470 | 20.5% | 12.7% ± 0.0 | 11.8% |
| ctx+aug | full | 100% | 7294 | 21.9% | 13.6% ± 0.1 | 12.6% |

- **cnn, 25% of the data: no clear difference (+0.7 pp, threshold ±1 pp)** (balanced subsample vs the better of uniform raw / prior-corrected; uniform data needs 2824 keystrokes for the same balanced accuracy (1.55× the 1823)).
- **cnn, 50% of the data: no clear difference (+0.8 pp, threshold ±1 pp)** (balanced subsample vs the better of uniform raw / prior-corrected; uniform data needs more than 7294 keystrokes for the same balanced accuracy (>2.00× the 3647)).
- **cnn, 75% of the data: no clear difference (+0.6 pp, threshold ±1 pp)** (balanced subsample vs the better of uniform raw / prior-corrected; uniform data needs more than 7294 keystrokes for the same balanced accuracy (>1.33× the 5470)).
- **ctx+aug, 25% of the data: no clear difference (+0.7 pp, threshold ±1 pp)** (balanced subsample vs the better of uniform raw / prior-corrected; uniform data needs 2669 keystrokes for the same balanced accuracy (1.46× the 1823)).
- **ctx+aug, 50% of the data: no clear difference (+1.0 pp, threshold ±1 pp)** (balanced subsample vs the better of uniform raw / prior-corrected; uniform data needs 4897 keystrokes for the same balanced accuracy (1.34× the 3647)).
- **ctx+aug, 75% of the data: no clear difference (+0.2 pp, threshold ±1 pp)** (balanced subsample vs the better of uniform raw / prior-corrected; uniform data needs 5969 keystrokes for the same balanced accuracy (1.09× the 5470)).

### By surface (uniform subsample)

| fraction | desk | lap |
|---|---|---|
| 25% | 9.1% | 4.6% |
| 50% | 10.9% | 4.6% |
| 75% | 11.6% | 4.2% |
| 100% | 11.9% | 4.2% |

Sessions per surface: desk 4, lap 1. A surface with one session is only ever tested by a model trained on the other surfaces.

### Same minutes, more sessions

Fixed number of training keystrokes, taken from the start of 1, 2 or 4 training sessions (cnn, 2 seeds, rotating session choices).

| training sessions | keystrokes each | total | runs | top-1 | balanced |
|---|---|---|---|---|---|
| 1 | 1527 | 1527 | 40 | 13.0% | 7.7% ± 4.0 |
| 2 | 763 | 1527 | 40 | 17.3% | 8.6% ± 3.1 |
| 4 | 381 | 1527 | 10 | 18.5% | 8.3% ± 2.3 |

- **no clear difference** (4 vs 1 sessions at equal total: +0.5 pp balanced).

### Typing corpora

Class shares if every prompt line is copied exactly (⏎ once per line, ⌫ not counted). *Neighbours*: distinct keys typed right before or after a rare letter.

| corpus | characters | prompt lines | rarest class | rarest share / mean share | `q` neighbours | `x` neighbours | `j` neighbours | `z` neighbours | `k` neighbours |
|---|---|---|---|---|---|---|---|---|---|
| v1 | 2863 | 49 | `x` | 0.15 | 5 | 9 | 5 | 10 | 12 |
| v2 | 11411 | 197 | `⏎` | 0.52 | 9 | 18 | 8 | 14 | 15 |

## Limitations

- **towel: only 1 session** (the protocol asks for 3). Its held-out test used a model trained only on the 11 other-surface sessions, so the towel row measures cross-surface transfer more than same-surface accuracy.
- **One typist.** Every number is same-typist; nothing here says how the attack transfers to a stranger.
