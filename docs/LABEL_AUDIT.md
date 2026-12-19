# Adaption label audit (2026-12-19)

Source of full-dataset numbers: Adaption's own "How original language labels map to enhanced labels"
and "Language label changes by original label and writing system" charts on the dataset page.
Row-level check: first 100 rows of Adaption's View tab (adapted_rows.jsonl), compared with data/train.jsonl.

## Full dataset (1,434 rows), per Adaption's charts
Original counts: english 478, hindi 478, hinglish 478
Adapted counts:  english 474, hindi 420, hinglish 540
| old \ new | english | hindi | hinglish |
|---|---|---|---|
| english | 473 | 0 | 5 |
| hindi | 0 | 381 | 97 |
| hinglish | 1 | 39 | 438 |
Changed: 142 rows. By script: hindi Latin-only 97 of 253 changed, hindi Devanagari 0 of 225,
hinglish Devanagari-only 32 of 70, hinglish Latin-only 8 of 342, hinglish mixed script 0 of 66, english 5 of 478.

## Sample of 100 rows
8 changed, all judged wrong under spec/LABEL_SPEC.md (7 Roman Hindi -> hinglish, 1 English -> hinglish). 0 genuine fixes.

## Action
All 142 Adaption label changes reverted: the relaunched AutoScientist run uses the Uploaded version with the
"Original completion" column, i.e. the original labels for all 1,434 rows. Restored: 142. Kept: 0.
Caveat: only 100 rows were checked row by row; the other 134 changes are reverted on the evidence of the
script pattern. restore_labels.py redoes this per row from the full adapted JSONL if it is supplied.

## Held-out test set
210 rows (70 per label, 60 hard), data/test.jsonl, original labels, 0 overlap with the 1,434 training rows.
Router (pure Python) on it: english 100% (70/70), hindi 97.1% (68/70), hinglish 85.7% (60/70); overall 94.3%.
