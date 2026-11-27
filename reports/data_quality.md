# Data quality register

Treatments below are applied before any model is fit. Imputation of remaining demographic gaps happens inside each training fold (median for numbers, a fixed `missing` level for categories), so the fill values are not learned from held-out messages or events.

## Respondents

- Raw rows: 3012. Exact duplicate ids removed: 12. Rows kept: 3000.
- Labeled roster used for supervised learning and for population averages: A 1200, B 720, C 480.
- Unlabeled residents, held out of supervised labels and used only in the stretch task: 600.
- Remaining missing values after de-duplication:

- `segment`: 600
- `age`: 122
- `housing`: 84
- `area`: 96
- `income_band`: 92
- `education`: 83
- `institutional_trust`: 78
- `issue_concern`: 102
- `cost_sensitivity`: 88
- `peer_influence`: 88
- `primary_media`: 85
- `baseline_support`: 97

## Message exposures

- Raw rows: 36040. Exact duplicate `(respondent_id, message_id)` rows removed: 40.
- Sentiment values at or above 1.5 (the sentinel is 9.99; real sentiment stays inside -1 to 1) set to missing: 12.
- `support_change` values at or below -10 (the sentinel is -99) set to missing: 13.
- Free-text comments kept for examples only: 2908. They are too sparse to be a training label.

## Event exposures

- Rows: 24000. Duplicate keys: 0.
- Comments: 1900.
- `response_hours` is blank exactly when no statement was issued. The model sees hours 0 plus an explicit missingness flag, so silence is not filled with a typical delay.

## Targeting

Messages were not assigned evenly. The table is the share of each segment's message exposures by messenger. Celebrity copy is under-shown to segment B. Event messengers, in the second table, are close to balanced. Estimates of a messenger effect that use only the exposed sample can still be tilted. Scores used for decisions are the mean prediction over the full labeled roster of the segment, which is the audience a broadcast would reach.

### Message messenger mix (column shares)

messenger,A,B,C
celebrity,0.24131944444444445,0.1136574074074074,0.2534722222222222
expert,0.24138888888888888,0.27569444444444446,0.24947916666666667
official,0.18083333333333335,0.22199074074074074,0.15572916666666667
peer,0.1798611111111111,0.20636574074074074,0.17083333333333334
utility,0.15659722222222222,0.18229166666666666,0.17048611111111112


### Event messenger mix (column shares)

messenger,A,B,C
celebrity,0.14864583333333334,0.14270833333333333,0.146875
expert,0.16833333333333333,0.16909722222222223,0.16796875
none,0.170625,0.17673611111111112,0.16015625
official,0.21104166666666666,0.21215277777777777,0.21666666666666667
peer,0.16114583333333332,0.16145833333333334,0.15989583333333332
utility,0.14020833333333332,0.13784722222222223,0.1484375


## Reused language

Counts below are computed from the supplied files. They decide the text features.

- Training message sentences: 1193 rows, 167 unique strings after the sign-off is removed.
- Practice message sentences that already appear in training: 131 of 134 (97.8%).
- Training event quotes: 160 options, 16 unique quoted statements.
- Practice event quotes that reuse a training quote: 25 of 25 (100.0%).
- Blank `response_hours` (no statement): 27. Spoken hours in training: 1h × 23, 4h × 24, 12h × 17, 24h × 24, 48h × 24, 72h × 21. Options at 72 hours: 21.
- Smallest message-by-segment exposure cell: 4. Smallest option-by-segment cell: 14.
- Evidence language appears in 14 of 153 training messages and 20 of 160 options.
- Accountability language appears in 0 of 153 training messages and 79 of 160 options.

A practice sentence that never appears in the training fold is an all-zero sentence indicator. Recycled wording is not treated as proof that the model will handle new communications.

`flag_evidence` matches data, evidence, study, research, source, facts, or numbers. `flag_accountability` matches sorry, responsible, mistake, credit, or fixing. Accountability language is absent from the 153 training messages and present in 79 options, so it is an event feature. Evidence language is uncommon in messages (14 of 153) and is kept because the explain-with-data quotes are a separate family from the cost and climate flags already in the model. The search grid uses every spoken hour that appears in training, all of them at least 1: 1, 4, 12, 24, 48, 72.

