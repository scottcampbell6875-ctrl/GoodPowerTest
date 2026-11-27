# Riverton Clean Power Program: Data Dictionary

All data is synthetic. Riverton, its residents, organizations and people are fictional.

**Scenario.** The Riverton Clean Power Program (community solar, heat-pump rebates and grid upgrades) communicates with residents through short messages and responds publicly to events. Residents fall into three audience segments, A, B and C (see `segment_profiles.md`). We have logged how residents reacted to past messages and to past event responses.

> Real-world data is messy and so is this. Inspect it before modelling, and tell us what you found and how you handled it.

## Files in `data/`

### `respondents.csv`: one row per resident
| Column | Type | Description |
|---|---|---|
| respondent_id | str | Unique resident id |
| segment | A / B / C / blank | Audience segment. **Blank = unlabeled** (stretch task) |
| age | int | Age in years |
| housing | own / rent | Housing tenure |
| area | urban / suburban / rural | Where they live |
| income_band | 1–5 | 1 = lowest, 5 = highest |
| education | high_school / some_college / bachelors / graduate | Highest education |
| institutional_trust | 1–7 | Trust in local government and institutions |
| issue_concern | 1–7 | How much they care about energy and climate issues |
| cost_sensitivity | 1–7 | How much household costs drive their decisions |
| peer_influence | 1–7 | How much friends and neighbors shape their views |
| primary_media | facebook / instagram_tiktok / tv / local_news / newsletter | Main information source |
| baseline_support | 1–7 | Support for the program before any messages |

### `messages_train.csv`: past messages (training)
| Column | Description |
|---|---|
| message_id | Unique id |
| text | Full message text, including the sign-off naming the sender |
| messenger | Type of sender: expert / peer / official / celebrity / utility |
| cta | Call to action: learn_more / sign_up / share / attend_event / none |
| word_count | Number of words |

### `message_exposures.csv`: who saw which message and how they reacted
| Column | Description |
|---|---|
| respondent_id, message_id | Keys |
| engaged | 1 if they clicked, replied or shared, else 0 |
| sentiment | Reaction sentiment from −1 (very negative) to +1 (very positive) |
| support_change | Change in support for the program after the message (post − pre, roughly −3 to +3) |
| comment | Optional free-text reaction (blank for most rows) |

Messages were **not** shown at random: the comms team targeted some content at some audiences. Each resident saw about a dozen messages.

### `events_train.csv`: past events
| Column | Description |
|---|---|
| event_id | Unique id |
| event_type | price_spike / outage / policy_announcement / safety_incident / misinformation_viral / funding_win |
| severity | 1 (minor) – 3 (major) |
| description | What happened |

### `event_options_train.csv`: how the program responded (several alternative responses per event, tested on different residents)
| Column | Description |
|---|---|
| event_id, option_id | Keys |
| response_text | The public response, including who said it and when |
| messenger | expert / peer / official / celebrity / utility / none |
| response_hours | Hours after the news broke (blank if there was no statement) |

### `event_exposures.csv`: who saw which event + response, and how they reacted
| Column | Description |
|---|---|
| respondent_id, event_id, option_id | Keys |
| trust_change | Change in trust in the program (roughly −3 to +3). **Primary outcome for events** |
| sentiment | −1 to +1 |
| support_change | Change in support for the program |
| comment | Optional free text |

### Practice test set (no outcomes): `messages_practice.csv`, `events_practice.csv`, `event_options_practice.csv`
Same columns as the training files. Submit your predictions for these with your deck (see `assignment_brief.pdf`, included in this package).

**If we run a live test during your session, it uses files in exactly this format** (`messages_live.csv`, `events_live.csv`, `event_options_live.csv`), with messages and events you have not seen.

## Objectives and targets
- **Messages:** maximize expected `support_change`.
- **Events:** maximize expected `trust_change`.
- **Targets:** `A`, `A+B`, `ALL`. Multi-segment targets weight segments by population share: A = 50%, B = 30%, C = 20%. So `A+B` = 62.5% A + 37.5% B, and `ALL` = 50% A + 30% B + 20% C.

## Allowed values for event response designs (`event_designs.csv`)
| Field | Allowed values |
|---|---|
| strategy | apologize_and_act, explain_with_data, compensate, community_forum, deflect, no_comment |
| messenger | expert, peer, official, celebrity, utility (use `none` with no_comment) |
| tone | empathetic, factual, defensive (use `none` with no_comment) |
| response_hours | any number of hours ≥ 1 (blank with no_comment) |
| response_text | the statement you would publish |

## Submission files (templates in `submission_templates/`)
| File | Contents |
|---|---|
| message_predictions.csv | Predicted support_change for every practice message × segment (A, B, C) |
| message_picks.csv | Your chosen message for each target (A, A+B, ALL) |
| event_option_predictions.csv | Predicted trust_change for every practice event option × segment |
| event_designs.csv | Your designed response for each practice event × target |
| cluster_assignments.csv | *(stretch)* Segment for each unlabeled respondent: A, B, C or NEW |
