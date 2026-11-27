# AI review log

Predictions in the submission files come from the trained models. Nothing in this package calls a hosted language model.

1. Two baselines that do not see outcomes. The profile rubric in `riverton/llm_baseline.py` is a hand rule and is labeled `profile`. The local instruction model is labeled `llm`. It is asked once, from the segment descriptions plus the message or event text, and the replies are cached. Neither baseline is the shipped scorer. No file is sent to Claude or GPT.
2. Response tags. A first-pass tagger and a reviewed tagger both run on every historical response. They disagree on 17 of 160 responses. Example the review changed: "48 hours after the news broke, the Riverton Town Council said: "Although we are not at fault, we will offer a one-time credit as a goodwill gesture."". The first-pass tagger called it `deflect` because a denial phrase is present. The reviewed label is `compensate` / `defensive`, because the operative offer is a credit.
3. Designed statements. The search scores a finished sentence built from the whole event description. The file contains that scored sentence. Nothing is rewritten after the score. A statement is removed when it omits a documented cause, leaves a false claim uncorrected, skips the people affected, announces a meeting the description does not, or adds a payment, place, reopening, or corrective-action count the description does not support.

The miss a person caught is the tagger, not a hosted-model draft. The unreviewed tagger treats "Although we are not at fault, we will offer a one-time credit" as deflect. The reviewed label is compensate, because the operative offer is a credit. That correction is what the model trains on.


## Where the profile rubric missed

On held-out content, the rubric's highest score for segment A was message `MSG-17D4` at 0.550. Residents who saw it had mean support 0.477. The highest observed support in that segment was `MSG-21B2` at 1.096, which the rubric scored 0.250.
Rubric pick: The deadline is close. We owe it to the next generation to act. A modern grid is a dependable grid. 19% of Riverton's emissions come from home energy. From Riverton High to the Old Mill district. Every household that joi
Observed best: Imagine a brighter, cleaner Riverton. The Riverton Clean Power Program can cut a typical household's energy bill. Climate change is a question of fairness, and the Riverton Clean Power Program is our answer. Participants
The rubric does not see outcomes, so it cannot learn which wording actually moved the segment. The trained model is the one used for picks.

## Local instruction model

Model `Qwen/Qwen2.5-1.5B-Instruct`, revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. Torch 2.6.0+cu124, transformers 4.57.6.
The prompt contains the three segment descriptions and the message or event text and metadata. It does not contain exposure rows, outcomes, or respondent history. The cache is `local_llm_cache.json` with 939 parsed replies.
Scoring reads that cache. It does not load the model, and this baseline is not the shipped scorer.

Every reply parsed on the first request. There was no generation error to correct.
Where a cached prediction missed the residents who saw the message:
For segment C, the model predicted support_change 1 for `MSG-5D9E`. The 31 residents in that segment who saw it had mean support -0.627.
Message: For your information. Community solar lets renters and owners save without buying panels. Rebates cover up to 25% of installation costs. Right here on Mill Street and across the East Side. Locking in rates protects you f
On segment B, the highest cached score was `MSG-37FC` at 1, with observed mean support 0.615 (64 residents). The highest observed support was `MSG-2FC0` at 1.124 (69 residents), which the model scored 0.
Those cached numbers were kept. The trained model is the one used for picks.
The replies are coarse. Message support_change takes 2 values (0, 1), and event trust_change takes 4 (-1, 0, 1, 3). Those numbers were kept. They were not replaced with the profile rubric.
