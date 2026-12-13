# Data

| File | Rows | Purpose |
|---|---|---|
| inquiries_dataset.csv | 630 | Main labelled set (105 per intent). Split 70/15/15 by src/data_utils.py |
| splits.csv | 630 | id → train/val/test assignment (stratified, seed 42) - written by python -m src.train |
| unseen_test_set.csv | 108 | Independently written unseen-template test set (18 per intent). Never used for training or tuning |
| relabel_audit_sample.csv | 60 | Stratified 10% re-label sample (10 per intent) for the label-consistency check |
| generation/build_dataset.py | – | Script that regenerates inquiries_dataset.csv exactly (seed 42) |
| generation/build_unseen_set.py | – | Holds the hand-written unseen messages and writes unseen_test_set.csv |

## Columns
id, message, language_style (english / roman_urdu / mixed), intent (6 classes), ielts_band, gpa, country, budget.
Empty entity cells mean the student did not state that field. Canonical formats: ielts_band "6.5", gpa "3.20" or "78%", country "UK", budget "2000000 PKR" (amount + ISO currency). See labeling_guide.md.

## Source and how it was created
* **100% synthetic.** No real customer chats, screenshots or scraped content were used. All names (e.g. "Hamza", "Ayesha"), phone numbers, amounts and university choices are invented.
* **Main set:** written as ~50 hand-written message patterns per intent in English, Roman Urdu and code-switched style, based on the kinds of questions a study-abroad front desk receives (admissions, visas, IELTS, documents, fees, branch/other). build_dataset.py fills slots (country aliases and typos, IELTS/GPA phrasings, lakh/crore/$/£ budgets, programmes, cities), adds greetings/closings and realistic chat noise (lower-casing, dropped punctuation, "plz/hy/mujhy" spellings, letter swaps, emojis). Gold entity labels are produced together with the text, so they are exact by construction. The same slot-filled text may appear at most twice (with different greeting/noise) and exact duplicates are removed.
* **Unseen set:** 108 messages written one by one (not from the templates), with different vocabulary and topics (e.g. 221(g), Graduate Route, OET, Europass, Meezan transfer, franchise, Hajj packages). 35% of its word types never occur in the main set. *Note: the proposal planned this set to be written by classmates/friends. The current version was written separately from the templates with AI assistance; if time allows, replace or extend it with messages written by 2–3 classmates and re-run python -m src.evaluate.*
* **AI assistance:** an AI assistant helped draft message patterns and the unseen messages; every pattern was reviewed for realism and correct labelling (SOP-9.7).

## Quality checks
* 10% stratified re-label audit (data/relabel_audit_sample.csv): a second blind annotation pass agreed with the original labels on 60/60 messages (Cohen's kappa = 1.00). Because this pass was AI-assisted, the student should add their own re-label in the relabel_student_pass column and run python -m src.relabel_audit.
* No duplicate ids or messages; no overlap between the main set and the unseen set; all 6 classes present in every split.

## Privacy and licence (SOP-9.1, 9.2, 7.13)
* Contains no personal or sensitive data. Any phone number pattern is fake.
* If real company data is used in future it must be anonymised and used only with Boston Career Consultants' written permission.
* Licence: original team work, released under **CC BY 4.0** for coursework and research use. No third-party data. Large files: none (all files < 200 KB), so nothing needs to be downloaded.

## Regenerate
    python data/generation/build_dataset.py      # main set (deterministic, seed 42)
    python data/generation/build_unseen_set.py   # unseen set
