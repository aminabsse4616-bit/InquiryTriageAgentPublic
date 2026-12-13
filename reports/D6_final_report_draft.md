# Inquiry Triage Agent: Roman-Urdu/English Inquiry Classification and Profile Extraction for a Study-Abroad Consultancy

**CS-451 Artificial Intelligence — Final Semester Project, Track B (Product)**
International Islamic University, Islamabad · Department of Software Engineering
Team **T07**: Amina Asjad (4616-FOC/BSSE/F23), team lead
Instructor: Dr. Ahmad Mustafa · Final package submission: 13 December 2026
Repository: https://github.com/aminabsse4616-bit/InquiryTriageAgentPublic · Live app: https://aminabsse4616-bit-inquirytriageagentpub-appstreamlit-app-nlszvq.streamlit.app/ · Demo video: T07_D9_Demo_Video.mp4

---

## 1. Abstract
Study-abroad consultancies in Pakistan receive many WhatsApp/Instagram inquiries written in English, Roman Urdu or a mix of both. Front-desk staff must read each message, forward it to the right counsellor and re-type the student's IELTS band, GPA, destination country and budget. We built the *Inquiry Triage Agent*, a Streamlit application that classifies each inquiry into six intents, routes it to one of six desks, extracts the four profile fields into a JSON record, and flags predictions with confidence below 0.60 for human review. On a synthetic, balanced dataset of 630 messages (stratified 70/15/15 split), a TF-IDF word + character n-gram model with a calibrated linear SVM reached macro-F1 0.979 on the held-out test split and 0.849 on an independently written 108-message unseen-template set, beating a keyword-rule router (0.860 / 0.824) and a multilingual sentence-embedding model (0.934 / 0.824). Rule-based extraction reached ≥0.99 field-level exact match on the unseen set and the median response time is 4.9 ms. All four acceptance criteria were met.

## 2. Introduction
**Problem and motivation.** Boston Career Consultants answers students on WhatsApp and Instagram. Messages such as "mujhe UK mein masters karna hai, IELTS 6.5, budget 20 lakh" mix languages, use non-standard Roman-Urdu spelling and contain typos. Manual triage causes slow first replies, wrong hand-offs and repeated data entry.

**Track.** Track B (Product): a working AI application for a named user group (front-desk staff), tested with outside users, with a measured evaluation of its model component.

**Objectives (measurable acceptance criteria).**

1. Intent classifier (6 classes) with macro-F1 ≥ 0.85 on the held-out test set and ≥ 0.80 on an unseen-template test set.
2. Extraction of IELTS band, GPA, destination country and budget with field-level exact-match accuracy ≥ 80%.
3. Response time < 2 s per message in the deployed app.
4. Messages with confidence < 0.60 flagged "needs human review".

**Contributions.** (i) a labelled, synthetic Roman-Urdu/English inquiry dataset with a labelling guide and a separate unseen-template test set; (ii) a leak-free comparison of two baselines and three learned models; (iii) a deployed agent combining a learned classifier with a rule-based extractor, confidence-based human review and explicit routing; (iv) an evaluation of how model accuracy affects the front-desk task.

## 3. Background: user and requirements
**Course techniques used.** (1) Text pre-processing and TF-IDF features with word and character n-grams; (2) linear classifiers — Logistic Regression and a Linear SVM with Platt (sigmoid) calibration [5]; (3) pretrained multilingual sentence embeddings (transfer learning) [3], [4]; (4) evaluation with precision, recall, F1 and confusion matrices; (5) a rule-based agent component (regular expressions) wrapped in a perceive–decide–act loop.

**User.** Front-desk staff and counsellors at Boston Career Consultants (primary), and indirectly the students who message the company. Staff are non-technical, work on desktop browsers, and need a quick answer: *who should handle this message and what are the student's details?*

**Functional requirements.**

| ID | Requirement | Acceptance test |
|---|---|---|
| FR1 | Accept a pasted message or a CSV of messages | App tabs "Single message" and "Batch CSV" |
| FR2 | Predict one of 6 intents with a confidence | macro-F1 ≥ 0.85 test, ≥ 0.80 unseen |
| FR3 | Route to the responsible desk | Every intent maps to exactly one agent (Table 3) |
| FR4 | Extract IELTS band, GPA, country, budget | ≥ 80% exact match per field |
| FR5 | Flag uncertain predictions | needs_human_review = confidence < 0.60 |
| FR6 | Handle invalid input safely | empty/emoji-only/gibberish → error message, routed to front desk |
| FR7 | Export a JSON record | Download JSON / CSV buttons |
| NFR1 | Response time | < 2 s per message |
| NFR2 | Usable without help | ≥ 3 outside users complete tasks (protocol in Section 6.8) |

## 4. Data
**Source and licence.** The dataset is entirely synthetic and original team work (CC BY 4.0); no real chats or personal data were used (fake names and numbers only). Message patterns were written for each intent in English, Roman Urdu and code-switched style; a script fills slots (country aliases/typos, IELTS/GPA phrasings, lakh/crore/$/£ budgets), adds greetings/closings and chat noise (lower-casing, "plz/hy/mujhy" spellings, letter swaps, emojis) and removes duplicates. Gold entity labels are generated together with the text. An AI assistant helped draft patterns; all were reviewed manually.

**Size and balance.** 630 messages, 105 per intent; language style: English 229, mixed 215, Roman Urdu 186. Median length 14 words. Profile fields are present in 50 (IELTS), 52 (GPA), 216 (country) and 51 (budget) messages, mostly in Study messages.

**Unseen-template set.** 108 messages (18 per intent) written separately from the templates, with new topics and vocabulary; 35% of its word types never occur in the main set. It is never used for training or tuning. In this version the unseen messages were written by the team with AI assistance, deliberately avoiding the generator templates; classmates did not contribute messages.

**Label quality.** A stratified 10% sample (60 messages) was re-annotated blind to the original label: 100% exact agreement, Cohen's κ = 1.00 [8]. Because this pass was AI-assisted, it is not fully independent of dataset creation; a human re-label pass of the same 60 messages (column relabel_student_pass) is scheduled before the viva.

**Pre-processing.** Lower-casing, URL/emoji removal, squeezing letter elongation, tokenisation that keeps numbers, %, /, $, £, €, and a Roman-Urdu variant lexicon (≈ 30 canonical forms, e.g. mujhy/mjhe → mujhe, lac/lakh → lakh, plz/pls → please).

**EDA findings** (Figure 1, notebook 01). Classes are balanced, so macro-F1 and accuracy are close. Intents have distinctive words (visa, ielts, fee, office) but these words also appear in other classes (e.g. "fee" in IELTS questions), which predicts the main confusions.

![Figure 1](figures/data_distribution.png)
*Figure 1. Messages per intent (left) and per language style (right), n = 630. The reader should conclude that classes are balanced and all language styles are represented.*

## 5. Method and system design
**Split protocol (leak-free).** The raw messages are split first — stratified 70/15/15 (441/94/95) with seed 42 — and saved to data/splits.csv. All vectorisers, scalers and classifiers are fitted on the training split only; hyper-parameters are selected by validation macro-F1; the test split and the unseen set are used once, in src/evaluate.py.

**Baselines.** (a) Majority class. (b) A keyword-rule router imitating front-desk triage: weighted keyword votes per intent, ties broken towards the more specific desk, default Branch/Other.

**Model 1 — TF-IDF + linear classifiers.** FeatureUnion of word 1–2-gram and character (char_wb) 3–5-gram TF-IDF (sublinear tf). Character n-grams capture spelling variants of Roman-Urdu words. Classifiers: multinomial Logistic Regression (C ∈ {0.3 … 100}) and a Linear SVM (C ∈ {0.03 … 30}) wrapped in 5-fold sigmoid calibration so that it outputs probabilities for the confidence threshold [5], [6].

**Model 2 — multilingual sentence embeddings.** Frozen paraphrase-multilingual-MiniLM-L12-v2 [3], [4], [9] encodes each message into a 384-d vector; a standardised Logistic Regression head (C ∈ {0.01 … 3}) is trained on top.

**Selection.** The model with the best validation macro-F1 among the fast TF-IDF models is deployed (calibrated Linear SVM, C = 3); the embeddings model is reported for comparison. It had the best validation score and needs no PyTorch at inference time, which keeps the Streamlit Cloud deployment small and fast.

**Entity extractor.** Regular expressions with context rules: IELTS — prefer "overall N", else a 1–9 half-band next to *ielts/band*, ignoring targets ("7 chahiye", "wants 7"), "no IELTS yet" and numbers next to *cgpa*; GPA — number next to *cgpa/gpa/cg* or "x/4", or an academic percentage (blocked near scholarship/discount/fee); country — alias/demonym/typo lexicon with fuzzy matching, first mention, cities and "canadian dollars" ignored; budget — amounts with lakh/crore/k/currency, accepted only with a budget cue (budget, afford, tak, within…) or a lakh/crore unit outside fee/payment context, normalised to "AMOUNT CUR".

**System architecture.** validate → normalise → classify → threshold → route → extract → JSON (Figure 2 / README §3). Invalid input (empty, whitespace, emoji/number-only, gibberish) is not classified; it is routed to the front desk with needs_human_review = true. Messages longer than 1000 characters are truncated with a warning; Urdu script triggers a warning.

**Table 3. Routing.** Study → Study Admissions Agent; Visa → Visa Counsellor Agent; IELTS → IELTS Prep Agent; Documents → Documentation Agent; Fees/Payment → Finance / Fee Desk; Branch/Other → Front Desk / General Support. Note: the proposal named four agents; we added two human desks so that every message has an owner.

![Figure 2](figures/pipeline_diagram.png)
*Figure 2. End-to-end triage pipeline as implemented in src/pipeline.py and the Streamlit app.*

## 6. Evaluation
### 6.1 Metrics and why
Macro-F1 is the primary metric because every intent matters equally to the business and it penalises a model that ignores small classes; accuracy and weighted-F1 are reported for completeness; per-class precision/recall show which desk receives wrong messages (precision) or misses its messages (recall); the confusion matrix shows which pairs are confused. For extraction we use field-level exact match (the value must equal the canonical gold string, and "no value" must be predicted as None) plus accuracy on rows where the field is present. Response time is measured end-to-end per message.

### 6.2 Main results
*Table 4. Macro-F1 per model (accuracy in brackets for test/unseen).*

| Model | Train | Val | Test | Unseen |
|---|---|---|---|---|
| Majority class | 0.048 | 0.046 | 0.048 (0.168) | 0.048 (0.167) |
| Keyword router | 0.857 | 0.903 | 0.860 (0.863) | 0.824 (0.824) |
| TF-IDF + LogReg (C=3) | 1.000 | 0.968 | 0.968 (0.968) | 0.841 (0.843) |
| **TF-IDF + cal. Linear SVM (C=3), deployed** | 1.000 | **0.989** | **0.979 (0.979)** | **0.849 (0.852)** |
| MiniLM embeddings + LogReg (C=0.1) | 1.000 | 0.969 | 0.934 (0.937) | 0.824 (0.824) |
| Soft-vote TF-IDF+embeddings (exploratory) | 1.000 | 0.979 | 0.978 | 0.907 |

![Figure 3](figures/model_comparison.png)
*Figure 3. Macro-F1 (0–1) of every approach on validation, test and unseen data; dashed lines show the targets. The deployed model meets both targets and beats both baselines.*

**Discussion.** the keyword router is a strong baseline because synthetic messages contain clear cue words, yet the learned model improves test macro-F1 by about 0.12 and unseen macro-F1 by 0.025. All learned models drop by 0.10–0.13 from test to unseen data: the test split shares templates with training, so it is optimistic, while the unseen set is the realistic estimate. The soft-vote result (0.907 unseen) suggests the two feature types make different errors, but it was found after looking at the unseen set, so it is reported only as future work.

### 6.3 Per-class results
*Table 5. Deployed model, per-class F1 (precision / recall).*

| Intent | Test F1 | Unseen F1 (P / R) |
|---|---|---|
| Study | 0.970 | 0.895 (0.85 / 0.94) |
| Visa | 1.000 | 0.833 (0.83 / 0.83) |
| IELTS | 1.000 | 0.833 (0.83 / 0.83) |
| Documents | 0.966 | 0.947 (0.90 / 1.00) |
| Fees/Payment | 0.970 | 0.811 (0.79 / 0.83) |
| Branch/Other | 0.968 | 0.774 (0.92 / 0.67) |

![Figure 4](figures/confusion_matrix_unseen.png)
*Figure 4. Confusion matrix on the unseen set (rows = true, columns = predicted). Most errors are Branch/Other messages predicted as Fees/Payment or Visa.*

### 6.4 Overfitting / underfitting analysis
Training macro-F1 is 1.000 for the deployed model and validation is 0.989 (gap 0.011); across the C grid, small C values lower validation F1 (0.956 at C ≤ 0.3) without lowering training F1, and the embedding head underfits at C = 0.01 (train 0.980, val 0.937). The tiny train–validation gap shows little overfitting *within the template distribution*, but the larger gap to the unseen set (0.989 → 0.849) shows the model partly memorises template phrasing — the real overfitting risk of synthetic data. Mitigations used: character n-grams, regularisation chosen on validation, calibration, and an unseen-template test.

![Figure 5](figures/overfitting_curve.png)
*Figure 5. Train vs validation macro-F1 against C (log scale) for the deployed model family.*

### 6.5 Results per language group (SOP-9.3)
Unseen-set macro-F1: English 0.861 (n=51), mixed 0.826 (n=30), Roman Urdu 0.854 (n=27); test: 0.979 / 0.966 / 1.000. Code-switched messages are slightly harder; no group falls below the 0.80 target.

### 6.6 Profile extraction
*Table 6. Field-level exact match (accuracy on rows where the field is present, n present).*

| Field | Test split (n=95) | Unseen set (n=108) |
|---|---|---|
| IELTS band | 1.000 (1.000, 11) | 1.000 (1.000, 6) |
| GPA / % | 1.000 (1.000, 10) | 1.000 (1.000, 9) |
| Destination country | 0.979 (0.946, 37) | 1.000 (1.000, 37) |
| Budget | 1.000 (1.000, 7) | 0.991 (0.833, 6) |

All fields exceed 80%. The rules were written while looking at the main dataset, so the unseen set is the fairer measure; its number of messages with IELTS/GPA/budget is small, so these estimates are uncertain.

![Figure 6](figures/extraction_accuracy.png)
*Figure 6. Exact-match accuracy per field (0–1); the dashed line is the 0.80 target.*

### 6.7 Error analysis (≥ 10 examples, grouped by cause)
The deployed model made 2 intent errors on the test split and 16 on the unseen set; the extractor made 1 error on the unseen set and 6 on the full main dataset (reports/error_analysis.csv).

| # | Message (shortened) | True → Pred (conf.) | Cause |
|---|---|---|---|
| 1 | "I need a refund of the IELTS course fee…" | Fees → IELTS (0.49, flagged) | Keyword of another desk ("IELTS") |
| 2 | "Need IELTS Life Skills A1 for my spouse visa…" | IELTS → Visa (0.61, not flagged) | Keyword of another desk ("spouse visa") |
| 3 | "Is the immigration health surcharge part of the UK visa fee…" | Visa → Fees (0.56, flagged) | Keyword "fee" + unseen term "surcharge" |
| 4 | "passport submit kiye 3 hafte ho gaye, tracking…" | Visa → Documents (0.51, flagged) | "passport" is a Documents cue in training |
| 5 | "I scored band 6.5 but my university in Canada wants 7…" | IELTS → Study (0.68, not flagged) | "university/Canada" pull towards Study |
| 6 | "Hi" | Branch/Other → Visa (0.41, flagged) | Too short, no cue |
| 7 | "mera number change ho gaya hai, naya 0333-…" | Branch/Other → Visa (0.72, not flagged) | Unseen phrasing, over-confident |
| 8 | "Do you also help with Hajj/Umrah or tourism packages?" | Branch/Other → Fees (0.39, flagged) | Out-of-domain request; "packages" ≈ fee package |
| 9 | "Do you organise university fairs?…" | Branch/Other → Fees (0.43, flagged) | No Branch/Other keyword (fair/event unseen) |
| 10 | "shukriya bhai… meri admission ho gayi" | Branch/Other → IELTS (0.38, flagged) | "admission" is a Study/IELTS word; thanks intent missed |
| 11 | "Is there any early-bird discount on your counselling package…" | Fees → Branch/Other (0.62, not flagged) | Unseen vocabulary ("early-bird") |
| 12 | "payment ki slip kahan upload karun portal par?" | Fees → Documents (0.52, flagged) | "upload/portal" are Documents cues |
| 13 | "OET ya IELTS, nurses ke liye Australia mein…" | IELTS → Study (0.53, flagged) | Multi-intent (test choice + country) |
| 14 | "Mere husband Australia mein parh rahe hain… dependent…" | Visa → Study (0.45, flagged) | Roman-Urdu phrasing of "dependent visa" unseen |
| 15 | "Please send me the document checklist for accounting and finance" (test) | Documents → Study (0.54, flagged) | Programme name dominates |
| 16 | "…immigration health surcharge… I have 15 lakh saved…" | budget 1500000 PKR → None | Fee cue ("visa fee") next to the amount overrides "saved" |
| 17 | "does a previous visa refusal from france affect my england visa?" | country UK → France | First-mention rule picks the non-destination country |
| 18 | "Diploma ke baad Untied States mein…" | country USA → None | Two-word typo not covered by fuzzy matching |

**Grouped causes.** (a) **keywords of another desk** (1–5, 10, 12): the model relies on cue words; (b) **short or out-of-domain messages** (6–9): little evidence, mostly caught by the flag; (c) **unseen vocabulary/phrasing** (7, 11, 14); (d) **multi-intent** (13, 15); (e) **extraction context rules** (16–18). 12 of the 16 unseen intent errors were flagged for review; 4 were confident errors (rows 2, 5, 7, 11), giving a 3.7% silent-misroute rate.

### 6.8 Usability evaluation (Track B)
**Protocol.** The usability test follows reports/usability_test_protocol.md and SOP-8.2: at least 3 (planned 5) people from outside the team, verbal consent, anonymous codes (P1…P5), about 15 minutes each on the deployed link. An optional manual baseline asks the participant to read message M1 on paper and write down the desk and the four profile fields, so the manual time can be compared with Task 1. The facilitator does not help unless the participant is stuck for 60 s.

| Task | Instruction | Success criterion |
|---|---|---|
| T1 | Paste M1 "mujhe Canada mein MS karna hai, IELTS 7, CGPA 3.1, budget 35 lakh" and report desk, IELTS band and budget | States Study Admissions Agent, 7.0, PKR 3,500,000 |
| T2 | Triage M2 "mera case ka kya bana?" and decide whether to forward automatically | Notices the **Needs Human Review** banner and says a human should check |
| T3 | Upload the 5-message CSV and download the results | Results CSV/JSON downloaded |

Feedback questions (1 = strongly disagree … 5 = strongly agree): **Q1** The app was easy to use without help. **Q2** I understood when I could trust the result and when to check it myself. **Q3** I would use this tool at a front desk. Plus one free-text question: "What one thing would you change?"

*Table 6a. Illustrative example table (Placeholder — pending live 3–5 user session). No human results are reported here yet; the cells show only the structure that will be filled during the session.*

| Code | Role | Manual (s) | T1 (s) | T1 ok | T2 (s) | T2 ok | T3 (s) | T3 ok | Q1 | Q2 | Q3 | Issue / change |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P1 | — | — | — | — | — | — | — | — | — | — | — | pending |
| P2 | — | — | — | — | — | — | — | — | — | — | — | pending |
| P3 | — | — | — | — | — | — | — | — | — | — | — | pending |

**Automated system check of the same tasks (measured).** Until the live session is completed, the three tasks and the invalid-input cases were executed automatically against the real app with Streamlit's headless AppTest and against the triage pipeline (13 Dec 2026, CPU server). These numbers measure the system, not human users.

*Table 6b. Headless run of the usability tasks and invalid-input stress test.*

| Case | System result | App rerun (s) | Pipeline (ms) |
|---|---|---|---|
| App cold start (first render) | renders, no exception | 1.594 | — |
| T1 — M1 (first triage, includes model load) | Study 0.95 → Study Admissions Agent; IELTS 7.0, GPA 3.10, Canada, PKR 3,500,000 — all T1 criteria met | 1.118 | 5.32 |
| T2 — M2 "mera case ka kya bana?" | conf 0.30 < 0.60 → **Needs Human Review** banner | 0.029 | 5.03 |
| T3 — 5-message protocol CSV | Visa 0.95, IELTS 0.95, Documents 0.75, Fees/Payment 0.90, Branch/Other 0.92 — 5/5 correct, none flagged | — | 24.58 (all 5) |
| Empty / whitespace | "Invalid input: Message is empty" → Front Desk | 0.016 | 0.03 |
| Emoji only "🙏🙏🙏" / symbols "?????" | "no readable words" → Front Desk | 0.015 / 0.015 | 0.01 / 0.01 |
| Gibberish "xkcdfgh qwrtzpl" | "random characters (gibberish)" → Front Desk | 0.016 | 0.01 |
| 1,920-character message | truncated + processed, Study 0.90 | 0.033 | 5.87 |

No case raised an exception and every app interaction finished well inside the 2 s requirement. After the live session, Table 6a will report mean task time, completion rate, mean Q1–Q3 and the issues found with the fixes made.

### 6.9 Response time
End-to-end latency over 203 messages (test + unseen) on a CPU laptop/server: p50 4.9 ms, p95 5.7 ms, max 8.2 ms (requirement 2000 ms); model load 29 ms. The batch tab processes 100 messages in about 0.5 s.

![Figure 7](figures/latency_histogram.png)
*Figure 7. Distribution of per-message latency (ms); all messages are far below the 2 s requirement.*

### 6.10 Behaviour on invalid input or an unsure model

| Input | Behaviour |
|---|---|
| Empty / whitespace | "Message is empty." — no prediction, routed to Front Desk, needs review |
| Emoji/number/symbol only ("🙏🙏🙏", "?????") | "No readable words" — same as above |
| Gibberish ("xkcdfgh qwrtzpl") | "Looks like random characters" — same as above |
| > 1000 characters | truncated with a warning, then processed (1,920-char test message → Study, 0.90, 5.9 ms) |
| Urdu script (no Latin letters, e.g. "مجھے کینیڈا کا ویزا چاہیے") | treated as "no readable words" — not classified, routed to Front Desk, needs review (Roman-Urdu only in this version) |
| Confidence < 0.60 (e.g. "mera case ka kya bana?") | yellow **Needs Human Review** banner with the reason; route shown as a suggestion |
| Malformed CSV / missing *message* column | clear error message in the batch tab |

### 6.11 Effect of model accuracy on the user's task
*Table 7. Outcome of the review flag (threshold 0.60).*

| | Test split | Unseen set |
|---|---|---|
| Auto-routed and correct | 92.6% | 66.7% |
| Sent to a human (flagged) | 7.4% | 29.6% |
| Silent misroutes (wrong, not flagged) | 0.0% | 3.7% |
| Errors caught by the flag | 100% | 75% |
| Accuracy of auto-routed messages | 100% | 94.7% |

On realistic (unseen) phrasing, two-thirds of messages need no human decision, about 30% need a quick check, and fewer than 4 in 100 would reach the wrong desk without warning — a wrong desk usually forwards the message, costing minutes rather than a lost student. Raising the threshold to 0.70 would raise auto-route accuracy to 98.5% but send 39% of messages to review (Figure 8); 0.60 is a reasonable balance.

![Figure 8](figures/threshold_tradeoff.png)
*Figure 8. Flag rate and accuracy of auto-routed messages versus the confidence threshold (validation and unseen sets).*

## 7. Deployment
The app is built with Streamlit [2] (app/streamlit_app.py) and loads the saved scikit-learn pipeline (models/intent_model.joblib, 1.2 MB) once with st.cache_resource — no retraining at start-up. It has three tabs: **Single message** (eight one-click samples covering all intents, a low-confidence and an invalid example; intent, confidence bar, routed-agent badge, review banner, profile cards, JSON preview and download), **Batch CSV** (upload, triage all rows, download CSV/JSON) and **About & limits**. The sidebar shows the model, benchmark metrics, latency and the routing legend, and a notice that predictions can be wrong. Hosting: Streamlit Community Cloud from the public GitHub repository (main file app/streamlit_app.py; only requirements.txt is installed). Fallback: Hugging Face Spaces or a local run with the recorded video.

![Figure 9](figures/app_live_autorouted.png)
*Figure 9. Live app — auto-routed Study inquiry ("mujhe UK mein masters karna hai, IELTS 6.5, CGPA 3.2 aur budget 20 lakh hai…"): confidence 96.7%, Study Admissions Agent, IELTS 6.5 / GPA 3.20 / UK / PKR 2,000,000, 34.9 ms.*

![Figure 10](figures/app_live_review_flag.png)
*Figure 10. Live app — ambiguous inquiry "mera case ka kya bana?": confidence 29.6% is below the 0.60 threshold, so the yellow Needs Human Review banner is shown (9.3 ms).*

## 8. Responsible AI
**Data bias and gaps:** synthetic data written by one team reflects its own phrasing; real students may write longer, angrier or Urdu-script messages, and some countries/programmes are over-represented (UK, Canada). **Who could be harmed:** a student whose visa or payment query is misrouted could get a late reply; staff might over-trust the tool. **Risk reduction:** human-review flag below 0.60, invalid input never guessed, clear "predictions can be wrong; not for visa, legal or financial decisions" notice, per-language results reported, no personal data stored by the app (records exist only in the browser session until downloaded), and usability testers gave informed consent. Future use with real chats requires anonymisation and the company's permission.

## 9. Limitations and future work
Template-based synthetic data makes the test split optimistic; the unseen set is small (108) and partly AI-assisted; the extractor's rules are hand-written and miss multi-word typos and context such as "refusal from France"; Branch/Other is a catch-all class with lower recall; no Urdu script or voice notes. Next steps: collect consented, anonymised real inquiries; classmates write more unseen messages; deploy the TF-IDF + embeddings soft-vote or fine-tune a small multilingual transformer; learn from staff corrections; add a confidence-aware second intent for multi-intent messages.

## 10. Contributions and AI-use statement
**Contributions.** Amina Asjad (team lead) — problem definition, proposal, intent and field design, labelling guide, dataset review, modelling, evaluation, app, report.

**AI-use statement (SOP-9.7).** Tool: Grok Bot (AI assistant), December 2026. Used for: drafting code skeletons (data generator, extractor regular expressions, training/evaluation scripts, Streamlit layout, tests), drafting synthetic message patterns and unseen messages, and a first draft of documentation structure. What the team did with the output: reviewed, ran and tested all code, checked labels and extraction rules, re-ran every experiment and verified every number, and wrote the analysis and conclusions in this report in our own words. Parts written without AI assistance: the D1 proposal, the problem definition, the choice of intents, desks and profile fields, and the acceptance criteria.

## References
[1] F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*, vol. 12, pp. 2825–2830, 2011.
[2] Streamlit Inc., "Streamlit documentation," 2026. [Online]. Available: https://docs.streamlit.io
[3] N. Reimers and I. Gurevych, "Sentence-BERT: Sentence embeddings using Siamese BERT-networks," in *Proc. EMNLP-IJCNLP*, Hong Kong, 2019, pp. 3982–3992.
[4] N. Reimers and I. Gurevych, "Making monolingual sentence embeddings multilingual using knowledge distillation," in *Proc. EMNLP*, 2020, pp. 4512–4525.
[5] J. Platt, "Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods," in *Advances in Large Margin Classifiers*, MIT Press, 1999, pp. 61–74.
[6] T. Joachims, "Text categorization with support vector machines: Learning with many relevant features," in *Proc. ECML*, 1998, pp. 137–142.
[7] C. D. Manning, P. Raghavan, and H. Schütze, *Introduction to Information Retrieval*. Cambridge, U.K.: Cambridge Univ. Press, 2008.
[8] J. Cohen, "A coefficient of agreement for nominal scales," *Educ. Psychol. Meas.*, vol. 20, no. 1, pp. 37–46, 1960.
[9] W. Wang *et al.*, "MiniLM: Deep self-attention distillation for task-agnostic compression of pre-trained transformers," in *Proc. NeurIPS*, 2020.
[10] M. Mitchell *et al.*, "Model cards for model reporting," in *Proc. FAT\**, 2019, pp. 220–229.
[11] W. McKinney, "Data structures for statistical computing in Python," in *Proc. 9th Python in Science Conf.*, 2010, pp. 56–61.
[12] J. D. Hunter, "Matplotlib: A 2D graphics environment," *Comput. Sci. Eng.*, vol. 9, no. 3, pp. 90–95, 2007.
[13] M. L. Waskom, "seaborn: Statistical data visualization," *J. Open Source Softw.*, vol. 6, no. 60, p. 3021, 2021.
[14] C. R. Harris *et al.*, "Array programming with NumPy," *Nature*, vol. 585, pp. 357–362, 2020.

## Appendix A. Reproducibility
Seed 42 for split, models and calibration; python -m src.train → python -m src.evaluate reproduces Tables 4–7; notebooks 01–03 run top to bottom; pytest -q runs 91 tests. Package versions: requirements.txt.

## Appendix B. Track B user guide
See D6a_user_guide.md (separate 1–2 page PDF).
