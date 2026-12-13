# Week 16 — demo script and viva preparation
19 minutes per team: pitch 5 · live demo 5 · viva 5 · changeover 2. Keep a local copy running (streamlit run app/streamlit_app.py) and the demo video ready (SOP-13.4, 13.5).

## 1. Five-minute demo script

| Time | Action | Say |
|---|---|---|
| 0:00 | Open the app; point at sidebar | "Front-desk tool. Sidebar shows the model, test macro-F1 0.98, unseen 0.85, p95 latency 5 ms, and the routing legend." |
| 0:30 | Click **🎓 Study** sample → Triage | "Roman-Urdu message → Study, routed to Study Admissions Agent, high confidence. Profile: IELTS 6.5, CGPA 3.20, UK, PKR 2,000,000. Latency a few ms." |
| 1:30 | Open JSON, click Download | "This record can go straight into the CRM." |
| 2:00 | Click **💳 Fees/Payment** sample | "25,000 is a payment, so the budget field stays empty — the extractor uses context." |
| 2:30 | Click **❓ Ambiguous** sample | "Confidence under 60% → yellow Needs Human Review banner; a human stays in control." |
| 3:00 | Click **⚠️ Invalid** sample, then empty input | "Emoji-only or empty input is never guessed; it goes to the front desk." |
| 3:30 | Batch tab: upload reports/usability_test_protocol CSV | "Batch triage, review count, download CSV/JSON." |
| 4:15 | Evaluator's input | Type it, explain intent, confidence and any flag honestly. If wrong: "This is the kind of error in our error analysis — another desk's keyword / short message; that's why the review flag exists." |

## 2. Likely evaluator inputs (try them beforehand)

* "Assalam o alaikum, Australia mein nursing karni hai, 6.5 bands, 3.4 cgpa, 40 lakh budget" → Study, full profile
* "visa ka kya bana? 2 mahine ho gaye" → Visa
* "PTE ya IELTS?" → IELTS
* "degree attest karwani hai MOFA se" → Documents
* "refund kab milega" → Fees/Payment
* "aap ka office kahan hai" → Branch/Other
* "Hi" / "ok" / "???" / long paragraph / Urdu script / "asdfgh" → flagged or invalid
* Mixed: "IELTS class ki fee jama karwani hai" → Fees/Payment (payment action rule)

## 3. Viva cheat sheet
**Why macro-F1?** Every intent matters equally; it does not hide a weak class behind strong ones (classes are balanced, so it is close to accuracy).
**How do you avoid leakage?** Split raw messages first (stratified 70/15/15, seed 42); TF-IDF, scaler and classifier are fitted on train only inside a scikit-learn Pipeline; C chosen on validation; test and unseen used once in src/evaluate.py.
**Why is test 0.98 but unseen 0.85?** Test messages share templates with training (optimistic); unseen messages were written separately with new vocabulary, so 0.85 is the realistic estimate.
**Overfitting?** Train 1.00 vs val 0.989 — small gap; real gap shows on unseen data. Regularisation (C), char n-grams and calibration reduce it.
**Why char n-grams?** Roman Urdu has no standard spelling (chahiye/chahye/chaiye); 3–5 character grams share features across variants.
**Why calibrated SVM?** LinearSVC gives scores, not probabilities; 5-fold sigmoid (Platt) calibration gives probabilities for the 0.60 threshold.
**Why not deploy the transformer?** Lower validation F1 (0.969 vs 0.989), needs PyTorch (~hundreds of MB) on Streamlit Cloud; TF-IDF answers in 5 ms. We still report it as Model 2.
**What's the soft-vote 0.907?** Averaging TF-IDF and embedding probabilities; found after looking at unseen data, so not used for selection — future work.
**How was 0.60 chosen?** From the proposal; the threshold sweep shows 0.60 balances review load (30%) and auto-route accuracy (94.7%) on unseen data.
**Effect on the user's task?** Unseen: 67% auto-routed correctly, 30% to a human, 3.7% silent misroutes; flag catches 75% of errors.
**How does the extractor tell IELTS from GPA?** Keywords (ielts/band vs cgpa/gpa/cg), valid ranges (half-bands 1–9 vs ≤ 4/5 or "x/4"), "overall" priority, target words ignored ("7 chahiye").
**Budget vs fee amount?** Needs a budget cue (budget, afford, tak, within) or lakh/crore outside payment words (paid, refund, jama, transfer).
**Biggest weakness?** Synthetic data and cue-word reliance (e.g. "refund of the IELTS course fee" → IELTS).
**Responsible AI?** No personal data; notice that outputs can be wrong; human review; per-language results; consent for testers.
**Reproducibility?** SEED = 42; README commands; notebooks run top to bottom; 90 pytest tests; saved model loaded by the app.
**Own component question:** be ready to open the file you own (e.g. src/extractor.py or app/streamlit_app.py) and explain a function line by line.
