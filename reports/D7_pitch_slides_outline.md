# D7 — Pitch slides outline (5 minutes, max 10 slides)
Both members speak (SOP-13.2). ~30 s per slide. PDF version: D7_pitch_slides.pdf (generated from D7_pitch_slides.pptx).

| # | Title | Content | Speaker / time |
|---|---|---|---|
| 1 | Inquiry Triage Agent | Title, Track B (Product), team, Boston Career Consultants logo-free | A · 0:15 |
| 2 | The problem | Example message "mujhe UK mein masters karna hai, IELTS 6.5, budget 20 lakh"; staff read, decide, forward, re-type → slow replies, wrong hand-offs, double entry | A · 0:35 |
| 3 | Users & requirements | Front-desk staff; 4 acceptance criteria: test F1 ≥ 0.85, unseen F1 ≥ 0.80, extraction ≥ 80%, < 2 s, review flag < 0.60 | A · 0:30 |
| 4 | Data | 630 synthetic messages, 6 balanced intents, English/Roman Urdu/mixed, typos; 108-message unseen-template set; labelling guide; 10% re-label check; no personal data | B · 0:30 |
| 5 | Approach | Pipeline diagram: validate → Roman-Urdu normalisation → TF-IDF word+char n-grams → calibrated Linear SVM → threshold → route → regex extractor → JSON; Model 2 = multilingual MiniLM embeddings | B · 0:40 |
| 6 | Results vs baselines | Bar chart: majority 0.05, keyword router 0.86/0.82, deployed 0.98 test / 0.85 unseen, embeddings 0.94/0.82 | B · 0:35 |
| 7 | Extraction & speed | IELTS/GPA/country/budget ≥ 0.99 exact match on unseen; p95 latency 5 ms (limit 2000 ms) | A · 0:25 |
| 8 | Human in the loop | Review flag catches 75% of unseen errors; 67% auto-routed correctly, 30% to a human, 3.7% silent misroutes; threshold trade-off chart | A · 0:30 |
| 9 | Errors, responsible AI, user test | Error groups (another desk's keyword, short/out-of-domain, unseen phrasing); synthetic-data bias; notice "can be wrong"; usability results [fill] | B · 0:30 |
| 10 | Live demo & next steps | QR/link to app; next: real consented data, soft-vote model (0.91 unseen), Urdu script | B · 0:15 |
