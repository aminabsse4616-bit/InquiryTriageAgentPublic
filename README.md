# 🎓 Inquiry Triage Agent
**Roman-Urdu/English Inquiry Classification and Profile Extraction for a Study-Abroad Consultancy**
CS-451 Artificial Intelligence · Final Semester Project · **Track B (Product)** · IIUI, Department of Software Engineering

> **Live demo:** https://aminabsse4616-bit-inquirytriageagentpub-appstreamlit-app-nlszvq.streamlit.app/  ·  **Demo video (D9):** T07_D9_Demo_Video.mp4 (included in the Google Classroom submission package)  ·  **Report / slides:** [reports/](reports/)

| | |
|---|---|
| **Team** | Amina Asjad (4616-FOC/BSSE/F23) — team lead |
| **Instructor** | Dr. Ahmad Mustafa |
| **User** | Front-desk staff and counsellors at Boston Career Consultants |

---

## 1. Problem
Students message the consultancy on WhatsApp/Instagram in English, Roman Urdu or a mix ("mujhe UK mein masters karna hai, IELTS 6.5, budget 20 lakh"). Staff read every message, decide whether it is a study, visa, IELTS, documents, fees or general query, forward it, and re-type the IELTS band, GPA, country and budget into a record. This is slow, error-prone and repetitive.

**The agent** *perceives* a message, *decides* the intent and route, *acts* by extracting a structured student profile (JSON), and *asks a human* when it is unsure (confidence < 0.60).

## 2. Requirements and results (acceptance criteria from the proposal)
All numbers below are produced by python -m src.evaluate and stored in [reports/evaluation_summary.json](reports/evaluation_summary.json).

| Requirement | Target | Result | Met |
|---|---|---|---|
| Intent macro-F1, held-out test split (n=95) | ≥ 0.85 | **0.979** | ✅ |
| Intent macro-F1, unseen-template set (n=108) | ≥ 0.80 | **0.849** | ✅ |
| Profile extraction, field-level exact match (unseen set; IELTS / GPA / country / budget) | ≥ 0.80 each | **1.00 / 1.00 / 1.00 / 0.99** (0.833 on the 6 messages that state a budget) | ✅ |
| Response time per message | < 2 s | **p50 4.9 ms, p95 5.7 ms, max 8.2 ms** | ✅ |
| Low-confidence messages flagged for review | conf < 0.60 | flags 30% of unseen messages; catches 75% of unseen errors (100% on test) | ✅ |

### Model comparison (macro-F1)
| Model | Train | Validation | Test | Unseen |
|---|---|---|---|---|
| Majority class (baseline) | 0.048 | 0.046 | 0.048 | 0.048 |
| Keyword-rule router (baseline, imitates manual triage) | 0.857 | 0.903 | 0.860 | 0.824 |
| TF-IDF word+char n-grams + Logistic Regression | 1.000 | 0.968 | 0.968 | 0.841 |
| **TF-IDF word+char n-grams + calibrated Linear SVM (deployed)** | 1.000 | **0.989** | **0.979** | **0.849** |
| Multilingual MiniLM sentence embeddings + Logistic Regression | 1.000 | 0.969 | 0.934 | 0.824 |
| TF-IDF + embeddings soft-vote (exploratory, not used for selection) | 1.000 | 0.979 | 0.978 | 0.907 |

Model selection used **validation macro-F1 only**; the test split and unseen set were scored once at the end. The deployed model is also the lightest (no PyTorch needed on Streamlit Cloud, ~30 ms load time).

![Model comparison](reports/figures/model_comparison.png)

## 3. Architecture
~~~
message ─► validate (empty / gibberish / emoji-only / >1000 chars / Urdu script)
        ─► normalise (lower-case, emoji strip, Roman-Urdu variant lexicon: mujhy→mujhe, lac→lakh …)
        ─► TF-IDF [word 1-2 grams ∪ char_wb 3-5 grams] ─► calibrated Linear SVM ─► intent + probabilities
        ─► confidence < 0.60 ? needs_human_review
        ─► routing table ─► routed agent
        ─► regex/rule extractor ─► ielts_band, gpa, destination_country, budget
        ─► JSON record (+ latency_ms)
~~~

### Routing table (resolves the proposal's 6 intents vs 4 agents)
| Intent | Routed agent |
|---|---|
| Study | Study Admissions Agent |
| Visa | Visa Counsellor Agent |
| IELTS | IELTS Prep Agent |
| Documents | Documentation Agent |
| Fees/Payment | Finance / Fee Desk |
| Branch/Other | Front Desk / General Support |

Invalid input is never guessed: it is routed to the front desk with needs_human_review = true.

## 4. Repository structure
~~~
├── app/streamlit_app.py        Streamlit app (single message, batch CSV, about/limits)
├── streamlit_app.py            root shim for Streamlit Cloud
├── src/
│   ├── config.py               seed 42, labels, threshold 0.60, paths, routing map
│   ├── preprocess.py           cleaning + Roman-Urdu spelling normalisation
│   ├── extractor.py            IELTS / GPA / country / budget rules
│   ├── baselines.py            majority class + keyword router
│   ├── routing.py              intent → agent
│   ├── data_utils.py           loading + stratified 70/15/15 split
│   ├── features.py             model builders (TF-IDF, SVM, embeddings)
│   ├── train.py                tuning on validation, saves models/
│   ├── evaluate.py             single-pass test + unseen evaluation, figures, error analysis
│   ├── relabel_audit.py        10% re-label agreement + Cohen's kappa
│   └── pipeline.py             InquiryTriageAgent (end-to-end)
├── data/                       datasets, labelling guide, data README, generation scripts
├── models/                     intent_model.joblib, model_metadata.json, embedding head + cache
├── notebooks/                  01 EDA · 02 baselines & modelling · 03 final evaluation & errors
├── reports/                    report draft, user guide, slides, figures, evaluation JSON, logs
└── tests/                      pytest suite (91 tests incl. headless app test)
~~~

## 5. Setup and run (anyone can reproduce)
Python 3.11+ (developed on 3.13).
~~~bash
git clone https://github.com/aminabsse4616-bit/InquiryTriageAgentPublic.git && cd inquiry-triage-agent
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py                        # opens http://localhost:8501
~~~
The trained model is already in models/, so the app starts without retraining (SOP-7.12).

**Reproduce training, evaluation, notebooks and tests**
~~~bash
pip install -r requirements-dev.txt     # adds pytest, jupyter, sentence-transformers (install CPU torch first)
python data/generation/build_dataset.py # optional: regenerate the dataset (deterministic)
python -m src.train                     # split, baselines, tuning on validation, saves models/
python -m src.evaluate                  # final test + unseen evaluation → reports/
python -m src.relabel_audit             # label-consistency check
pytest -q                               # 91 tests
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
~~~
Without PyTorch, Model 2 is evaluated from the cached embeddings in models/embeddings_cache.npz (encoder outputs only).

**Use from Python**
~~~python
from src.pipeline import InquiryTriageAgent
InquiryTriageAgent().triage("mujhe UK mein masters karna hai, IELTS 6.5, budget 20 lakh")
~~~

## 6. Deploy on Streamlit Community Cloud
1. Push this repository to GitHub (public, instructor added).
2. On share.streamlit.io → **New app** → pick the repo/branch, main file **app/streamlit_app.py** (or streamlit_app.py), Python 3.11+.
3. Deploy. Only requirements.txt is installed (no PyTorch). Fallback: Hugging Face Spaces (Streamlit SDK) with the same files, or a local run plus the recorded demo video (SOP-13.4/13.5).

## 7. Model summary (SOP-9.5)
* **Intended use:** assist front-desk staff to route and pre-fill inquiry records. A human stays in control: flagged messages must be checked, and the tool does not answer students or make visa, legal or financial decisions.
* **Training data:** 441 synthetic messages (train split) from a 630-message, 6-class balanced dataset in English / Roman Urdu / mixed; no real customer data.
* **Metrics:** see Section 2; per-class and per-language results in notebook 03.
* **Known limits:** trained on template-based synthetic data, so test scores (0.98) are optimistic; the unseen set (0.85) is the realistic estimate. Weakest on short generic Branch/Other messages and on messages that contain another desk's keyword ("refund of the IELTS course fee"). No Urdu script, voice notes or images. The extractor ignores cities and fee amounts by design and may miss heavy typos (e.g. "Untied States").
* **Seeds:** SEED = 42 everywhere (split, models, calibration CV).

## 8. Responsible AI
Synthetic data only (no personal data). Errors could delay a student's visa or payment query, so low-confidence and invalid messages go to a human, the app shows a clear notice that predictions can be wrong, and per-language results are reported (English 0.86, mixed 0.83, Roman Urdu 0.85 macro-F1 on the unseen set). Usability testers give informed consent and no personal data is stored (see reports/usability_test_protocol.md).

## 9. AI-use statement (SOP-9.7)
**Tool:** Grok Bot (AI assistant). **Used for:** drafting code skeletons (pipeline, extractor regexes, Streamlit layout, tests), drafting message patterns for the synthetic dataset and the unseen set, and a first draft of the documentation. **What the team did:** reviewed and ran all code, checked labels, re-ran every experiment, and wrote the analysis and conclusions in the report in their own words. **Without AI:** problem definition, proposal, intent and field design, labelling decisions, usability test and final analysis. Every member can explain every file in the viva (SOP-9.8).

## 10. Limitations and future work
Collect consented, anonymised real inquiries; have classmates write additional unseen messages; fine-tune a small multilingual transformer or deploy the TF-IDF + embeddings soft-vote (0.907 unseen in exploratory analysis); add Urdu-script support; a feedback loop where staff corrections become new training data.

## References
See reports/D6_final_report_draft.md (IEEE style). Key libraries: scikit-learn [1], Streamlit [2], Sentence-Transformers [3].

[1] F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *JMLR*, vol. 12, pp. 2825–2830, 2011.
[2] Streamlit Inc., "Streamlit documentation," 2026. [Online]. Available: https://docs.streamlit.io
[3] N. Reimers and I. Gurevych, "Sentence-BERT: Sentence embeddings using Siamese BERT-networks," in *Proc. EMNLP-IJCNLP*, 2019, pp. 3982–3992.

## License
Code: MIT (see LICENSE). Data: CC BY 4.0 (see data/README.md).
