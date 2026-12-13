# Inquiry Triage Agent — User Guide (front desk)
*Boston Career Consultants · version 1.0 · for first-time users*

## What the tool does
Paste a student's WhatsApp/Instagram message (English, Roman Urdu or mixed). In under a second the tool tells you:

1. **Intent** – what the student wants (Study, Visa, IELTS, Documents, Fees/Payment, Branch/Other)
2. **Routed to** – which desk should handle it
3. **Confidence** – how sure the model is (0–100%)
4. **Student profile** – IELTS band, GPA/percentage, destination country, budget
5. **JSON record** – the same information in a format other software can read

## Open the app
Open **https://aminabsse4616-bit-inquirytriageagentpub-appstreamlit-app-nlszvq.streamlit.app/** in Chrome/Edge (desktop or phone). No login is needed. If the link is down, a teammate can run it locally: streamlit run app/streamlit_app.py.

## Triage one message (≈ 20 seconds)

1. Open the **✉️ Single message** tab.
2. Paste the message into *Incoming message* — or click a sample button to try it.
3. Click **🔎 Triage message**.
4. Read the coloured banner:
   * 🟢 **Auto-routed** – forward the message to the desk shown in the badge.
   * 🟡 **Needs Human Review** – the model is unsure (confidence below 60%). Read the message yourself, then forward it. The badge is only a suggestion.
   * 🔴 **Invalid input** – the message was empty, only emojis/numbers, or random letters. Read it yourself or ask the student to rephrase.
5. Check the **profile cards**. A dash (—) means the student did not mention that detail.
6. Click **⬇️ Download JSON** to save the record, or copy the details into the CRM.

## Triage many messages

1. Open **📂 Batch CSV**. Click *Download CSV template* if needed.
2. Prepare a CSV with a column named **message** (an **id** column is optional).
3. Upload it. You will see how many messages need review, a table of results and a chart of desks.
4. Download the results as CSV or JSON.

## Routing legend

| Intent | Desk |
|---|---|
| Study | Study Admissions Agent |
| Visa | Visa Counsellor Agent |
| IELTS | IELTS Prep Agent |
| Documents | Documentation Agent |
| Fees/Payment | Finance / Fee Desk |
| Branch/Other | Front Desk / General Support |

## Good to know

* Typical accuracy on new phrasing is about 85%; that is why uncertain messages are flagged. **Always check yellow banners.**
* Budgets are converted to a number with currency, e.g. "20 lakh" → PKR 2,000,000. Amounts the student *paid* are not treated as a budget.
* Only the *achieved* IELTS band is extracted ("7 bands chahiye" is a target and is ignored).
* Urdu script, voice notes and images are not supported — type or paste Roman Urdu/English text.
* The tool does not reply to students and must not be used for visa, legal or financial decisions.
* Privacy: the app does not store messages. Do not upload files with CNIC numbers or other personal data you do not need.

## Troubleshooting

| Problem | Fix |
|---|---|
| Page does not load | Refresh; Streamlit Cloud apps "wake up" in ~30 s after being idle |
| "CSV must contain a column named 'message'" | Rename your text column to *message* |
| Wrong desk suggested | Forward manually and tell the project team (the example helps improve the model) |
