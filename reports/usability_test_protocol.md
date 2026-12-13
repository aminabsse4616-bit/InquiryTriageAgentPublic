# Usability test protocol (Track B, ≥ 3 outside people; planned 5)
Time per participant: about 12–15 minutes. Run on the deployed app link. Testers must be outside the team (SOP-8.2, Track B). Record results in the table at the end and in report Section 6.8.

## 1. Consent (read aloud; tick before starting)
"Thank you for helping. We are testing a student-project web app that sorts study-abroad inquiries. We are testing the app, not you. The session takes about 15 minutes. We will record only the time you take, whether you finish each task and your answers to three questions. We will not record your name, phone number or any personal data; you will be called P1, P2, … . You can stop at any time without giving a reason. Do you agree to take part?"
☐ Verbal consent given  Participant code: ____  Date: ____  Role (e.g. student, office staff): ____

## 2. Baseline (manual) — optional but recommended (1 min)
Show message M1 printed on paper and ask the participant to write down the desk (Study/Visa/IELTS/Documents/Fees/Branch) and the IELTS band, GPA, country and budget. Time it. This is the "manual" time to compare with Task 1.

## 3. Tasks (do not help unless the participant is stuck for 60 s; note any help)

| Task | Instruction to participant | Success criterion |
|---|---|---|
| T1 | "Paste this message into the app and tell me which desk should handle it and the student's IELTS band and budget." M1: *mujhe Canada mein MS karna hai, IELTS 7, CGPA 3.1, budget 35 lakh* | States Study Admissions Agent, 7.0, PKR 3,500,000 |
| T2 | "Try this message and tell me whether you would forward it automatically." M2: *mera case ka kya bana?* | Notices the yellow **Needs Human Review** banner and says a human should check |
| T3 | "Upload this CSV file and download the results." (file: 5 messages, provided) | Results CSV or JSON downloaded |

## 4. Feedback questions (1 = strongly disagree … 5 = strongly agree)

1. The app was easy to use without help.
2. I understood when I could trust the result and when to check it myself.
3. I would use this tool at a front desk.
Plus: "What one thing would you change?" (free text)

## 5. Recording sheet

| Code | Manual time (s) | T1 time (s) | T1 ok | T2 time (s) | T2 ok | T3 time (s) | T3 ok | Help needed | Q1 | Q2 | Q3 | Comment / issue found |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P1 | | | | | | | | | | | | |
| P2 | | | | | | | | | | | | |
| P3 | | | | | | | | | | | | |
| P4 | | | | | | | | | | | | |
| P5 | | | | | | | | | | | | |

## 6. After the sessions

* Compute mean task time, completion rate and mean Q1–Q3; list issues found and what you changed (Track B requirement: "record the issues found").
* Keep only the anonymised sheet; do not store names or contact details.

### CSV for Task 3 (save as usability_batch.csv)
~~~
id,message
u1,Mera UK ka visa refuse ho gaya hai kya appeal ho sakti hai?
u2,IELTS ki classes Saturday ko hoti hain?
u3,SOP review karwani hai deadline Friday hai
u4,maine 30000 jazzcash kar diye receipt bhej dein
u5,Islamabad office ka address kya hai?
~~~
