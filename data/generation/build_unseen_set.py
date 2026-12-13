"""Unseen-template test set (data/unseen_test_set.csv).

These 108 messages were written one by one, NOT generated from the templates
in build_dataset.py. They deliberately use different vocabulary, sentence
structure, length and topics (e.g. 221(g), Graduate Route, OET, Europass,
Meezan transfer, franchise requests) so the score measures generalisation
rather than template memorisation. They are never used for training or tuning.

Columns: message, language_style, intent, ielts_band, gpa, country, budget
"""
from __future__ import annotations

import csv
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "unseen_test_set.csv"

# (style, intent, message, ielts, gpa, country, budget)
ROWS = [
# ---------------- Study ----------------
("english", "Study", "Assalam o Alaikum! I recently graduated in BS Computer Science from COMSATS with 3.45 CGPA and want to pursue a Masters in Artificial Intelligence. Which unis in Ireland would accept me?", "", "3.45", "Ireland", ""),
("roman_urdu", "Study", "bhai mera beta O levels kar raha hai, uske baad Australia mein undergrad ka kya process hota hai aur konsi universities affordable hain? hum 35 lakh tak kharch kar saktay hain", "", "", "Australia", "3500000 PKR"),
("english", "Study", "Hey! Thinking of switching career to data analytics. Do UK unis take students from a commerce background? Got 7.0 in IELTS last month.", "7.0", "", "UK", ""),
("roman_urdu", "Study", "kya Germany mein free education wali public universities mein MS ke liye apply ho sakta hai? cgpa 2.9 hai mera", "", "2.90", "Germany", ""),
("mixed", "Study", "Sir mera intermediate 81% hai, BS nursing karna chahti hun abroad, preferably Canada, guide karein konsi colleges hain", "", "81%", "Canada", ""),
("english", "Study", "Need help choosing between Monash and Melbourne for my masters in civil engg. My GPA is 3.6/4 and band 7.5.", "7.5", "3.60", "", ""),
("mixed", "Study", "MBA ke liye USA mein GMAT zaroori hai kya? Mera 5 saal ka experience hai bank mein, funds around $40,000.", "", "", "USA", "40000 USD"),
("english", "Study", "Please tell me about January intake options for MSc Supply Chain in Scotland.", "", "", "UK", ""),
("roman_urdu", "Study", "mai ne fsc pre-engineering 2024 mein ki, ab 2 saal gap hai, Turkey mein engineering mein admission milay ga?", "", "", "Turkey", ""),
("mixed", "Study", "Hi, looking for a cheap but good uni for BBA in Malaysia, total spend not more than 25 lac per year", "", "", "Malaysia", "2500000 PKR"),
("english", "Study", "My daughter has 3.8 CGPA in BS Biotech. Any fully funded PhD positions in Sweden or Finland?", "", "3.80", "Sweden", ""),
("mixed", "Study", "konsa course karun jo baad mein PR mein help kare? soch raha hun New Zealand, IELTS 6 each mila hai", "6.0", "", "New Zealand", ""),
("english", "Study", "Is it possible to get admission in a top-100 university with a 3.1 GPA? I'm open to any country.", "", "3.10", "", ""),
("mixed", "Study", "aoa. engineering ke baad masters in renewable energy karna hai netherlands mein, budget approx 20k euros", "", "", "Netherlands", "20000 EUR"),
("mixed", "Study", "Sir, kya aap medical (MBBS) ke liye China ya Kyrgyzstan mein admission karwate hain?", "", "", "China", ""),
("english", "Study", "I want to compare tuition and ranking of universities in Canada for software engineering undergrad, A level grades AAB", "", "", "Canada", ""),
("roman_urdu", "Study", "humain apni bachi ko england bhejna hai law parhne, kitne options hain aur scholarship ka kya scene hai", "", "", "UK", ""),
("english", "Study", "Finished my bachelor's in Pharmacy with 72 percent marks, now exploring MS Pharmacology in USA. Could you shortlist programs within 30 lakh rupees?", "", "72%", "USA", "3000000 PKR"),
# ---------------- Visa ----------------
("english", "Visa", "My offer from Coventry is unconditional now. What happens next for the visa application and how much funds to show?", "", "", "", ""),
("mixed", "Visa", "Canada ka study permit refuse ho gaya, letter mein likha hai 'not satisfied you will leave Canada'. Ab kya karein?", "", "", "Canada", ""),
("english", "Visa", "Do you assist with the UK Graduate Route visa after my degree finishes?", "", "", "UK", ""),
("roman_urdu", "Visa", "embassy walon ne interview call kiya hai Germany ka, kya poochte hain usually?", "", "", "Germany", ""),
("roman_urdu", "Visa", "Mere husband Australia mein parh rahe hain, mujhe dependent ke tor par jana hai, kitna time lagta hai?", "", "", "Australia", ""),
("english", "Visa", "Applied for my US F1 visa, got 221(g) administrative processing. Any idea how long it takes?", "", "", "USA", ""),
("roman_urdu", "Visa", "visa application mein sponsor mere chacha hain, chalega ya parents hone chahiye?", "", "", "", ""),
("english", "Visa", "How many months of bank statement history does the Irish embassy require?", "", "", "Ireland", ""),
("roman_urdu", "Visa", "passport submit kiye 3 hafte ho gaye, tracking pe kuch update nahi aa raha", "", "", "", ""),
("english", "Visa", "Is a police character certificate needed for the New Zealand student visa?", "", "", "New Zealand", ""),
("roman_urdu", "Visa", "UK ka visa kitne din mein aata hai priority service ke sath?", "", "", "UK", ""),
("english", "Visa", "Got refused twice for Schengen. Will it affect my chances for a Canadian study permit?", "", "", "Canada", ""),
("roman_urdu", "Visa", "visa officer ne funds ka source poocha hai, land sale ka paisa show kar sakte hain?", "", "", "", ""),
("mixed", "Visa", "Biometrics VFS Islamabad mein hongi ya Lahore mein bhi option hai?", "", "", "", ""),
("english", "Visa", "Can my parents visit me on a visitor visa while I study in Australia?", "", "", "Australia", ""),
("mixed", "Visa", "agar visa late aya to university deferral de degi? classes 15 sept se hain", "", "", "", ""),
("mixed", "Visa", "Sir mera CAS shield ho gaya, visa apply karne ka slot kab mil sakta hai?", "", "", "", ""),
("mixed", "Visa", "Is the immigration health surcharge part of the UK visa fee or separate? I have 15 lakh saved for living costs", "", "", "UK", "1500000 PKR"),
# ---------------- IELTS ----------------
("english", "IELTS", "What's the difference between IELTS on computer and paper based? Which one gives results faster?", "", "", "", ""),
("roman_urdu", "IELTS", "mera reading module 5 pe atka hua hai, koi trick ya class hai jo help kare?", "", "", "", ""),
("english", "IELTS", "Can I use my PTE 65 for UK universities or should I go for IELTS?", "", "", "UK", ""),
("mixed", "IELTS", "Ielts dobara dena hai kyunke writing mein 5.5 aya hai baqi sab 6.5, overall 6", "6.0", "", "", ""),
("english", "IELTS", "Do you have evening classes for English test prep? I work till 5.", "", "", "", ""),
("mixed", "IELTS", "OET ya IELTS, nurses ke liye Australia mein kya better hai?", "", "", "Australia", ""),
("mixed", "IELTS", "british council aur IDP mein se kahan test book karun? date jaldi chahiye", "", "", "", ""),
("english", "IELTS", "I scored band 6.5 but my university in Canada wants 7 overall. Can you train me for a quick improvement?", "6.5", "", "Canada", ""),
("roman_urdu", "IELTS", "mock test ki fee kitni hai aur result same day milta hai?", "", "", "", ""),
("english", "IELTS", "Is Oxford Test of English accepted instead of IELTS in UK?", "", "", "UK", ""),
("roman_urdu", "IELTS", "speaking examiner se dar lagta hai, practice sessions with native speakers hotay hain aapke yahan?", "", "", "", ""),
("english", "IELTS", "My IELTS result expired (more than 2 years old). Do I have to retake it for Germany?", "", "", "Germany", ""),
("mixed", "IELTS", "listening 8 reading 7 writing 6 speaking 6.5 - overall kitna banega?", "", "", "", ""),
("english", "IELTS", "Hi, I need a 1-month IELTS crash course in Rawalpindi, weekday mornings", "", "", "", ""),
("mixed", "IELTS", "duolingo test ghar baithe de sakte hain? kya USA ki universities accept karti hain", "", "", "USA", ""),
("roman_urdu", "IELTS", "ielts ki registration ki last date kya hai January wale test ki?", "", "", "", ""),
("english", "IELTS", "Need IELTS Life Skills A1 for my spouse visa - do you teach that?", "", "", "", ""),
("english", "IELTS", "Got 7.5 overall in IELTS academic, is that enough to skip the pre-sessional English course?", "7.5", "", "", ""),
# ---------------- Documents ----------------
("english", "Documents", "Please check if my SOP is fine, I've attached it. Applying for MS Finance.", "", "", "", ""),
("mixed", "Documents", "HEC attestation online hoti hai ab ya physically jana parta hai?", "", "", "", ""),
("english", "Documents", "My transcripts have a different name spelling than my passport, will that be an issue?", "", "", "", ""),
("roman_urdu", "Documents", "LOR do chahiye ya teen? aur kya professor ki official email se bhejna zaroori hai?", "", "", "", ""),
("roman_urdu", "Documents", "degree abhi university ne issue nahi ki, sirf provisional certificate hai, chalega?", "", "", "", ""),
("english", "Documents", "Can you help me with an updated CV in Europass format for Germany?", "", "", "Germany", ""),
("roman_urdu", "Documents", "documents scan karke kis email pe bhejun? sab ready hain", "", "", "", ""),
("english", "Documents", "Do I need to notarize my bank documents, or only attest my educational documents from IBCC?", "", "", "", ""),
("roman_urdu", "Documents", "Mera matric ka result card gum ho gaya hai, board se duplicate banwana parega?", "", "", "", ""),
("english", "Documents", "Need a motivation letter for an Italy university application, can your team proofread it?", "", "", "Italy", ""),
("mixed", "Documents", "Sir personal statement mein kitne words hone chahiye UCAS ke liye?", "", "", "", ""),
("english", "Documents", "I have 3.2 CGPA, should I mention that in my statement of purpose or leave it?", "", "3.20", "", ""),
("mixed", "Documents", "Experience certificate pe company ki stamp nahi hai, re-issue karwana hoga?", "", "", "", ""),
("english", "Documents", "Which documents should be translated into English for the Hungarian scholarship portal?", "", "", "Hungary", ""),
("mixed", "Documents", "portfolio bhi upload karna hai architecture ke liye, format kya hona chahiye?", "", "", "", ""),
("english", "Documents", "My IBCC equivalence certificate came, do I send the original or a copy for the file?", "", "", "", ""),
("roman_urdu", "Documents", "transcript pe 78% likha hai aur degree pe division, koi masla to nahi hoga uni ko?", "", "78%", "", ""),
("english", "Documents", "Can my recommendation letter be from my FYP supervisor instead of the HOD?", "", "", "", ""),
# ---------------- Fees/Payment ----------------
("english", "Fees/Payment", "How much does Boston charge for the complete UK file, including visa processing?", "", "", "UK", ""),
("mixed", "Fees/Payment", "Maine aapke Meezan account mein 40,000 transfer kiye hain, kindly verify kar dein", "", "", "", ""),
("english", "Fees/Payment", "Is there any early-bird discount on your counselling package this month?", "", "", "", ""),
("roman_urdu", "Fees/Payment", "pehli qist de di thi, doosri kab tak deni hai?", "", "", "", ""),
("english", "Fees/Payment", "University asked for a deposit of £3,000 to issue CAS. How do I send money from Pakistan?", "", "", "", ""),
("roman_urdu", "Fees/Payment", "Mujhe paise wapas chahiye, admission cancel ho gaya hai", "", "", "", ""),
("english", "Fees/Payment", "Can I pay by credit card online or only bank deposit?", "", "", "", ""),
("english", "Fees/Payment", "Your receipt says 25,000 but I paid 30,000, please correct it.", "", "", "", ""),
("mixed", "Fees/Payment", "fees ka breakdown bhej dein: counselling, application, visa - sab alag alag", "", "", "", ""),
("roman_urdu", "Fees/Payment", "kya scholarship milne pe aapki fees kam ho jaati hai?", "", "", "", ""),
("english", "Fees/Payment", "Does the service fee cover application charges for 5 universities or is it per university?", "", "", "", ""),
("mixed", "Fees/Payment", "Easypaisa account se 15000 bhej diye hain, TID 7812xxxx", "", "", "", ""),
("roman_urdu", "Fees/Payment", "payment ki slip kahan upload karun portal par?", "", "", "", ""),
("english", "Fees/Payment", "I need a refund of the IELTS course fee because I'm moving to Karachi.", "", "", "", ""),
("mixed", "Fees/Payment", "Sir abhi sirf 50 hazar de sakta hun baaki next month, theek hai?", "", "", "", ""),
("english", "Fees/Payment", "Are your fees in PKR or dollars? My cousin abroad wants to pay.", "", "", "", ""),
("mixed", "Fees/Payment", "tution fee ka voucher university ne bheja hai, kya aap log pay karwa dete ho?", "", "", "", ""),
("mixed", "Fees/Payment", "Overcharged hun shayad, 2 dafa deduction hua card se, check kar dein", "", "", "", ""),
# ---------------- Branch/Other ----------------
("english", "Branch/Other", "Is your Gulberg office open on public holidays?", "", "", "", ""),
("mixed", "Branch/Other", "DHA wali branch shift ho gayi hai kya? purane address pe koi nahi tha", "", "", "", ""),
("english", "Branch/Other", "Kindly share the contact of the Peshawar branch manager.", "", "", "", ""),
("mixed", "Branch/Other", "Hello, kal walk-in ho sakti hai ya appointment leni paregi?", "", "", "", ""),
("roman_urdu", "Branch/Other", "Mujhe aapke staff ki taraf se rude jawab mila, kisko complain karun?", "", "", "", ""),
("english", "Branch/Other", "Do you organise university fairs? When is the next one in Islamabad?", "", "", "", ""),
("roman_urdu", "Branch/Other", "shukriya bhai, aap logon ki wajah se meri admission ho gayi", "", "", "", ""),
("english", "Branch/Other", "Are there any vacancies for counsellors at your company?", "", "", "", ""),
("mixed", "Branch/Other", "mera number change ho gaya hai, naya 0333-5550192 save kar lein", "", "", "", ""),
("english", "Branch/Other", "Where exactly is the Faisalabad office? Google maps pin please.", "", "", "", ""),
("english", "Branch/Other", "Can I talk to someone in Urdu on the phone? Typing is difficult for me.", "", "", "", ""),
("roman_urdu", "Branch/Other", "aaj office band kyun hai? 2 ghante se bahar khara hun", "", "", "", ""),
("english", "Branch/Other", "Hi", "", "", "", ""),
("english", "Branch/Other", "Do you also help with Hajj/Umrah or tourism packages?", "", "", "", ""),
("roman_urdu", "Branch/Other", "kya aapke yahan franchise mil sakti hai Sialkot ke liye?", "", "", "", ""),
("english", "Branch/Other", "Wrong message sorry 🙏", "", "", "", ""),
("mixed", "Branch/Other", "Instagram par DM kiya tha, reply nahi aya, koi aur number hai?", "", "", "", ""),
("english", "Branch/Other", "Do you have a female counsellor available on Saturday at the Lahore branch?", "", "", "", ""),
]


def main() -> None:
    cols = ["id", "message", "language_style", "intent", "ielts_band", "gpa", "country", "budget"]
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i, (style, intent, msg, ie, gp, co, bu) in enumerate(ROWS, 1):
            w.writerow([f"UNS-{i:03d}", msg, style, intent, ie, gp, co, bu])
    print(f"wrote {len(ROWS)} rows -> {OUT}")


if __name__ == "__main__":
    main()
