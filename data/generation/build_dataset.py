"""Synthetic dataset builder for the Inquiry Triage Agent.

Creates data/inquiries_dataset.csv (main labelled set, 6 intents x ~105).
Every message is synthetic: names, numbers and amounts are fake. Gold entity
labels are produced together with the text so they are exact by construction,
then spot-checked manually (see data/README.md).

Run:  python data/generation/build_dataset.py
"""
from __future__ import annotations

import csv
import random
import re
from pathlib import Path

SEED = 42
PER_CLASS = 105
MAX_CORE_REPEATS = 2  # same slot-filled text may appear at most twice (different greeting/noise)
OUT = Path(__file__).resolve().parents[1] / "inquiries_dataset.csv"

# --------------------------------------------------------------------------
# Slot vocabularies
# --------------------------------------------------------------------------
COUNTRIES = {
    "UK": ["UK", "uk", "U.K", "England", "britain", "United Kingdom", "Englnd"],
    "USA": ["USA", "US", "america", "amreeka", "United States", "the states", "usa"],
    "Canada": ["Canada", "canada", "kanada", "cnada", "CANADA"],
    "Australia": ["Australia", "australia", "aus", "Austrlia", "australiya"],
    "Germany": ["Germany", "germany", "germani", "jarmany", "Deutschland"],
    "Ireland": ["Ireland", "ireland", "ierland", "Dublin Ireland"],
    "New Zealand": ["New Zealand", "NZ", "new zealand"],
    "Malaysia": ["Malaysia", "malaysia", "malaisia"],
    "Turkey": ["Turkey", "turkey", "turkiye"],
    "Italy": ["Italy", "italy", "itly"],
    "France": ["France", "france"],
    "Sweden": ["Sweden", "sweden"],
    "Hungary": ["Hungary", "hungary"],
    "Cyprus": ["Cyprus", "cyprus", "north cyprus"],
    "Netherlands": ["Netherlands", "holland", "the Netherlands"],
    "China": ["China", "china", "cheen"],
    "Finland": ["Finland", "finland"],
    "South Korea": ["South Korea", "korea"],
}
COUNTRY_WEIGHTS = {"UK": 6, "Canada": 5, "Australia": 4, "USA": 4, "Germany": 3, "Ireland": 2}

PROGRAMS = ["MS Data Science", "masters in CS", "BBA", "MBA", "MSc Computer Science", "nursing",
            "mechanical engineering", "bachelors in software engineering", "MS project management",
            "foundation year", "PhD in physics", "MSc finance", "public health masters", "MS AI",
            "LLM (law)", "pharmacy", "civil engineering masters", "hospitality management diploma",
            "MSc cyber security", "accounting and finance"]
INTAKES = ["Fall 2027", "September intake", "Jan 2027", "January intake", "May intake", "spring 2027",
           "next september", "2027 fall", "feb intake"]
CITIES = ["Lahore", "Islamabad", "Rawalpindi", "Faisalabad", "Multan", "Karachi", "Peshawar",
          "Gujranwala", "Sialkot"]
NAMES = ["Ali", "Hamza", "Ayesha", "Fatima", "Usman", "Zainab", "Bilal", "Hira", "Saad", "Maryam",
         "Ahmed", "Sana", "Hassan", "Iqra", "Talha", "Noor", "Umer", "Areeba", "Fahad", "Mahnoor"]
UNIS = ["University of Leeds", "Coventry uni", "University of Toronto", "Monash", "TU Munich",
        "UCD", "Sheffield Hallam", "Deakin", "University of Glasgow", "Conestoga college",
        "Humber college", "Bangor university", "University of Auckland", "Taylor's university"]

GREET = ["", "", "", "Hi, ", "Hello ", "AoA, ", "Assalam o alaikum, ", "salam ", "hi sir, ",
         "Hello mam, ", "Dear Boston team, ", "aoa sir ", "Hey, ", "Good evening, ", "jee ", "sir g "]
CLOSE = ["", "", "", " Thanks", " thank you", " jazakAllah", " plz reply", " please guide",
         " shukriya", " reply asap", " thanks in advance", " plz guide", " ??", " kindly reply"]


def pick_country(rng):
    names = list(COUNTRIES)
    weights = [COUNTRY_WEIGHTS.get(n, 1) for n in names]
    canon = rng.choices(names, weights=weights)[0]
    return canon, rng.choice(COUNTRIES[canon])


def ielts_phrase(rng):
    v = rng.choice([5.0, 5.5, 6.0, 6.0, 6.5, 6.5, 6.5, 7.0, 7.0, 7.5, 8.0])
    s = "%g" % v
    low = "%g" % (v - 0.5)
    forms = [
        f"IELTS {s}", f"ielts {s}", f"ilets {s}", f"IELTS {s} overall", f"ielts mein {s} bands",
        f"{s} bands in IELTS", f"ielts overall {s}", f"IELTS {s} (no band less than {low})",
        f"ielts score {s}", f"IELTS L{s} R{low} W{low} S{s} overall {s}", f"ielts {s} band",
        f"overall {s} in ielts", f"IELTS academic {s}", f"aielts {s}", f"ielts me {s} aye hain",
    ]
    return rng.choice(forms), "%.1f" % v


def gpa_phrase(rng):
    if rng.random() < 0.25:
        p = rng.randint(58, 92)
        forms = [f"{p}% marks", f"percentage {p}%", f"{p} percent in bachelors", f"{p}% in FSc",
                 f"{p}% aggregate", f"bachelors mein {p}% marks"]
        return rng.choice(forms), f"{p}%"
    v = round(rng.uniform(2.4, 3.95), rng.choice([1, 2]))
    s = ("%.2f" % v).rstrip("0").rstrip(".") if rng.random() < 0.6 else "%.2f" % v
    forms = [f"CGPA {s}", f"{s} cgpa", f"gpa {s}/4", f"cgpa {s} out of 4", f"{s} CG", f"cgpa {s}",
             f"GPA {s}", f"bachelors mein {s} cgpa", f"my cgpa is {s}", f"CGPA: {s}", f"{s}/4.0 gpa"]
    return rng.choice(forms), "%.2f" % v


def money(rng):
    """Return (surface amount, canonical 'AMOUNT CUR')."""
    kind = rng.choices(["lakh", "crore", "pkr", "usd", "gbp", "eur", "cad", "aud"],
                       weights=[9, 2, 3, 3, 2, 1, 1, 1])[0]
    if kind == "lakh":
        n = rng.choice([8, 10, 12, 15, 18, 20, 22, 25, 30, 35, 40, 45, 50, 60, 70, 80, 12.5])
        s = "%g" % n
        surf = rng.choice([f"{s} lakh", f"{s} lac", f"{s} lakhs", f"{s}lac", f"{s} lacs", f"{s} laakh"])
        return surf, f"{int(n * 100000)} PKR"
    if kind == "crore":
        n = rng.choice([1, 1.2, 1.5, 2, 2.5])
        return rng.choice([f"{n:g} crore", f"{n:g} cr", f"{n:g} karor"]), f"{int(n * 10_000_000)} PKR"
    if kind == "pkr":
        n = rng.choice([1500000, 2500000, 3500000, 4000000, 5000000, 2200000])
        surf = rng.choice([f"PKR {n:,}", f"Rs. {n:,}", f"rs {n}", f"{n:,} rupees", f"Rs {n // 100000},00,000"])
        return surf, f"{n} PKR"
    sym = {"usd": ("$", "USD", "dollars"), "gbp": ("£", "GBP", "pounds"), "eur": ("€", "EUR", "euros"),
           "cad": ("CAD ", "CAD", "canadian dollars"), "aud": ("AUD ", "AUD", "aussie dollars")}[kind]
    n = rng.choice([8000, 10000, 12000, 15000, 18000, 20000, 25000, 30000])
    k = n // 1000
    forms = [f"{sym[0]}{n:,}", f"{k}k {sym[2]}", f"{sym[1]} {n}", f"{n:,} {sym[1].lower()}", f"{sym[0]}{k}k"]
    return rng.choice(forms), f"{n} {sym[1]}"


def budget_phrase(rng, style):
    surf, canon = money(rng)
    en = [f"my budget is {surf}", f"budget around {surf}", f"I can spend up to {surf}",
          f"budget {surf} max", f"total budget {surf}", f"we can afford {surf}", f"within {surf}"]
    ru = [f"budget {surf} hai", f"{surf} tak budget hai", f"{surf} tak kharcha kar sakte hain",
          f"zyada se zyada {surf} budget", f"humara budget {surf} ke qareeb hai", f"budget {surf} tak",
          f"{surf} ka budget hai"]
    pool = en if style == "english" else ru if style == "roman_urdu" else en + ru
    return rng.choice(pool), canon


NO_IELTS = {
    "english": ["I haven't taken IELTS yet", "no IELTS yet", "I don't have IELTS", "IELTS not done yet"],
    "roman_urdu": ["ielts abhi nahi diya", "ielts nahi hai abhi", "abhi tak ielts nahi kiya", "ielts nai diya"],
}


def fee_amount(rng):
    n = rng.choice([15000, 20000, 25000, 30000, 35000, 50000, 75000, 100000])
    return rng.choice([f"Rs {n:,}", f"{n:,}", f"PKR {n}", f"{n // 1000}k", f"{n} rupay"])


# --------------------------------------------------------------------------
# Templates per intent: (style, text). {C} country, {I} ielts, {G} gpa,
# {B} budget, {NOI} no-ielts, {P} programme, {T} intake, {X} city,
# {N} name, {U} university, {A} non-budget fee amount.
# --------------------------------------------------------------------------
T = {
"Study": [
 ("english", "Which universities in {C} offer {P} with a one-year duration? {G}."),
 ("english", "I am a final-year student, expected {G}. Can I apply now for {T} in {C}?"),
 ("english", "Please compare {U} and other options for {P}. {B}."),
 ("english", "Is a 16-year education required for masters in {C}? I have a 14 year BA."),
 ("roman_urdu", "matric ke baad seedha bahar parh sakte hain kya? {C} ka soch rahe hain, {B}"),
 ("roman_urdu", "mere bhai ka {G} hai, usko {C} mein {P} karwana hai, kahan apply karein"),
 ("roman_urdu", "konsi university {P} ke liye sasti hai {C} mein? {B}"),
 ("roman_urdu", "{T} mein dakhla chahiye {C} mein, {I}, {G}"),
 ("mixed", "Spouse ke saath study karna hai {C} mein, couple ke liye konsa program best hai? {B}"),
 ("mixed", "Low budget mein Europe ki koi university batayein for {P}, {B}"),
 ("mixed", "A levels result: 2 Bs 1 C, kya {C} mein bachelors ka admission ho jayega?"),
 ("mixed", "{P} ke baad PhD funding milti hai {C} mein? mera {G}"),
 ("english", "Do you have tie-ups with universities in {C}? Interested in {P}, {B}."),
 ("mixed", "Admission open hain {U} mein? last date kya hai {T} ki"),
 ("roman_urdu", "17 saal ki taleem hai, {C} mein masters ke chances kaise hain, {I}"),
 ("english", "I want to do {P} in {C}. {I}, {G} and {B}. Which universities can I get?"),
 ("english", "Can you suggest good universities in {C} for {P}? {G}."),
 ("english", "Is there still time to apply for {T} in {C}? I finished my bachelors with {G}."),
 ("english", "Looking for a scholarship for {P}, preferably {C}. {I}."),
 ("english", "What are the admission requirements for {P} at {U}?"),
 ("english", "I have a 2 year study gap, can I still get admission in {C}? {G}, {B}."),
 ("english", "Which country is best for {P} on a low budget? {B}."),
 ("english", "My son wants to study {P} abroad after A levels, {C} or anywhere cheap. {B}"),
 ("english", "Do you offer admission help for {T}? Interested in {C}, {I}, {G}."),
 ("english", "can i apply for masters with {G} and {NOI}? thinking {C}"),
 ("english", "Need course options for {P}, {B}, and I prefer {C}."),
 ("roman_urdu", "mujhe {C} mein {P} karna hai, {I}, {B}"),
 ("roman_urdu", "{C} ki koi achi university batayein {P} ke liye, {G}"),
 ("roman_urdu", "mera {G} hai kya mujhe {C} mein admission mil sakta hai?"),
 ("roman_urdu", "{T} ke liye admission kab shuru hongi {C} mein?"),
 ("roman_urdu", "scholarship mil sakti hai kya? {G} aur {I}, {C} jana chahta hun"),
 ("roman_urdu", "beti ke liye {C} mein bachelors ka poochna tha, {B}"),
 ("roman_urdu", "mujhy {P} ke liye university chahiye {C} ya kahin bhi, {B}"),
 ("roman_urdu", "kya {U} mein apply kar sakta hun? {G} hai mera"),
 ("roman_urdu", "parhai ke liye bahar jana hai {P}, {NOI}, kya option hain"),
 ("roman_urdu", "{C} me masters krna hy, {G}, {B}, konsi uni best rahegi"),
 ("mixed", "Sir mujhe {C} mein {P} ke liye apply karna hai, {I} and {G}. Kya chances hain?"),
 ("mixed", "Hi, I want admission in {C} for {T}, {B}. Koi sasti university suggest karein"),
 ("mixed", "{P} ke liye best country konsa hai? My {G} hai and {B}"),
 ("mixed", "mera profile check kr dein: {G}, {I}, target {C} for {P}"),
 ("mixed", "Is {U} a good option for {P}? Mera {B}"),
 ("mixed", "admission ka process kya hai {C} mein? I have {G}, {NOI}"),
 ("mixed", "Bachelors complete ho gaya hai with {G}, now want masters in {C}. {B}"),
 ("mixed", "Can I get admission in {C} with low gpa? {G} hai, {B}"),
 ("mixed", "foundation year karwa dete ho {C} mein? matric ke baad, {B}"),
 ("mixed", "I want to study abroad, {C} ya {C2}, {I}, guide kar dein konsa better hai for {P}"),
 ("mixed", "{T} intake mein {P} available hai {U} mein? apply karna hai"),
 ("mixed", "Please shortlist universities for me: {P}, {G}, {I}, {B}, {C}"),
 ("english", "Are there any fully funded programs for {P}? My {G} and {I}."),
 ("roman_urdu", "{P} ka scope kaisa hai {C} mein aur kitne saal ka course hai"),
 ("mixed", "Diploma ke baad {C} mein degree mil sakti? {B}, {NOI}"),
],
"Visa": [
 ("english", "How many days before the course start should I apply for the {C} visa?"),
 ("english", "Does a previous visa refusal from {C2} affect my {C} student visa?"),
 ("english", "What questions do they ask in the {C} credibility interview?"),
 ("english", "My visa decision email says additional documents requested. What now?"),
 ("roman_urdu", "visa ki fees embassy ko kaise jama hogi, {C} ki?"),
 ("roman_urdu", "{C} ki embassy ne passport wapis kar diya bina visa ke, kya matlab hai iska"),
 ("roman_urdu", "visa ke liye property documents lagane parte hain kya?"),
 ("roman_urdu", "mere abbu sponsor hain, visa ke liye unka income proof chahiye hoga?"),
 ("mixed", "Visa approve ho gaya! ab travel se pehle kya karna hai {C} ke liye?"),
 ("mixed", "VFS pe file submit karni hai {X} mein, appointment kaise book hogi?"),
 ("mixed", "Interview mein reject ho gaya {C} ka, 214b likha hai, ab kya option hai?"),
 ("mixed", "Study permit extension kaise hoti hai {C} mein? course lamba ho gaya"),
 ("english", "Is the {C} visa processed faster if I pay for priority?"),
 ("mixed", "family ko visit visa pe bula sakte hain {C} mein jab main wahan parh raha hun?"),
 ("roman_urdu", "visa sticker pe naam ghalat aa gaya hai, theek kaise hoga"),
 ("english", "My {C} visa got refused last month. Can I reapply?"),
 ("english", "How long does the {C} student visa take these days?"),
 ("english", "I got my CAS from {U}, what's next for the visa?"),
 ("english", "How much bank statement is needed for {C} student visa?"),
 ("english", "When should I book my biometrics appointment for the {C} visa?"),
 ("english", "Can my wife come with me on a dependent visa to {C}?"),
 ("english", "I have a visa interview at the {C} embassy next week, can you prepare me?"),
 ("english", "Do you file visit visas too or only study visas for {C}?"),
 ("english", "What's the visa success ratio for {C} with {I}?"),
 ("english", "Is a TB test required for the {C} visa?"),
 ("english", "My study permit for {C} is still in process after 8 weeks, what should I do?"),
 ("roman_urdu", "{C} ka visa reject ho gaya hai, dobara apply kar sakte hain?"),
 ("roman_urdu", "visa lagne mein kitna time lagta hai {C} ka?"),
 ("roman_urdu", "{C} visa ke liye bank mein kitne paise dikhane parte hain?"),
 ("roman_urdu", "embassy ka interview kab hoga mera, file jama ho gayi thi"),
 ("roman_urdu", "biometric ki appointment nahi mil rahi VFS par, kya karun"),
 ("roman_urdu", "mera visa abhi tak nahi aya, passport embassy mein para hai"),
 ("roman_urdu", "{C} ka study visa lagwana hai, {I}, kitne chances hain"),
 ("roman_urdu", "biwi ko saath le ja sakta hun {C} visa pe?"),
 ("roman_urdu", "visa refusal letter aya hai, ap log appeal krte ho?"),
 ("mixed", "Sir {C} visa ka process kya hai? Mujhe offer letter mil gaya hai {U} se"),
 ("mixed", "visa interview ki tayari karwa dete hain? next week hai {C} embassy mein"),
 ("mixed", "Mera visa refuse hua because of funds, ab kya karein for {C}?"),
 ("mixed", "visa fee kitni hai {C} ki aur kitne din mein decision aata hai?"),
 ("mixed", "CAS aa gaya hai, ab visa file kab submit hogi?"),
 ("mixed", "{C} spouse visa possible hai with student? wife ko le jana hai"),
 ("mixed", "Visa ke liye sponsor letter chahiye ya father ka bank statement enough hai?"),
 ("mixed", "Hi, {C} visa got rejected 2 times, kya ab bhi chance hai?"),
 ("mixed", "post study work visa kitne saal ka hota hai {C} mein?"),
 ("english", "For the {C} visa, is it okay if {B}? How much must be in the bank?"),
 ("roman_urdu", "visa ki file kab tak lag jayegi, {T} ki classes start hain"),
 ("mixed", "Passport return kab hoga? visa decision ka wait kar raha hun for {C}"),
 ("mixed", "visa ke liye medical kahan se karwana hai {X} mein?"),
 ("english", "Can I work part time on a {C} student visa?"),
 ("mixed", "gap hai 3 saal ka, visa officer objection karega kya {C} mein?"),
],
"IELTS": [
 ("english", "Do you provide IELTS study material or books with the course?"),
 ("english", "How long is your IELTS course and how many classes per week?"),
 ("english", "My reading band is stuck at 5.5. Any one-on-one tutoring?"),
 ("english", "Can I give the IELTS test online from home?"),
 ("roman_urdu", "ielts ka paper computer pe dena behtar hai ya paper pe?"),
 ("roman_urdu", "ielts mein writing task 2 kaise improve karun, koi class hai?"),
 ("roman_urdu", "pte ki classes bhi hoti hain aap ke paas?"),
 ("roman_urdu", "english test ke baghair koi tareeqa hai admission ka {C} mein?"),
 ("mixed", "IELTS demo class free hai? join karna chahta hun pehle"),
 ("mixed", "Speaking mock interview ka slot de dein, test next Saturday hai"),
 ("mixed", "{I} aa gaya, rechecking karwani chahiye writing ki?"),
 ("mixed", "Ladies ke liye separate ielts batch hai {X} mein?"),
 ("english", "Which is easier for {C} admission, TOEFL or IELTS?"),
 ("mixed", "IELTS ki validity kitne saal hoti hai? 2023 mein diya tha {I}"),
 ("roman_urdu", "ielts ki tayari ghar baith ke ho sakti hai ya class zaroori hai"),
 ("english", "When does your next IELTS preparation batch start?"),
 ("english", "My current score is {I} but the uni wants 7. How many weeks of coaching would you recommend?"),
 ("english", "What band score is needed for masters in {C}?"),
 ("english", "Can I study in {C} without IELTS? Is MOI accepted?"),
 ("english", "Do you book the IELTS test or do I have to do it myself?"),
 ("english", "Is PTE accepted instead of IELTS for {C}?"),
 ("english", "My writing score is low, do you have a separate writing module class?"),
 ("english", "Do you take mock tests for IELTS on weekends?"),
 ("english", "I scored {I}, should I retake to get a better score for {C}?"),
 ("english", "What's the fee for your IELTS online classes?"),
 ("english", "Is Duolingo English test accepted by universities in {C}?"),
 ("roman_urdu", "ielts ki classes kab se start ho rahi hain {X} branch mein?"),
 ("roman_urdu", "mujhe ielts mein 7 bands chahiye, kitna time lagega tayari mein"),
 ("roman_urdu", "{C} ke liye kitne bands chahiye ielts mein?"),
 ("roman_urdu", "bina ielts ke admission ho sakta hai {C} mein?"),
 ("roman_urdu", "ilets ka test kab hai is mahine, date batayein"),
 ("roman_urdu", "speaking mein masla hai, ielts ki speaking practice karwate hain?"),
 ("roman_urdu", "mera {I} aya hai, dobara dena chahiye ya kafi hai?"),
 ("roman_urdu", "ielts coaching ki fees kitni hai aur timings kya hain"),
 ("roman_urdu", "pte acha hai ya ielts? kis mein jaldi score aata hai"),
 ("mixed", "IELTS ki preparation start karni hai, weekend classes available hain?"),
 ("mixed", "Mera {I} hai but writing mein 5.5, kya ye enough hai for {C}?"),
 ("mixed", "Sir ielts ka mock test kab hoga? practice karni hai"),
 ("mixed", "IELTS waiver mil sakta hai agar matric FSc English medium ho?"),
 ("mixed", "online ielts classes hain? I live in {X} and cant come daily"),
 ("mixed", "IELTS UKVI aur academic mein kya difference hai, konsa dena hai for {C}?"),
 ("mixed", "Speaking test ka result kab aata hai? test diya tha last week"),
 ("mixed", "ielts ka test book karwa dein, {T} admission ke liye chahiye"),
 ("mixed", "listening mein bohat weak hun, ielts tutor mil sakta hai one to one?"),
 ("mixed", "Without IELTS koi option hai {C} ke liye? English test nahi diya abhi"),
 ("english", "I got {I}. Is it enough for {P} in {C} or do I need 7?"),
 ("roman_urdu", "ielts ka result aa gaya {I}, ab agla qadam kya hai english test ke hawale se"),
 ("mixed", "Crash course hai IELTS ka? 3 weeks mein test hai"),
 ("english", "How many attempts can I give for the IELTS exam in a year?"),
 ("mixed", "IELTS one skill retake allowed hai kya? sirf writing dobara dena hai"),
],
"Documents": [
 ("english", "Do I need to get my documents attested from IBCC as well as HEC?"),
 ("english", "How many reference letters does {U} require?"),
 ("english", "Is my FSc certificate enough or do you need the DMCs too?"),
 ("english", "Could you proofread my statement of purpose? Deadline is Friday."),
 ("roman_urdu", "documents ki photocopies kitni sets chahiye file ke liye?"),
 ("roman_urdu", "mera domicile abhi nahi bana, uske baghair file ban jayegi?"),
 ("roman_urdu", "university ne English proficiency letter manga hai, wo kahan se banwaun?"),
 ("roman_urdu", "attested copies courier kar doon ya office aa kar de jaun?"),
 ("mixed", "Degree pe stamp missing hai, university se dobara banwani paregi?"),
 ("mixed", "SOP mein gap explain kaise karun? 2 saal job ki hai"),
 ("mixed", "Portal pe documents reject ho gaye, unclear scan likha hai, ab kya karun?"),
 ("mixed", "{P} application ke liye writing sample bhi chahiye? format bata dein"),
 ("english", "Do you translate and notarise documents for {C} applications?"),
 ("mixed", "Final transcript abhi pending hai, semester 7 tak ka chalega?"),
 ("roman_urdu", "CNIC ki copy dono taraf ki chahiye ya sirf front?"),
 ("english", "Which documents do I need to submit for the {C} application?"),
 ("english", "Can you help me write my SOP for {P}?"),
 ("english", "My degree is not HEC attested yet. Can I still apply?"),
 ("english", "Do I need to get my transcripts translated for {C}?"),
 ("english", "Who should write my recommendation letters, teachers or employer?"),
 ("english", "I lost my matric certificate, will a duplicate work for the application?"),
 ("english", "Please send me the document checklist for {P}."),
 ("english", "Is a passport copy enough or do you need the original?"),
 ("english", "Where can I get my degree attested by MOFA in {X}?"),
 ("english", "Can you review my CV and personal statement before I submit? {G}."),
 ("english", "Do I need an experience letter for {P} admission in {C}?"),
 ("roman_urdu", "documents konse chahiye hongay {C} ki admission ke liye?"),
 ("roman_urdu", "SOP likhwani hai, ap log likh dete hain?"),
 ("roman_urdu", "degree ki attestation kahan se hogi HEC se?"),
 ("roman_urdu", "transcript abhi nahi mila university se, kya bina transcript ke apply ho sakta hai?"),
 ("roman_urdu", "LOR kis se likhwaun, teacher se ya job wale boss se?"),
 ("roman_urdu", "passport ki copy aur CNIC bhej doon whatsapp par?"),
 ("roman_urdu", "matric aur FSc ki DMC ki scan copies kahan email karni hain?"),
 ("roman_urdu", "documents ki list bhej dein plz {P} ke liye"),
 ("roman_urdu", "mere certificate pe naam ki spelling ghalat hai, kya masla hoga?"),
 ("mixed", "Sir mere documents check kar lein, transcript, degree aur passport ready hain"),
 ("mixed", "SOP ka format kya hona chahiye {C} ke liye? mujhe khud likhna hai"),
 ("mixed", "IBCC equivalence chahiye hogi A levels ki? documents ready karne hain"),
 ("mixed", "Degree attestation mein kitne din lagte hain? HEC ki appointment nahi mil rahi"),
 ("mixed", "recommendation letter ka sample mil sakta hai? professor ko dena hai"),
 ("mixed", "Mera passport expire ho raha hai, application ke liye renew karwana parega?"),
 ("mixed", "transcripts sealed envelope mein bhejni hain kya {U} ko?"),
 ("mixed", "Documents upload kar diye portal pe, please verify kar dein"),
 ("mixed", "CV ka template de dein, {P} application ke liye update karni hai"),
 ("mixed", "Birth certificate NADRA wala chahiye ya union council wala?"),
 ("english", "Do you need my {I} TRF original or a scanned copy is fine for the documents file?"),
 ("roman_urdu", "experience letter aur salary slip bhi lagani hai file mein? {G}"),
 ("mixed", "documents ka translation kahan se karwaun for {C}? German language mein chahiye"),
 ("english", "Should my personal statement mention my study gap? I want it reviewed."),
 ("mixed", "domicile aur character certificate bhi chahiye ya sirf degree?"),
],
"Fees/Payment": [
 ("english", "What payment methods do you accept for the counselling package?"),
 ("english", "My father sent {A} from abroad via Western Union, did you receive it?"),
 ("english", "Is GST included in your service charges?"),
 ("english", "When will I get my refund? It has been two weeks."),
 ("roman_urdu", "paisay bhejne ke liye IBAN number bhej dein"),
 ("roman_urdu", "aap ki fees ek dafa deni hai ya har university ke liye alag?"),
 ("roman_urdu", "payment ki receipt nahi mili abhi tak, {A} diye the"),
 ("roman_urdu", "qist ki next date kab hai? yaad nahi raha"),
 ("mixed", "Package price mein visa filing included hai ya extra charges hain?"),
 ("mixed", "Online transfer ka screenshot bhej diya hai, ledger update kar dein"),
 ("mixed", "Fee wapas ho sakti hai? maine plan cancel kar diya hai"),
 ("mixed", "University ki application fee {A} hai, ye aap pay karoge ya main?"),
 ("english", "Can you send me a fee quotation for {C} admission services?"),
 ("mixed", "payment link bhej dein, card se pay karna hai"),
 ("roman_urdu", "fees mein kuch riayat ho sakti hai? hum ghareeb hain"),
 ("english", "What is your consultancy fee for the {C} application?"),
 ("english", "I paid {A} yesterday through bank transfer, please confirm."),
 ("english", "Can I pay your fee in installments?"),
 ("english", "Is the service charge refundable if my visa is refused?"),
 ("english", "Please share your bank account details for the payment."),
 ("english", "Do you accept JazzCash or Easypaisa?"),
 ("english", "How do I pay the tuition deposit to {U}? Is it through you?"),
 ("english", "I was charged {A} twice, please check my payment."),
 ("english", "Do I get a receipt for the {A} I paid at the {X} office?"),
 ("english", "Are there any hidden charges besides the processing fee?"),
 ("english", "What is the application fee for {U} and who pays it?"),
 ("roman_urdu", "aap ki fees kitni hai {C} ki file ke liye?"),
 ("roman_urdu", "{A} jama karwa diye hain, receipt bhej dein"),
 ("roman_urdu", "fees qiston mein de sakte hain kya?"),
 ("roman_urdu", "visa reject hua to paise wapis milenge?"),
 ("roman_urdu", "account number bhej dein payment karni hai"),
 ("roman_urdu", "easypaisa pe payment ho jayegi? {A} bhejne hain"),
 ("roman_urdu", "refund kab tak milega? {A} abhi tak nahi aye"),
 ("roman_urdu", "processing fee ke ilawa aur koi charges hain?"),
 ("roman_urdu", "challan kahan jama karwana hai university ki fee ka?"),
 ("mixed", "Sir payment kar di hai {A}, screenshot bhej raha hun, confirm kar dein"),
 ("mixed", "Consultancy charges kitne hain total? installment option hai?"),
 ("mixed", "Refund policy kya hai agar admission na mile {C} mein?"),
 ("mixed", "Bank transfer kar diya hai {A}, but abhi tak confirmation nahi aya"),
 ("mixed", "Fee ka invoice chahiye company ke naam pe, my father will pay"),
 ("mixed", "Tuition deposit {U} ko direct bhejna hai ya aapke through?"),
 ("mixed", "discount mil sakta hai fees mein? 2 siblings apply kar rahe hain"),
 ("mixed", "Card se payment ho sakti hai office mein? cash nahi hai"),
 ("mixed", "{A} advance diya tha, baqi kitne dene hain?"),
 ("mixed", "fees structure bhej dein for {C} file processing plz"),
 ("english", "Can I pay the remaining {A} after I get the offer letter?"),
 ("roman_urdu", "ielts class ki fees jama karwani hai, online bhej sakte hain?"),
 ("mixed", "Payment pending show ho rahi hai portal pe, {A} transfer kiye the"),
 ("english", "Do you charge separately for the {C} visa file or is it one package price?"),
 ("mixed", "late payment pe fine lagta hai kya? salary 10 tareekh ko aati hai"),
],
"Branch/Other": [
 ("english", "What time does the {X} branch close today?"),
 ("english", "Is there a lift at your office? My father uses a wheelchair."),
 ("english", "Can I reschedule my counselling meeting to Monday?"),
 ("english", "Your staff never picks up the phone, this is very disappointing."),
 ("roman_urdu", "office aane ka rasta bata dein, main metro se aa raha hun"),
 ("roman_urdu", "kal chutti hai kya office ki? 14 august ki wajah se"),
 ("roman_urdu", "{N} madam aaj office mein hain? milna tha"),
 ("roman_urdu", "bohat shukriya aap sab ka, allah khush rakhe"),
 ("mixed", "Facebook page ka link kya hai? updates follow karni hain"),
 ("mixed", "Hello? koi hai? reply kyun nahi kar rahe"),
 ("mixed", "Workshop on studying abroad kab hai {X} mein? register kaise karein"),
 ("mixed", "Mujhe apni info delete karwani hai aapke record se, please"),
 ("english", "Do you have a branch outside Pakistan, maybe in Dubai?"),
 ("mixed", "Sir {N} ka number chahiye, wo mera case dekh rahe the"),
 ("roman_urdu", "office ka email address kya hai, cv bhejni hai job ke liye"),
 ("english", "What are your office timings on Saturday?"),
 ("english", "Where is your {X} branch located?"),
 ("english", "Can I meet a counsellor in person tomorrow?"),
 ("english", "Do you have a branch in {X}?"),
 ("english", "I want to file a complaint about the staff behaviour."),
 ("english", "Are you hiring? I want to apply for a job at Boston Career Consultants."),
 ("english", "Is there any free seminar this month?"),
 ("english", "Thanks for the help, I got my offer!"),
 ("english", "Please call me back on 0300-{PH}."),
 ("english", "Who is the manager of the {X} office?"),
 ("english", "Can I bring my parents to the counselling session?"),
 ("roman_urdu", "office kitne baje khulta hai?"),
 ("roman_urdu", "{X} wali branch ka address bhej dein"),
 ("roman_urdu", "counsellor se milna hai, appointment mil sakti hai kal?"),
 ("roman_urdu", "aap ka office sunday ko khula hota hai?"),
 ("roman_urdu", "mujhe {N} sahab se baat karni hai, number de dein"),
 ("roman_urdu", "shikayat darj karwani hai, koi jawab nahi de raha"),
 ("roman_urdu", "aap log job dete ho kya? mujhe naukri chahiye office mein"),
 ("roman_urdu", "seminar kab hai {X} mein? free hai?"),
 ("roman_urdu", "location bhej dein office ki google maps wali"),
 ("mixed", "Hello, office ka contact number kya hai? call nahi lag rahi"),
 ("mixed", "Sir {X} branch kab open hogi? koi update?"),
 ("mixed", "Thank you so much team, bohat help hui"),
 ("mixed", "Mera counsellor change kar dein please, response nahi milta"),
 ("mixed", "Kya aap ka koi event hai is weekend? education expo?"),
 ("mixed", "Parking available hai office ke paas? pehli dafa aa raha hun"),
 ("mixed", "Internship ke liye CV kahan bhejun? I want to work with you guys"),
 ("mixed", "Please call back on 0321-{PH}, {N} speaking"),
 ("mixed", "ok noted, kal milte hain office mein"),
 ("mixed", "Hi, is this Boston Career Consultants? wrong number to nahi?"),
 ("english", "Do you have a WhatsApp number for the {X} branch?"),
 ("roman_urdu", "eid ki chuttiyan kab tak hain office ki?"),
 ("mixed", "Ap ki website open nahi ho rahi, koi issue hai?"),
 ("english", "I'd like to partner with you as a sub-agent in {X}. Who do I contact?"),
 ("mixed", "Ramzan mein office timings kya hongi?"),
],
}

STYLE_GREET = {"roman_urdu": ["", "", "AoA ", "salam ", "jee ", "sir g ", "assalam o alaikum "]}


def add_noise(text: str, rng: random.Random) -> str:
    """Inject realistic chat noise: casing, typos, elongation, emojis, punctuation."""
    if rng.random() < 0.35:
        text = text.lower()
    if rng.random() < 0.25:
        text = re.sub(r"(?<!\d)[.,](?!\d)", "", text)
    if rng.random() < 0.2:
        repl = {"please": rng.choice(["plz", "pls", "plzz", "pleasee"]), "you": "u", "are": "r",
                "kya": rng.choice(["kia", "kiya"]), "hai": rng.choice(["hy", "he", "hae"]),
                "mujhe": rng.choice(["mujhy", "mjhe", "mujhay"]), "karna": "krna",
                "chahiye": rng.choice(["chahye", "chaiye"]), "thanks": rng.choice(["thnx", "thx"]),
                "what": "wat"}
        for k, v in repl.items():
            text = re.sub(rf"\b{k}\b", v, text)
    if rng.random() < 0.15:
        words = text.split()
        idx = [i for i, w in enumerate(words) if w.isalpha() and len(w) > 4]
        if idx:
            i = rng.choice(idx)
            w = list(words[i])
            j = rng.randrange(1, len(w) - 2) if len(w) > 3 else 1
            w[j], w[j + 1] = w[j + 1], w[j]
            words[i] = "".join(w)
            text = " ".join(words)
    if rng.random() < 0.12:
        text += rng.choice([" 🙏", " 😊", " 😢", " 👍", " ??", "!!", " ...", " 🙂🙂"])
    if rng.random() < 0.08:
        text = text.replace("?", "???")
    return re.sub(r"\s+", " ", text).strip()


def render(tpl: str, style: str, rng: random.Random) -> tuple[str, dict]:
    """Fill a template's slots and return (text, gold entity labels)."""
    gold = {"ielts_band": "", "gpa": "", "country": "", "budget": ""}
    out = tpl
    if "{C}" in out:
        canon, surf = pick_country(rng)
        out = out.replace("{C}", surf, 1)
        gold["country"] = canon
        if "{C2}" in out:
            c2, s2 = canon, surf
            while c2 == canon:
                c2, s2 = pick_country(rng)
            out = out.replace("{C2}", s2)
    if "{I}" in out:
        s, g = ielts_phrase(rng)
        out = out.replace("{I}", s)
        gold["ielts_band"] = g
    if "{G}" in out:
        s, g = gpa_phrase(rng)
        out = out.replace("{G}", s)
        gold["gpa"] = g
    if "{B}" in out:
        s, g = budget_phrase(rng, style)
        out = out.replace("{B}", s)
        gold["budget"] = g
    if "{NOI}" in out:
        key = "english" if style == "english" else "roman_urdu"
        out = out.replace("{NOI}", rng.choice(NO_IELTS[key]))
    out = (out.replace("{P}", rng.choice(PROGRAMS)).replace("{T}", rng.choice(INTAKES))
              .replace("{X}", rng.choice(CITIES)).replace("{N}", rng.choice(NAMES))
              .replace("{U}", rng.choice(UNIS)).replace("{A}", fee_amount(rng))
              .replace("{PH}", "%07d" % rng.randint(0, 9999999)))
    return out, gold


def build() -> list[dict]:
    """Generate PER_CLASS unique messages per intent, cycling through templates."""
    rng = random.Random(SEED)
    rows, seen, core_counts = [], set(), {}
    for intent, templates in T.items():
        count, attempts = 0, 0
        order = list(range(len(templates)))
        while count < PER_CLASS:
            attempts += 1
            if attempts > 500:
                raise RuntimeError(f"not enough template variety for {intent}")
            rng.shuffle(order)
            for k in order:
                if count >= PER_CLASS:
                    break
                style, tpl = templates[k]
                text, gold = render(tpl, style, rng)
                core = re.sub(r"\W+", "", text.lower())
                if core_counts.get(core, 0) >= MAX_CORE_REPEATS:
                    continue
                greet = rng.choice(STYLE_GREET.get(style, GREET))
                text = add_noise(greet + text + rng.choice(CLOSE), rng)
                key = re.sub(r"\W+", "", text.lower())
                if key in seen:
                    continue
                seen.add(key)
                core_counts[core] = core_counts.get(core, 0) + 1
                rows.append({"message": text, "language_style": style, "intent": intent, **gold})
                count += 1
    rng.shuffle(rows)
    for i, r in enumerate(rows, 1):
        r["id"] = f"BCC-{i:04d}"
    return rows


def main() -> None:
    rows = build()
    cols = ["id", "message", "language_style", "intent", "ielts_band", "gpa", "country", "budget"]
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r[c] for c in cols})
    print(f"wrote {len(rows)} rows -> {OUT}")


if __name__ == "__main__":
    main()
