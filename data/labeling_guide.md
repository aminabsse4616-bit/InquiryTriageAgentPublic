# Labelling guide (v1.0)

Every message gets **one intent** (the main thing the student asks staff to do) and up to **four profile fields**.

## 1. Intent classes

| Intent | Definition | Typical cues | Examples |
|---|---|---|---|
| **Study** | Choosing or applying for a course, university, country, intake or scholarship; eligibility for admission | admission, university, masters, scholarship, intake, course, "konsi uni" | "mujhe UK mein masters karna hai, IELTS 6.5, budget 20 lakh" |
| **Visa** | Visa/study-permit process, embassy, VFS/biometrics, interviews, refusals, dependants, visa funds/bank statement, CAS-to-visa steps, post-study work visas | visa, embassy, biometrics, refused, permit, CAS, dependent | "Canada ka visa reject ho gaya, dobara apply kar sakte hain?" |
| **IELTS** | English tests (IELTS, PTE, Duolingo, TOEFL, OET): classes, booking, mock tests, required bands, waivers/MOI, results, retakes | ielts, band, PTE, mock test, speaking/writing | "IELTS ki weekend classes kab start hain?" |
| **Documents** | Preparing, checking, attesting, translating or sending documents: transcripts, degree, SOP, LOR, CV, passport/CNIC copies, HEC/IBCC/MOFA attestation, equivalence | SOP, LOR, transcript, attestation, HEC, certificate | "SOP likhwani hai, ap log likh dete hain?" |
| **Fees/Payment** | Boston's charges, making/confirming/refunding a payment, installments, receipts, invoices, paying a university deposit through the office | fee, payment, refund, installment, receipt, transfer, JazzCash | "25,000 transfer kar diye, receipt bhej dein" |
| **Branch/Other** | Office timings, addresses, branches, appointments/walk-ins, complaints, jobs, events/seminars, thanks, greetings, wrong numbers, anything else | office, branch, timings, address, complaint, job, thanks | "Lahore branch Saturday ko kab tak khuli hai?" |

## 2. Tie-breaking rules
1. **Label the request, not the mentioned facts.** A Visa question that mentions "IELTS 6" is Visa; profile details alone never decide the intent.
2. **Money:** asking the *price of a service* goes to that service's desk ("IELTS classes ki fees kitni hai" → IELTS); *making, confirming or refunding* a payment is Fees/Payment ("IELTS class ki fees jama karwani hai" → Fees/Payment).
3. **Documents vs Visa:** bank statements, sponsor letters and funds *for the visa* are Visa; academic/personal documents (transcripts, SOP, attestation) are Documents even if they will later be used for a visa.
4. **Study vs IELTS:** English-test requirements, waivers and MOI are IELTS; general admission eligibility is Study.
5. **Two separate questions:** use the first explicit question.
6. **Greetings, thanks, complaints and unclear messages** → Branch/Other (front desk reads them).

## 3. Profile-field schema
| Field | Rule | Canonical value | Leave empty when |
|---|---|---|---|
| ielts_band | The student's **achieved overall** IELTS band. If sub-scores and an overall are given, use the overall | "6.5" (one decimal) | no IELTS stated; "no IELTS yet"; only a target/required band ("7 bands chahiye", "uni wants 7"); PTE/Duolingo scores; sub-scores with no overall |
| gpa | CGPA/GPA on a 4 or 5 scale, or an academic percentage (marks/aggregate/FSc %) | "3.20" (two decimals) or "78%" | no grade stated; percentages that are not grades (scholarship %, discount %, success ratio) |
| country | First **destination country** named, including aliases, demonyms and typos (England/Scotland → UK; amreeka → USA; Irish → Ireland; cnada → Canada) | canonical English name, e.g. "UK", "USA", "New Zealand" | only a city or university is named (London, Toronto, Monash); currency words ("canadian dollars"); "British Council" |
| budget | The student's stated spending budget/funds for study | "AMOUNT CUR": lakh ×100,000, crore ×10,000,000, k ×1,000; PKR when no currency is given, e.g. "2500000 PKR", "15000 USD" | amounts that were paid, refunded, charged or owed (fee/payment context) |
