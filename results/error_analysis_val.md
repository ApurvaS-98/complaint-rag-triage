# Error analysis: val set (307 complaints)

## 1. Most common mistakes (true issue → predicted issue)

**TF-IDF** (87 wrong)

| mistake                                       |   count |
|:----------------------------------------------|--------:|
| Purchase on statement → Other features/terms  |       6 |
| Other features/terms → Purchase on statement  |       6 |
| Getting a card → Other features/terms         |       5 |
| Other features/terms → Closing account        |       5 |
| Purchase on statement → Making payments       |       5 |
| Advertising/promotions → Other features/terms |       4 |

**Zero-shot** (118 wrong)

| mistake                                       |   count |
|:----------------------------------------------|--------:|
| Purchase on statement → Other features/terms  |      35 |
| Getting a card → Incorrect info on report     |      13 |
| Other features/terms → Advertising/promotions |       7 |
| Other features/terms → Getting a card         |       5 |
| Fees or interest → Incorrect info on report   |       4 |
| Fees or interest → Advertising/promotions     |       4 |

**RAG** (87 wrong)

| mistake                                          |   count |
|:-------------------------------------------------|--------:|
| Other features/terms → Purchase on statement     |       7 |
| Making payments → Purchase on statement          |       6 |
| Fees or interest → Purchase on statement         |       5 |
| Other features/terms → Getting a card            |       5 |
| Purchase on statement → Incorrect info on report |       4 |
| Advertising/promotions → Fees or interest        |       4 |

## 2. How often each issue is predicted (vs. how often it is true)

Over-predicting an issue means the approach uses it as a default.

|                          |   true |   TF-IDF |   Zero-shot |   RAG |
|:-------------------------|-------:|---------:|------------:|------:|
| Advertising/promotions   |     23 |       19 |          32 |    22 |
| Closing account          |     19 |       25 |          12 |    13 |
| Fees or interest         |     40 |       38 |          30 |    37 |
| Getting a card           |     40 |       40 |          34 |    42 |
| Incorrect info on report |     12 |       15 |          37 |    28 |
| Other features/terms     |     37 |       38 |          68 |    25 |
| Making payments          |     25 |       25 |          24 |    21 |
| Purchase on statement    |    111 |      107 |          70 |   119 |

## 3. Which approaches get each complaint right

At least one approach is right for **86.6%** of complaints; all three for **43.0%**; none for **13.4%**.

|                          |   complaints |   share |
|:-------------------------|-------------:|--------:|
| TF-IDF + Zero-shot + RAG |          132 |   0.43  |
| TF-IDF + RAG             |           53 |   0.173 |
| none                     |           41 |   0.134 |
| Zero-shot + RAG          |           24 |   0.078 |
| TF-IDF + Zero-shot       |           22 |   0.072 |
| TF-IDF                   |           13 |   0.042 |
| Zero-shot                |           11 |   0.036 |
| RAG                      |           11 |   0.036 |

## 4. RAG depends on retrieval

Accuracy grouped by how many of the 5 retrieved complaints had the true issue.

|   neighbours with the right issue (of 5) |   complaints |   RAG |   Vote |   Zero_shot |
|-----------------------------------------:|-------------:|------:|-------:|------------:|
|                                        0 |           51 | 0.176 |  0     |       0.412 |
|                                        1 |           47 | 0.511 |  0     |       0.638 |
|                                        2 |           47 | 0.66  |  0.553 |       0.723 |
|                                        3 |           49 | 0.918 |  1     |       0.551 |
|                                        4 |           60 | 0.967 |  1     |       0.583 |
|                                        5 |           53 | 1     |  1     |       0.792 |

## 5. Accuracy by complaint length

| words in complaint   |   complaints |   TF-IDF |   Zero-shot |   RAG |
|:---------------------|-------------:|---------:|------------:|------:|
| 20-100               |           47 |    0.723 |       0.489 | 0.723 |
| 101-250              |          133 |    0.737 |       0.662 | 0.759 |
| 251-500              |          102 |    0.696 |       0.618 | 0.667 |
| 500+                 |           25 |    0.68  |       0.6   | 0.68  |

## 6. Is RAG's confidence useful?

| confidence   |   complaints |   accuracy |
|:-------------|-------------:|-----------:|
| high         |          289 |      0.727 |
| medium       |           18 |      0.556 |

## 7. Ten complaints all three approaches got wrong (random, seed 42)

**20890871**: true *Getting a card* · TF-IDF *Purchase on statement* · zero-shot *Purchase on statement* · RAG *Purchase on statement*

> Issue : Fraud or scam / Unauthorized transactions/ Problem with a companys investigation into an existing problem I am filing this complaint against Imagine Credit Card ( issued by XXXX ) regarding unauthorized fraudulent transactions on my credit card account. The bank has closed my fraud claim multiple times without a proper investigation and continues to hold me liable for charges I did not make and a card I never received. Key facts and timeline : On XX/XX/XXXX, I had a scheduled medical appointment in XXXX XXXX from XXXX a.m. …

**20789681**: true *Advertising/promotions* · TF-IDF *Closing account* · zero-shot *Making payments* · RAG *Other features/terms*

> I am submitting this complaint against XXXX XXXX XXXX regarding deceptive, misleading, and unfair practices in connection with my consumer credit account, in potential violation of federal consumer protection laws, including prohibitions against unfair, deceptive, or abusive acts or practices ( UDAAP ). On or about XX/XX/year>, my account was placed into a suspended or restricted status. However, XXXX failed to provide clear, timely, and adequate notice of this material change. This lack of disclosure deprived me of critical information necessary to make informed financial decisions. Beginning on XX/XX/year>, I …

**20550258**: true *Making payments* · TF-IDF *Incorrect info on report* · zero-shot *Incorrect info on report* · RAG *Incorrect info on report*

> I am submitting this complaint regarding the reporting of late payments on my Discover credit card account. During the time the account became past due, I was not properly aware that payments were due and did not receive clear notification of the delinquency status. As a result, the account fell behind without my full awareness. Since then, I have taken full responsibility and resolved the account, which is now settled with a XXXX balance. I have also contacted Discover directly in an effort to address this issue, but was advised …

**20962177**: true *Closing account* · TF-IDF *Incorrect info on report* · zero-shot *Incorrect info on report* · RAG *Incorrect info on report*

> XXXX. DUPLICATE ACCOUNT REPORTING - FCRA VIOLATION Capital One is reporting XXXX SEPARATE ACCOUNTS for the SAME CONSUMER with nearly identical account numbers, creating artificial inflation of negative credit history : Account XXXX ( Charged Off ) : Account Number : XXXX ( XXXX Page XXXX XXXX Pages XXXX ) Date Opened : XX/XX/XXXX Status : Charged off, {$4100.00} written off Credit Limit : {$3300.00} Account XXXX ( Currently Open ) : Account Number : XXXX XXXX ( XXXX Page XXXX ) / XXXX ( XXXX Pages XXXX ) Date …

**20485961**: true *Purchase on statement* · TF-IDF *Making payments* · zero-shot *Making payments* · RAG *Fees or interest*

> I am submitting this complaint regarding deferred interest charges of {$460.00} that were applied to my account due to circumstances outside of my control and directly caused by inaccurate and inconsistent information provided by Synchrony representatives. Prior to the promotional expiration date, I made multiple good-faith attempts to access my account and submit a payment. I was unable to log in due to my phone number on file being outdated. I contacted Synchrony through both chat and phone support several times specifically requesting assistance to make a payment. During these …

**21174453**: true *Other features/terms* · TF-IDF *Purchase on statement* · zero-shot *Purchase on statement* · RAG *Purchase on statement*

> I am submitting this complaint because Complaint XXXX remains unresolved. XXXX XXXX XXXX XX/XX/year>, response did not resolve the refund issue, did not reconcile the incorrect refund amounts shown on my account, and the receiving institution still has not received the disputed funds. In my prior CFPB complaint, I explained that I requested a refund on XX/XX/year>, at XXXXXXXX XXXX XXXX with XXXX, and that XXXX failed to timely refund the credit balance. The CFPB record also reflects that I later told the CFPB that Elans response did not address …

**20854599**: true *Purchase on statement* · TF-IDF *Other features/terms* · zero-shot *Making payments* · RAG *Making payments*

> On XX/XX/year>, I attempted to cancel a scheduled autopay of {$3200.00} to my Capital One credit card account before the processing cutoff. Despite my timely request to cancel, Capital One failed to honor the cancellation. This caused an immediate overdraft at my primary bank XXXX XXXX XXXX XXXX ). I contacted Capital One via phone on the day of the transfer to stop the payment. I was informed the payment was " XXXX '' and could not be stopped digitally, instead suggesting a " XXXX claim '' investigation. This is …

**21171501**: true *Other features/terms* · TF-IDF *Incorrect info on report* · zero-shot *Purchase on statement* · RAG *Incorrect info on report*

> Capital One Account previously in dispute - investigation complete, reported by data furnisher Account paid in full for less than full balance. Paid in settlement. {$2.00}, XXXX written off. …

**21047033**: true *Closing account* · TF-IDF *Other features/terms* · zero-shot *Other features/terms* · RAG *Other features/terms*

> " I am filing this NEW complaint because Meta XXXX XXXX XXXX provided FALSE and MISLEADING information to the CFPB in my previous closed case ( No. XXXX ). In their final response dated XX/XX/year>, Meta claimed : 'We have investigated the matter and confirm your account has now been reactivated. '. This is a blatant lie. My account ( XXXX ) remains 'Permanently XXXX ' for 'Integrity ' reasons. Despite being a paying XXXXMeta Verified ' subscriber, I am being charged for a service I can not access, and …

**20514993**: true *Other features/terms* · TF-IDF *Closing account* · zero-shot *Incorrect info on report* · RAG *Incorrect info on report*

> I had a credit card with Chase bank that was charged off during the XXXX pandemic. I had to sue chase bank to report my credit card accurately as I was affected by the pandemic. Chase bank settled me on this case with a payment of {$250.00} but did not report this to the credit bureaus. My account still shows " Charged off account '' " Not settled account by creditor due to pandemic ''. Chase credit card bank account ending in XXXX. I have attached the settlement document. …
