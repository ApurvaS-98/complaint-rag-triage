# Error analysis: test set (1,014 complaints)

## 1. Most common mistakes (true issue → predicted issue)

**TF-IDF** (317 wrong)

| mistake                                       |   count |
|:----------------------------------------------|--------:|
| Other features/terms → Purchase on statement  |      23 |
| Advertising/promotions → Other features/terms |      19 |
| Other features/terms → Closing account        |      17 |
| Purchase on statement → Other features/terms  |      15 |
| Fees or interest → Making payments            |      13 |
| Other features/terms → Making payments        |      13 |

**Zero-shot** (409 wrong)

| mistake                                       |   count |
|:----------------------------------------------|--------:|
| Purchase on statement → Other features/terms  |     114 |
| Getting a card → Incorrect info on report     |      28 |
| Other features/terms → Advertising/promotions |      22 |
| Other features/terms → Making payments        |      16 |
| Fees or interest → Other features/terms       |      14 |
| Fees or interest → Making payments            |      14 |

**RAG** (328 wrong)

| mistake                                       |   count |
|:----------------------------------------------|--------:|
| Other features/terms → Purchase on statement  |      31 |
| Other features/terms → Advertising/promotions |      25 |
| Fees or interest → Making payments            |      17 |
| Other features/terms → Making payments        |      14 |
| Other features/terms → Fees or interest       |      12 |
| Advertising/promotions → Fees or interest     |      11 |

## 2. How often each issue is predicted (vs. how often it is true)

Over-predicting an issue means the approach uses it as a default.

|                          |   true |   TF-IDF |   Zero-shot |   RAG |
|:-------------------------|-------:|---------:|------------:|------:|
| Advertising/promotions   |     68 |       54 |          93 |    69 |
| Closing account          |     91 |      105 |          83 |    86 |
| Fees or interest         |    138 |      145 |         104 |   130 |
| Getting a card           |     94 |       93 |          72 |   107 |
| Incorrect info on report |     48 |       54 |         108 |    71 |
| Other features/terms     |    171 |      156 |         270 |   103 |
| Making payments          |     66 |       83 |          84 |    86 |
| Purchase on statement    |    338 |      324 |         200 |   362 |

## 3. Which approaches get each complaint right

At least one approach is right for **83.1%** of complaints; all three for **44.0%**; none for **16.9%**.

|                          |   complaints |   share |
|:-------------------------|-------------:|--------:|
| TF-IDF + Zero-shot + RAG |          446 |   0.44  |
| none                     |          171 |   0.169 |
| TF-IDF + RAG             |          141 |   0.139 |
| Zero-shot + RAG          |           59 |   0.058 |
| TF-IDF                   |           57 |   0.056 |
| TF-IDF + Zero-shot       |           53 |   0.052 |
| Zero-shot                |           47 |   0.046 |
| RAG                      |           40 |   0.039 |

## 4. RAG depends on retrieval

Accuracy grouped by how many of the 5 retrieved complaints had the true issue.

|   neighbours with the right issue (of 5) |   complaints |   RAG |   Vote |   Zero_shot |
|-----------------------------------------:|-------------:|------:|-------:|------------:|
|                                        0 |          188 | 0.181 |  0     |       0.42  |
|                                        1 |          182 | 0.423 |  0.022 |       0.505 |
|                                        2 |          141 | 0.674 |  0.589 |       0.638 |
|                                        3 |          151 | 0.874 |  1     |       0.682 |
|                                        4 |          187 | 0.979 |  1     |       0.668 |
|                                        5 |          165 | 1     |  1     |       0.703 |

## 5. Accuracy by complaint length

| words in complaint   |   complaints |   TF-IDF |   Zero-shot |   RAG |
|:---------------------|-------------:|---------:|------------:|------:|
| 20-100               |          171 |    0.532 |       0.55  | 0.596 |
| 101-250              |          416 |    0.709 |       0.608 | 0.69  |
| 251-500              |          328 |    0.732 |       0.628 | 0.68  |
| 500+                 |           99 |    0.717 |       0.525 | 0.747 |

## 6. Is RAG's confidence useful?

| confidence   |   complaints |   accuracy |
|:-------------|-------------:|-----------:|
| high         |          904 |      0.715 |
| medium       |          110 |      0.364 |

## 7. Ten complaints all three approaches got wrong (random, seed 42)

**22636028**: true *Other features/terms* · TF-IDF *Incorrect info on report* · zero-shot *Incorrect info on report* · RAG *Incorrect info on report*

> I am disputing XXXX account reporting on my TransUnion credit report because I believe the information is inaccurate and unauthorized. I have been attempting to resolve this matter for over XXXX months by sending dispute letters, but the account still remains on my credit report without proper correction or verification. I requested documentation proving this account is valid and authorized by me, but TransUnion has not provided sufficient verification. This inaccurate account is negatively affecting my credit profile. I am requesting a full investigation and immediate removal of this account …

**22146925**: true *Purchase on statement* · TF-IDF *Advertising/promotions* · zero-shot *Other features/terms* · RAG *Other features/terms*

> I applied for a home loan and was approved twice. After working with the XXXX XXXX agent for some time, we lost contact, causing me to go into the bank and meet with her twice. She never finished my first loan, which I qualified for based on my credit score and income. After further delay, I went back into the bank and was told the Loan Agent assisting me no longer worked there. I asked to speak with someone about the progress of my poan application, and then I was …

**22151020**: true *Incorrect info on report* · TF-IDF *Closing account* · zero-shot *Other features/terms* · RAG *Other features/terms*

> The main issue is an Inaccurate characterization of account communications as fraud-related ; improper account handling, closure, and downstream reporting impacts I am submitting this complaint regarding CareCredits ( Synchrony ) repeated and inconsistent characterization of my account communications as involving a fraud investigation and alleged unauthorized account activity. Synchronys written CFPB response states that my account was referred for a fraud investigation and implies that I initiated a fraud-related claim involving unauthorized account use or account compromise. I dispute this characterization as inaccurate. At no point did I report …

**23168490**: true *Making payments* · TF-IDF *Incorrect info on report* · zero-shot *Incorrect info on report* · RAG *Incorrect info on report*

> I am filing against XXXX, XXXX XXXX, and Macys/CBNA for inaccurate reporting on my credit reports dated XX/XX/year> ( pages ~11-12 ). Specific inaccuracies : Open accounts with ongoing disputes noted ( Account information disputed by consumer, Consumer disputes this account ). Inaccurate 30-day late payments and other details that have not been corrected despite my previous disputes. The reported information remains wrong and unverifiable. Attached : Report excerpts and evidence. Requested Resolution : Immediate reinvestigation and removal/correction of all inaccurate late payments and account details. …

**23494641**: true *Fees or interest* · TF-IDF *Closing account* · zero-shot *Other features/terms* · RAG *Closing account*

> SCRA benefit request denied/delayed for my American Express credit card account XXXX opened on XX/XX/XXXX. I submitted my request since XX/XX/XXXX I received an email from American Express where they provided a Reference number XXXX. I received an email on XX/XX/XXXX with a different reference number XXXX I received an email on XX/XX/XXXX with a different reference number XXXX American Express sent me an email on XX/XX/XXXX confirming my account ending in XXXX with reference number XXXX no longer qualifies for relief under the SCRA because the account was cancelled. …

**22369149**: true *Other features/terms* · TF-IDF *Purchase on statement* · zero-shot *Making payments* · RAG *Purchase on statement*

> I am submitting this complaint as a formal escalation regarding misapplied and unaccounted payments tied to my cancelled American Express credit card No. XXXX XXXX. This complaint supplements my prior filings and is based on new information provided by American Express in their response dated XXXX XXXX XXXX (Reference No. XXXX), which I am attaching. American Express states that payments in the amounts of USD XXXX (XXXX XXXX XXXX) and USD XXXX (XXXX XXXX XXXX) were processed through XXXX XXXX XXXX XXXX XXXX XXXX and credited to a third party …

**23080234**: true *Purchase on statement* · TF-IDF *Other features/terms* · zero-shot *Other features/terms* · RAG *Other features/terms*

> My XXXX XXXX XXXX managed by XXXX XXXX was migrated to Imprint on XX/XX/year>. XXXX immediately deleted my online portal and transferred all information about my transactions made with the card to Imprint. However, the Final Balance transferred to Imprint on XX/XX/year> only appears on the Imprint online portal as a lump sum balance transfer. I am unable to see any transaction details for the balance transferred. The online virtual assistant for Imprint is unable to provide me with transaction details for the balance of {$350.00} I need to be …

**22641852**: true *Getting a card* · TF-IDF *Purchase on statement* · zero-shot *Other features/terms* · RAG *Purchase on statement*

> Banco Popular de PR states I dont have the extra credit card that shows in XXXX XXXX. The charge on that card that I dont have is {$2700.00} The bank says it doesnt show on their site. …

**22742228**: true *Other features/terms* · TF-IDF *Getting a card* · zero-shot *Fees or interest* · RAG *Fees or interest*

> XXXX changed companies and now they use imprint cards. We tried calling to get new cards they got lost in the mail and they did not tell us and we keep getting interest. …

**22726762**: true *Purchase on statement* · TF-IDF *Other features/terms* · zero-shot *Other features/terms* · RAG *Other features/terms*

> I made a purchase on my synchrony XXXX XXXX card of XXXX, I i tried to do a balanced transfer with my XXXX XXXX credit card but was told by synchrony XXXX XXXX customer service, they would not do a balance transfer, So i decided to take out a personal loan from XXXX XXXX XXXX to pay off synchrony to save an interest. As I did pay synchrony XXXX XXXX card XXXX. After I had paid synchrony XXXX XXXX card off they took the transfer of XXXX, i've been trying …
