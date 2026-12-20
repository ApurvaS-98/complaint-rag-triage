"""The 8 issue labels and their one-line descriptions, shared by every approach.

Descriptions are built from the CFPB's own sub-issues for each issue (most common first),
counted on credit card complaints in the TRAINING date range only (2025-07-01 .. 2026-03-17).
"""

ISSUES: dict[str, str] = {
    "Problem with a purchase shown on your statement":
        "the company isn't resolving a dispute about a purchase; charged for something the consumer "
        "did not buy; overcharged for a purchase",
    "Other features, terms, or problems":
        "rewards problems, customer service, balance transfers, privacy, add-on products, arbitration, "
        "cash advances, convenience checks, or any other problem",
    "Fees or interest":
        "problems with fees (late, annual, other); charged too much interest; unexpected interest rate increase",
    "Getting a credit card":
        "card opened without the consumer's consent or knowledge; application denied; sent a card never "
        "applied for; application delays; problems getting a working replacement card",
    "Closing your account":
        "the company closed the account; the consumer can't close the account",
    "Problem when making payments":
        "problems during the payment process; bill never received or didn't know a payment was due",
    "Incorrect information on your report":
        "account status incorrect on a credit report (e.g. late payments); account information incorrect; "
        "information belongs to someone else; old or missing information",
    "Advertising and marketing, including promotional offers":
        "didn't receive advertised or promotional terms (bonuses, offers, promotional rates); confusing or "
        "misleading advertising",
}

ISSUE_NAMES: list[str] = list(ISSUES)
INVALID = "INVALID"   # prediction label for any LLM output that isn't exactly one of the 8 issues
