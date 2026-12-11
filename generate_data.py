"""Generate realistic sample and hand-labeled test CSV datasets in data/."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"

SAMPLE_TICKETS: list[dict[str, str]] = [
    # First 5 diverse tickets across fintech, fast food, and e-commerce for instant demo
    {
        "id": "10482",
        "subject": "Charged twice for March subscription",
        "body": "Hi, I was charged twice for my March subscription ($29.99 x 2). Please refund one payment today, this is urgent. Order #10482",
    },
    {
        "id": "FF-204",
        "subject": "Missing burgers and cold fries in delivery",
        "body": "We just received our family dinner order #FF-204 and two double cheeseburgers are completely missing, plus the fries arrived ice cold. Please fix this tonight.",
    },
    {
        "id": "EC-319",
        "subject": "Checkout page crashes with 500 error",
        "body": "CRITICAL: Whenever any customer on our store clicks 'Place Order', the checkout page crashes with HTTP 500 Internal Server Error. Zero orders are going through!",
    },
    {
        "id": "FIN-411",
        "subject": "Unauthorized login from unknown device",
        "body": "URGENT SECURITY ISSUE: I got an alert that someone logged into my fintech wallet from another country and tried to change my email! Freeze my account immediately.",
    },
    {
        "id": "EC-505",
        "subject": "Love the new gift boxes - quick question",
        "body": "Thanks so much for the super fast delivery on my last order! Quick question: do you offer custom gift notes for holiday orders next month?",
    },
    # Additional 30 realistic tickets across fast food, e-commerce, and fintech (35 total)
    {
        "id": "FF-205",
        "subject": "Promo code BOGO50 charged full price",
        "body": "I applied the BOGO50 coupon in the burger app before paying, yet my credit card was billed the full $34.80. Please refund the $17.40 difference.",
    },
    {
        "id": "FF-206",
        "subject": "Driver left order at wrong building",
        "body": "The courier marked my taco combo delivered, but the photo shows an apartment building across the street. My lunch break ends in 15 minutes.",
    },
    {
        "id": "FF-207",
        "subject": "Mobile ordering app freezes on Apple Pay",
        "body": "Every time I tap Apple Pay on iOS 18 in your drive-thru app, the spinner freezes forever and never submits the order.",
    },
    {
        "id": "FF-208",
        "subject": "Cannot reset password for rewards account",
        "body": "I clicked 'Forgot Password' three times on my fast food rewards account and no reset email arrives in my inbox or spam folder.",
    },
    {
        "id": "FF-209",
        "subject": "Allergen info for crispy chicken sandwich",
        "body": "Hello! Could you let me know if your crispy chicken sandwich is fried in peanut oil or soybean oil? No rush, asking before next weekend.",
    },
    {
        "id": "FF-210",
        "subject": "Wrong drink size and no sauces included",
        "body": "Order #FF-210 came with a small soda instead of large and none of the 4 ranch sauces I paid extra for were in the bag.",
    },
    {
        "id": "FF-211",
        "subject": "Pending charge still showing after cancelled pickup",
        "body": "I cancelled my breakfast pickup order 4 days ago because the store ran out of hashbrowns, but the $14.20 charge is still posted on my card.",
    },
    {
        "id": "FF-212",
        "subject": "Rewards QR scanner crashes camera on Android",
        "body": "Opening the scan-to-earn tab in the rewards app immediately crashes the app with 'Camera service failed' on Pixel 9.",
    },
    {
        "id": "FF-213",
        "subject": "Update phone number for 2FA rewards login",
        "body": "I got a new phone number and need to update it on my account so I can receive SMS login codes.",
    },
    {
        "id": "FF-214",
        "subject": "Amazing service at the downtown branch!",
        "body": "Just wanted to give a huge shoutout to the evening crew at 5th Street! Food was piping hot and the drive-thru moved super fast.",
    },
    {
        "id": "EC-320",
        "subject": "Package delivered damaged and wet",
        "body": "My ceramic coffee mug set arrived with the cardboard box crushed and soaked, and two mugs are shattered inside. Order #EC-320.",
    },
    {
        "id": "EC-321",
        "subject": "Need VAT invoice PDF for company expense",
        "body": "Hi team, could you please send an itemized PDF invoice with our company tax ID for order #EC-321 placed last Tuesday?",
    },
    {
        "id": "EC-322",
        "subject": "Tracking stuck on 'Label Created' for 6 days",
        "body": "My winter boots order #EC-322 has been stuck on 'Shipping Label Created' since Monday with zero carrier movement. Can you check with the warehouse?",
    },
    {
        "id": "EC-323",
        "subject": "Wishlist heart button unresponsive on Safari",
        "body": "Clicking the heart icon to save sneakers to my wishlist does nothing in Safari on macOS. Works fine in Chrome though.",
    },
    {
        "id": "EC-324",
        "subject": "Return refund not received after 12 days",
        "body": "Tracking shows my returned jacket reached your warehouse 12 days ago, but I still haven't received my $145 refund. Please process it soon.",
    },
    {
        "id": "EC-325",
        "subject": "Locked out of account after password change",
        "body": "I updated my password yesterday and now every login attempt says 'Account temporarily locked'. I need to download my warranty receipt today.",
    },
    {
        "id": "EC-326",
        "subject": "Wrong shoe size delivered",
        "body": "I ordered size 10 running shoes (Order #EC-326) and received size 8.5 in the box. How do I swap these?",
    },
    {
        "id": "EC-327",
        "subject": "Search filter resets when sorting by price",
        "body": "Minor bug: when I filter jackets by size M and then select 'Price: Low to High', the size filter clears automatically.",
    },
    {
        "id": "EC-328",
        "subject": "Bulk discount inquiry for corporate merch",
        "body": "Hi! Our startup is planning to order 150 branded hoodies next quarter. Do you offer volume pricing and custom embroidery?",
    },
    {
        "id": "EC-329",
        "subject": "OVERCHARGED $240 FOR CANCELLED ORDER!!",
        "body": "THIS IS RIDICULOUS! I cancelled order #EC-329 within two minutes and you STILL billed my Visa $240! Refund this right now or I am filing a chargeback!",
    },
    {
        "id": "FIN-412",
        "subject": "ACH wire transfer stuck in pending for 4 days",
        "body": "My $4,500 payroll transfer has been stuck in 'Pending Verification' since Monday morning. Our vendor deadline is today—please release or explain immediately.",
    },
    {
        "id": "FIN-413",
        "subject": "KYC document upload keeps rejecting clear passport",
        "body": "I uploaded a sharp photo of my passport three times for identity verification and keep getting 'Invalid image format' even though it is JPEG.",
    },
    {
        "id": "FIN-414",
        "subject": "Entire mobile banking app down - Error 503",
        "body": "Nobody in our office can open the mobile app or web dashboard right now—all endpoints return 503 Service Unavailable. Is there a major outage?",
    },
    {
        "id": "FIN-415",
        "subject": "Monthly statement fee charged on free tier",
        "body": "My account is supposed to be on the zero-fee checking plan, but I noticed a $12 maintenance fee deducted on the 1st. Please review and credit it.",
    },
    {
        "id": "FIN-416",
        "subject": "Enable authenticator app instead of SMS 2FA",
        "body": "Can you help me switch my two-factor authentication from SMS to Google Authenticator? I travel internationally often.",
    },
    {
        "id": "FIN-417",
        "subject": "Card declined at grocery store despite $2,100 balance",
        "body": "My debit card was declined twice at checkout today even though my checking balance is over $2,100 and travel mode is off. Very frustrating!",
    },
    {
        "id": "FIN-418",
        "subject": "API webhook firing duplicate payout events",
        "body": "Bug report: our production webhook endpoint is receiving two identical 'payout.completed' JSON payloads 200ms apart for every single transaction.",
    },
    {
        "id": "FIN-419",
        "subject": "Suggestion: add round-up savings buckets",
        "body": "Love using your app! Would be awesome if you could add automatic spare-change round-ups into separate savings goal buckets in a future update.",
    },
    {
        "id": "FIN-420",
        "subject": "Close secondary savings vault and update email",
        "body": "Hello, please help me update my primary email address on file to alex.morgan@example.com after closing my old vault.",
    },
    {
        "id": "FIN-421",
        "subject": "International wire fee higher than quoted",
        "body": "Your fee estimator showed $15 for a EUR transfer, but my receipt billed $35 in wire fees. Can someone from billing check and adjust the difference?",
    },
]


LABELED_TEST_SET: list[dict[str, str]] = [
    # 1-4: Billing -> Payments team
    {
        "id": "TEST-01",
        "subject": "Charged twice for annual pro plan",
        "body": "I was billed $199 twice within 30 seconds for my annual fintech subscription! Please refund the duplicate $199 charge today, this is urgent.",
        "expected_category": "Billing",
        "expected_priority": "P2",
        "expected_team": "Payments team",
    },
    {
        "id": "TEST-02",
        "subject": "Need itemized tax invoice for order #EC-881",
        "body": "Hello, could you send a PDF invoice showing GST breakdown for order #EC-881 from last week? Needed for monthly bookkeeping.",
        "expected_category": "Billing",
        "expected_priority": "P3",
        "expected_team": "Payments team",
    },
    {
        "id": "TEST-03",
        "subject": "Double-billed at drive-thru mobile pickup",
        "body": "Your burger app charged my card twice ($24.50 twice) for one pickup order #FF-712 today. I need the extra charge refunded immediately!",
        "expected_category": "Billing",
        "expected_priority": "P2",
        "expected_team": "Payments team",
    },
    {
        "id": "TEST-04",
        "subject": "Incorrect $18 late fee on zero-balance account",
        "body": "My statement shows an $18 late fee even though my autopay cleared on time. Please inspect the billing ledger and reverse the fee.",
        "expected_category": "Billing",
        "expected_priority": "P3",
        "expected_team": "Payments team",
    },
    # 5-8: Bug report -> Engineering
    {
        "id": "TEST-05",
        "subject": "Complete outage: checkout fails with 500 error",
        "body": "CRITICAL OUTAGE: Production checkout is completely down across web and mobile—every payment attempt crashes with 500 Internal Server Error!",
        "expected_category": "Bug report",
        "expected_priority": "P1",
        "expected_team": "Engineering",
    },
    {
        "id": "TEST-06",
        "subject": "Mobile banking app crashes immediately on launch",
        "body": "CRITICAL BUG: Since this morning's release, the entire mobile banking app crashes on startup for all iOS users—nobody can access funds or transfers.",
        "expected_category": "Bug report",
        "expected_priority": "P1",
        "expected_team": "Engineering",
    },
    {
        "id": "TEST-07",
        "subject": "Cart quantity stepper broken on Firefox",
        "body": "Hi, when using Firefox on desktop, clicking the '+' button in the shopping cart increases the number visually but reverts back on refresh.",
        "expected_category": "Bug report",
        "expected_priority": "P3",
        "expected_team": "Engineering",
    },
    {
        "id": "TEST-08",
        "subject": "Minor alignment glitch in dark mode footer",
        "body": "Just a tiny UI bug to report: in dark mode on the fast food menu page, the footer links overlap slightly by a few pixels on narrow screens.",
        "expected_category": "Bug report",
        "expected_priority": "P4",
        "expected_team": "Engineering",
    },
    # 9-12: Account -> Account Support
    {
        "id": "TEST-09",
        "subject": "Account hacked and unauthorized transfers initiated",
        "body": "SECURITY EMERGENCY! Someone bypassed my login, changed my recovery phone, and is draining my wallet right now! Lock my account immediately!",
        "expected_category": "Account",
        "expected_priority": "P1",
        "expected_team": "Account Support",
    },
    {
        "id": "TEST-10",
        "subject": "Locked out of merchant account before payroll",
        "body": "My account got locked after a password reset and I urgently need access today to approve vendor payouts before 5 PM.",
        "expected_category": "Account",
        "expected_priority": "P2",
        "expected_team": "Account Support",
    },
    {
        "id": "TEST-11",
        "subject": "2FA SMS verification code not arriving",
        "body": "I am trying to sign into my e-commerce account to check my order history, but the 6-digit SMS verification code never arrives.",
        "expected_category": "Account",
        "expected_priority": "P3",
        "expected_team": "Account Support",
    },
    {
        "id": "TEST-12",
        "subject": "Update email address on profile",
        "body": "Hello, I changed jobs and would like to update my account login email from old@example.com to new@example.com.",
        "expected_category": "Account",
        "expected_priority": "P3",
        "expected_team": "Account Support",
    },
    # 13-16: Order/Delivery -> Operations
    {
        "id": "TEST-13",
        "subject": "Entire office catering lunch missing - meeting now",
        "body": "Our $280 catering order #FF-909 was marked delivered 20 minutes ago but nothing arrived at reception! We have 25 guests waiting right now, urgent!",
        "expected_category": "Order/Delivery",
        "expected_priority": "P2",
        "expected_team": "Operations",
    },
    {
        "id": "TEST-14",
        "subject": "Wrong jacket size delivered in package",
        "body": "I ordered a medium denim jacket in order #EC-541, but received an XL inside the parcel. Please let me know how to exchange it.",
        "expected_category": "Order/Delivery",
        "expected_priority": "P3",
        "expected_team": "Operations",
    },
    {
        "id": "TEST-15",
        "subject": "Courier forgot fries and milkshake",
        "body": "Got my burger combo (#FF-332) just now, and both the medium fries and chocolate shake are missing from the sealed bag.",
        "expected_category": "Order/Delivery",
        "expected_priority": "P3",
        "expected_team": "Operations",
    },
    {
        "id": "TEST-16",
        "subject": "Package stuck in transit for 5 days",
        "body": "Tracking for order #EC-612 hasn't moved from the regional hub in 5 days. Could your shipping team check with the carrier?",
        "expected_category": "Order/Delivery",
        "expected_priority": "P3",
        "expected_team": "Operations",
    },
    # 17-20: Other -> General Support
    {
        "id": "TEST-17",
        "subject": "Vegan menu options and store hours",
        "body": "Hi! Do your downtown burger locations serve vegan patties, and what time do you open on Sundays?",
        "expected_category": "Other",
        "expected_priority": "P4",
        "expected_team": "General Support",
    },
    {
        "id": "TEST-18",
        "subject": "Thank you for the awesome packaging!",
        "body": "Just wanted to say thank you—my skincare order arrived early and the eco-friendly packaging looked wonderful. Keep up the great work!",
        "expected_category": "Other",
        "expected_priority": "P4",
        "expected_team": "General Support",
    },
    {
        "id": "TEST-19",
        "subject": "Feature suggestion: export CSV budgets",
        "body": "It would be nice if your personal finance dashboard let users export monthly spending categories to CSV in a future release.",
        "expected_category": "Other",
        "expected_priority": "P4",
        "expected_team": "General Support",
    },
    {
        "id": "TEST-20",
        "subject": "Bulk gift card inquiry for holiday party",
        "body": "Hello, we are interested in buying 50 digital gift cards for our staff holiday party next month. Who can share options?",
        "expected_category": "Other",
        "expected_priority": "P4",
        "expected_team": "General Support",
    },
]


def generate_datasets(output_dir: Path = DATA_DIR) -> tuple[Path, Path]:
    """Write sample_tickets.csv (35 rows) and labeled_test_set.csv (20 rows)."""
    output_dir.mkdir(parents=True, exist_ok=True)

    sample_path = output_dir / "sample_tickets.csv"
    test_path = output_dir / "labeled_test_set.csv"

    sample_df = pd.DataFrame(SAMPLE_TICKETS, columns=["id", "subject", "body"])
    sample_df.to_csv(sample_path, index=False, encoding="utf-8")

    test_df = pd.DataFrame(
        LABELED_TEST_SET,
        columns=[
            "id",
            "subject",
            "body",
            "expected_category",
            "expected_priority",
            "expected_team",
        ],
    )
    test_df.to_csv(test_path, index=False, encoding="utf-8")

    return sample_path, test_path


if __name__ == "__main__":
    samples_file, test_file = generate_datasets()
    print(f"Generated {len(SAMPLE_TICKETS)} sample tickets -> {samples_file}")
    print(f"Generated {len(LABELED_TEST_SET)} labeled test tickets -> {test_file}")
