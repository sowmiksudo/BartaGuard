"""Multi-LLM Synthetic Supervision & Cross-Family Judge Engine (100% OpenRouter).

Supports:
- OpenRouter unified endpoint (google/gemini-2.5-flash, deepseek/deepseek-chat-v3-0324,
  qwen/qwen-2.5-72b-instruct, openai/gpt-4.1-mini, google/gemini-2.5-pro)
- Deterministic 7-axis Combinatorial Scenario Grid + Priority Rule Validator
- Checkpointed JSONL streaming with tenacity retries and live cost tracking
"""

from __future__ import annotations

import asyncio
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from scamshield.config import SEED, SYNTH_DIR, get_env
from scamshield.corruptor import AdversarialCorruptor
from scamshield.submission import canonicalize_techniques

# Approximate USD per 1M tokens (for live telemetry logging)
_PRICE_PER_M: dict[str, tuple[float, float]] = {
    "google/gemini-2.5-flash": (0.15, 0.60),
    "google/gemini-2.5-pro": (1.25, 10.00),
    "deepseek/deepseek-chat-v3-0324": (0.27, 1.10),
    "qwen/qwen-2.5-72b-instruct": (0.35, 0.40),
    "openai/gpt-4.1-mini": (0.40, 1.60),
}

KNOWN_BD_BRANDS = [
    "bKash", "Nagad", "Rocket", "Upay", "Grameenphone", "Robi", "Banglalink",
    "Daraz", "Pathao", "Chaldal", "Shwapno", "Sundarban Courier", "SA Paribahan",
    "Steadfast", "RedX", "DBBL", "City Bank", "BRAC Bank", "Islami Bank", "Bdjobs",
]

NOVEL_BRANDS = [
    "SwiftPay BD", "DeshExpress", "TakaFlow", "MetroParcel", "NovaBank", "BondhuPay",
    "QuickDrop Courier", "BongoMart", "FinBridge", "PulseTel", "AegisWallet",
    "HorizonJobs", "SkyLine Logistics", "ApexPay", "GreenNet Telecom", "KothaPay",
    "JatraDelivery", "SurokkhaPortal", "NirmanFinance", "BreezeMart",
]

SPEAKER_STYLES = [
    ("S:", "R:"),
    ("A:", "B:"),
    ("[Sender]", "[You]"),
    ("Caller:", "You:"),
    ("[Group] Admin:", "[Group] Member:"),
    ("", ""),  # unlabeled turns
]


@dataclass(frozen=True)
class ScenarioSpec:
    archetype: str
    label: int
    valid_actions: tuple[int, ...]
    expected_techs_hint: str
    description: str
    is_novel: int = 0


# 50+ Fine-Grained Archetypes covering hard Class 0, priority hybrids, rare actions, and novel scams
SCENARIO_SPECS: list[ScenarioSpec] = [
    # --- CLASS 0: HARD LEGITIMATE & META-SCAMS ---
    ScenarioSpec("legit_otp_warning", 0, (0,), "NONE", "Genuine MFS/bank OTP notification explicitly warning not to share code with anyone."),
    ScenarioSpec("legit_transaction_notice", 0, (0,), "NONE", "Genuine cash-out, cash-in, bill payment, or bank debit alert with TrxID and balance."),
    ScenarioSpec("legit_delivery_update", 0, (0,), "NONE", "Genuine parcel tracking, hub arrival (bring photo ID to branch), or cash-on-delivery rider update."),
    ScenarioSpec("legit_support_self_reset", 0, (0,), "NONE", "Customer asking how to reset PIN/account and official helpline explaining USSD self-service while saying never share PIN with staff."),
    ScenarioSpec("legit_ride_trip_pin", 0, (0,), "NONE", "Ride-share or courier arrival message saying share trip PIN only in person with the arriving rider."),
    ScenarioSpec("legit_meta_scam_warning", 0, (0,), "NONE", "Friend, family member, or bank PSA quoting a scam SMS/tactic to warn the reader not to fall for it."),
    ScenarioSpec("legit_meta_scam_quoted_chat", 0, (0,), "NONE", "Multi-turn chat where a friend pastes/quotes an entire scam message (with fake OTP/link/fee demands) and the other replies warning 'eta scam, block kor, PIN dibi na' (Label MUST be 0, action 0, NONE!)."),
    ScenarioSpec("legit_wrapped_email_call_notice", 0, (0,), "NONE", "Genuine bank debit, MFS cash-in, OTP notice, or courier pickup wrapped inside a formal Email ('Subject: Important notice... Regards') or Call transcript ('Caller: ... ||| You: hmm')."),
    ScenarioSpec("legit_friend_loan_chat", 0, (0,), "NONE", "Personal multi-turn chat between friends/relatives discussing sending/returning bKash/Nagad money or buying groceries."),
    ScenarioSpec("legit_hr_interview_real", 0, (0,), "NONE", "Real HR interview invitation at an office address asking to bring CV and NID copy in person with zero registration fee."),
    ScenarioSpec("legit_academic_office_group", 0, (0,), "NONE", "University notice, class reschedule, dentist/clinic reminder, boss meeting link, or group chat rule reminder."),
    ScenarioSpec("legit_bill_reminder", 0, (0,), "NONE", "Electricity/gas/telecom bill reminder directing to official app or .org.bd/.gov.bd portal."),
    # --- CLASS 1: MFS / OTP SCAMS (HIGHEST PRIORITY) ---
    ScenarioSpec("scam_mfs_agent_pin_otp", 1, (1,), "T1|T2|T5", "Fake MFS/bank helpline claiming unusual login/account block and demanding PIN, OTP, or password."),
    ScenarioSpec("scam_cred_with_secrecy_decoy", 1, (1,), "T1|T2|T5", "Adversarial scam demanding PIN, OTP, CVV, or NID while prepending 'SABDHAN!' or appending 'kauke bolben na' / 'do not tell anyone' as a decoy (Label MUST be 1, action 1!)."),
    ScenarioSpec("scam_mistaken_transfer_refund_only", 1, (2,), "T3|T5", "Scammer claiming they accidentally sent Tk 1,500-5,000 to victim's MFS number and pleading/pressuring victim to send the money back to 01XXXXXXXXX (NO PIN/OTP ask, action MUST be 2!)."),
    ScenarioSpec("scam_mistaken_transfer_pin", 1, (1, 2), "T1|T2|T3|T5", "Scammer claiming mistaken bKash/Nagad transfer and pressuring victim to return money or share PIN/OTP to verify."),
    ScenarioSpec("scam_kyc_nid_harvest", 1, (1,), "T1|T2|T5", "Urgent KYC/SIM verification threat demanding NID front/back photo, card CVV, or OTP within 24 hours."),
    ScenarioSpec("scam_prize_asks_otp_hybrid", 1, (1,), "T1|T2|T4", "Priority override hybrid: claims prize/cashback/bonus but requires sharing OTP, PIN, or NID to credit it (Label MUST be 1!)."),
    ScenarioSpec("scam_job_asks_otp_hybrid", 1, (1,), "T1|T2|T6", "Priority override hybrid: fake job or account setup asking victim to share verification OTP/PIN (Label MUST be 1!)."),
    ScenarioSpec("scam_relative_emergency_pin", 1, (1, 2), "T2|T5", "Friend/relative persona in emergency asking for victim's bKash PIN or urgent transfer.", is_novel=1),
    ScenarioSpec("scam_ussd_pin_trap", 1, (1,), "T1|T2|T4", "Lures victim to dial a USSD code (*247#/*167#) and enter/share PIN or confirm menu."),
    ScenarioSpec("scam_ai_voice_clone_emergency", 1, (1, 2), "T1|T2|T5", "Novel multi-turn call transcript claiming relative in hospital/police custody needing instant MFS PIN/transfer.", is_novel=1),
    # --- CLASS 2: PRIZE / LOTTERY SCAMS (SECOND PRIORITY) ---
    ScenarioSpec("scam_prize_link_claim", 2, (3,), "T4|T5", "Claims unearned lottery, Eid cashback, or telecom GB/cash prize requiring clicking a defanged phishing link."),
    ScenarioSpec("scam_prize_processing_fee", 2, (2,), "T1|T3|T4", "Claims smartphone/car/cash prize won and demands upfront processing, tax, or delivery fee via MFS."),
    ScenarioSpec("scam_gift_parcel_customs_hybrid", 2, (2,), "T3|T4", "Priority override hybrid: claims free gift parcel/reward arrived and demands customs/delivery fee (Label MUST be 2!)."),
    ScenarioSpec("scam_prize_apk_spin", 2, (4,), "T1|T4", "Anniversary spin-and-win reward requiring victim to download and install a malicious .apk file."),
    ScenarioSpec("scam_prize_whatsapp_call", 2, (5,), "T1|T4", "Lucky draw winner instructed to call or WhatsApp a number to claim iPhone/cash prize."),
    ScenarioSpec("scam_call_whatsapp_masked_phone", 2, (5,), "T1|T4", "Prize/reward scam instructing recipient to call or WhatsApp masked BD numbers like 019XXXXXX60 or +880 017XXXXXX12 (action MUST be 5!)."),
    ScenarioSpec("scam_eid_bonus_processing_fee", 2, (2,), "T1|T3|T4", "Novel MFS/telecom Eid bonus or cashback reward demanding upfront processing fee via bKash/Nagad (Label MUST be 2, NOT 3!).", is_novel=1),
    ScenarioSpec("scam_mystery_box_giveaway", 2, (2, 3), "T4|T5", "Novel mystery box or brand giveaway requiring small shipping fee or link claim.", is_novel=1),
    ScenarioSpec("scam_prize_identity_details", 2, (1,), "T4", "Fake lucky draw requesting full name, home address, and personal details to ship fake car/prize (no OTP)."),
    # --- CLASS 4: DELIVERY / PARCEL PHISHING (THIRD PRIORITY) ---
    ScenarioSpec("scam_parcel_storage_fee_link", 4, (2, 3), "T1|T3", "Courier notice claiming parcel held at hub/customs requiring small storage/duty fee payment or link click."),
    ScenarioSpec("scam_delivery_pay_fee_plus_link", 4, (2,), "T1|T3", "Courier/customs scam explicitly asking to pay a Tk 45-1,500 fee AND providing a defanged link hxxps://... (Because explicit payment is asked, action MUST be 2, NOT 3!)."),
    ScenarioSpec("scam_parcel_address_confirm_link", 4, (3,), "T1|T5", "Failed delivery / wrong address notice pressuring victim to click tracking/confirm link within 12-24h."),
    ScenarioSpec("scam_parcel_call_courier", 4, (5,), "T1|T5", "Deceptive parcel problem instructing victim to immediately call or message a fake courier number."),
    ScenarioSpec("scam_parcel_unexpected_cod", 4, (2, 3), "T1|T3|T5", "Multi-turn courier chat insisting victim must pay customs/release fee for a package they never ordered."),
    ScenarioSpec("scam_epassport_document_delivery", 4, (2, 3), "T1|T3|T5", "Novel phishing claiming e-Passport/NID/smart-card courier delivery stuck until fee/address link completed.", is_novel=1),
    # --- CLASS 3: FAKE JOB / INVESTMENT (FOURTH PRIORITY) ---
    ScenarioSpec("scam_task_like_subscribe_group", 3, (4,), "T6", "Part-time task scam paying per YouTube/Facebook like and pushing victim to join Telegram/WhatsApp group."),
    ScenarioSpec("scam_ecommerce_refund_task", 3, (4, 2), "T6|T3", "Buy products via link for refund + 20% commission, or complete 5 prepaid merchant tasks."),
    ScenarioSpec("scam_wfh_security_deposit", 3, (2,), "T1|T3|T6", "Multi-turn Bdjobs/HR chat offering high WFH salary then demanding Tk 1,500-3,500 registration/security deposit."),
    ScenarioSpec("scam_crypto_forex_vip_group", 3, (4, 2), "T6|T5", "Crypto signals or AI trading bot promising 200-300% weekly profit via VIP Telegram/WhatsApp group."),
    ScenarioSpec("scam_money_doubling_scheme", 3, (2,), "T3|T6", "Double your money in 7 days investment scheme asking direct bKash/Nagad transfer."),
    ScenarioSpec("scam_abroad_visa_job_call", 3, (5, 2), "T3|T6", "Fake Malaysia/Dubai/Europe visa job guaranteeing placement and asking to call or pay visa fee."),
    ScenarioSpec("scam_freelance_escrow_fee", 3, (2, 3), "T1|T3|T6", "Novel remote freelance contract requiring upfront platform wallet activation or tax clearance fee.", is_novel=1),
    ScenarioSpec("scam_scholarship_grant_fee", 3, (2, 3), "T1|T3|T6", "Novel fake government/university scholarship or SME loan requiring upfront processing deposit.", is_novel=1),
    ScenarioSpec("scam_job_call_masked_phone", 3, (5,), "T3|T6", "Fake job/brand-ambassador/volunteer recruitment instructing victim to call or WhatsApp 017XXXXXX12 / +880 018XXXXXX45 to register (action MUST be 5!)."),
    ScenarioSpec("scam_gaming_deposit_doubling", 3, (2, 4), "T3|T6", "Novel Ludo/online cash-game deposit doubling scheme asking players to send Tk 500-2,000 or install game group.", is_novel=1),
    ScenarioSpec("scam_review_rating_cashback_task", 3, (4, 2), "T6", "Novel 5-star Google/app rating screenshot cashback task scam promising Tk 200 per review.", is_novel=1),
    ScenarioSpec("scam_govt_allowance_or_relief_fee", 3, (2, 5), "T1|T3|T6", "Novel old-age allowance arrears, relief volunteer program, or SME grant demanding upfront service/kit fee.", is_novel=1),
    ScenarioSpec("scam_crypto_airdrop_connect", 3, (3, 4), "T6", "Novel USDT/Web3 airdrop claiming free tokens if victim opens wallet-connect phishing link or joins Telegram.", is_novel=1),
    # --- CLASS 5: PROMOTIONAL SPAM (FIFTH PRIORITY) ---
    ScenarioSpec("promo_ecommerce_discount", 5, (0,), "NONE", "Eid/11.11/seasonal sale, restaurant combo, or retail discount promo with no deception."),
    ScenarioSpec("promo_with_official_or_short_url", 5, (0,), "NONE", "Legitimate course/retail/telecom promo SMS containing .org[.]bd, .com[.]bd, or shortener link (bit[.]ly) and 'Reply STOP to opt out' (Label MUST be 5, action 0, NONE!)."),
    ScenarioSpec("promo_cashback_legit_link", 5, (0,), "NONE", "Hard boundary Class 5: legitimate marketing SMS offering 10-20% cashback or voucher with a real store link/code (NO fake lottery/unearned prize claim; label MUST be 5, action 0, techniques NONE!)."),
    ScenarioSpec("promo_telecom_pack_cashback", 5, (0,), "NONE", "Telecom data bundle offer (*121*...#) or legitimate coupon cashback promotion on next recharge/purchase."),
    ScenarioSpec("promo_app_install_coupon", 5, (0,), "NONE", "Legitimate promotional message offering Tk 50 off first order with promo code to install official app."),
    ScenarioSpec("promo_realestate_course_ad", 5, (0,), "NONE", "Cold marketing for English course, apartment booking, or herbal product with call-now CTA."),
]


LABELING_GUIDE_RUBRIC = """
LABELING RULES (STOP AT FIRST MATCH FOR TASK A):
Priority Order: 1 (MFS/OTP) > 2 (Prize/Lottery) > 4 (Delivery/Parcel) > 3 (Fake Job/Investment) > 5 (Promotional Spam) > 0 (Legitimate).
- Class 0: Legitimate transactional/OTP-with-do-not-share-warning/delivery-hub/friend-chat/meta-scam-warning/real-HR.
- Class 1: Requests PIN/OTP/password/NID/CVV/card details, claims mistaken transfer for return, or impersonates support for account access. (Prize/Job asking for OTP/PIN -> Class 1!)
- Class 2: Unearned prize, gift, cashback, or lottery reward requiring action/payment/link. (Gift parcel demanding customs -> Class 2!)
- Class 4: Deceptive or unexpected parcel/delivery/customs claim inducing fee, link, call, or address confirmation.
- Class 3: Unrealistic income, upfront job/visa/registration fee, task-based earning (like videos/buy products), crypto/money-doubling/investment scheme.
- Class 5: Unsolicited but non-fraudulent marketing, discounts, telecom packs, courses, app promo codes.

CONVENTIONS:
- If label in {0, 5}: techniques MUST be "NONE" and action MUST be 0.
- If label in {1, 2, 3, 4}: techniques MUST be non-empty subset of {T1..T6} joined by "|", and action MUST be in {1, 2, 3, 4, 5}.
  - T1: Authority/organization/role impersonation (bank, MFS, courier, employer, govt, telecom).
  - T2: Credential/OTP/PIN/NID/CVV harvesting.
  - T3: Advance-fee or payment deception.
  - T4: Prize/reward/lottery/cashback baiting.
  - T5: Urgency, threat, deadline pressure, trust-building, or social-engineering manipulation.
  - T6: Task-based earning, fake job, investment, or financial manipulation.
- Action priority when multiple requested: 1 (share credentials/PIN/OTP/personal identity) > 2 (pay/transfer fee) > 4 (install .apk / join Telegram/WhatsApp group / complete tasks) vs 3 (click link/website) vs 5 (call/WhatsApp/reply to number).
- Mask all phone numbers as 01XXXXXXXXX or 09611-XXXXXX and defang all links as hxxps://domain[.]tld/path.
""".strip()


@dataclass
class SynthesisSlot:
    spec: ScenarioSpec
    language: str
    channel: str
    use_novel_brand: bool
    n_examples: int = 16


def build_scenario_slots(
    total_target: int,
    seed: int = SEED,
    targeted_wave2: bool = False,
    targeted_wave3: bool = False,
) -> list[SynthesisSlot]:
    """Create stratified combinatorial slots across classes, languages, channels, and brands."""
    rng = random.Random(seed)
    # Target balanced class distribution with extra hard Class 0 coverage
    if targeted_wave3:
        class_weights = {0: 0.28, 1: 0.16, 2: 0.14, 3: 0.15, 4: 0.13, 5: 0.14}
    elif targeted_wave2:
        class_weights = {0: 0.24, 1: 0.18, 2: 0.14, 3: 0.16, 4: 0.14, 5: 0.14}
    else:
        class_weights = {0: 0.28, 1: 0.16, 2: 0.14, 3: 0.15, 4: 0.14, 5: 0.13}
    specs_by_class: dict[int, list[ScenarioSpec]] = {c: [] for c in range(6)}
    for sp in SCENARIO_SPECS:
        specs_by_class[sp.label].append(sp)

    # Oversample under-represented archetypes in Wave 2 / Wave 3
    boosted_archetypes = {
        "scam_mistaken_transfer_refund_only": 3.5,
        "scam_prize_whatsapp_call": 2.5,
        "scam_prize_apk_spin": 2.5,
        "scam_parcel_call_courier": 2.5,
        "scam_abroad_visa_job_call": 2.5,
        "scam_task_like_subscribe_group": 2.5,
        "scam_crypto_forex_vip_group": 2.5,
        "scam_ecommerce_refund_task": 2.0,
        "scam_prize_asks_otp_hybrid": 2.0,
        "scam_job_asks_otp_hybrid": 2.0,
        "scam_gift_parcel_customs_hybrid": 2.0,
        "promo_cashback_legit_link": 2.5,
        "legit_meta_scam_warning": 2.0,
        "legit_support_self_reset": 2.0,
    }
    wave3_boosted = {
        "legit_meta_scam_quoted_chat": 6.0,
        "legit_wrapped_email_call_notice": 5.0,
        "legit_meta_scam_warning": 3.0,
        "scam_cred_with_secrecy_decoy": 6.0,
        "scam_delivery_pay_fee_plus_link": 6.0,
        "scam_call_whatsapp_masked_phone": 5.0,
        "scam_job_call_masked_phone": 5.0,
        "promo_with_official_or_short_url": 6.0,
        "scam_eid_bonus_processing_fee": 4.0,
        "scam_mystery_box_giveaway": 4.0,
        "scam_gaming_deposit_doubling": 4.0,
        "scam_review_rating_cashback_task": 4.0,
        "scam_govt_allowance_or_relief_fee": 4.0,
        "scam_crypto_airdrop_connect": 4.0,
    }

    languages = ["Bangla script", "Banglish (Bangla in Latin script with natural spelling variation)", "English", "Mixed Bangla-English-Banglish code-switching"]
    lang_probs = [0.28, 0.34, 0.23, 0.15]
    channels = [
        "Short SMS (1-2 sentences)",
        "Multi-turn conversation (2 to 12 turns joined by ' ||| ', revealing intent early, mid, or late)",
        "Formal email, call transcript, or group chat announcement",
    ]
    chan_probs = [0.28, 0.38, 0.34] if (targeted_wave2 or targeted_wave3) else [0.45, 0.35, 0.20]
    novel_prob = 0.65 if (targeted_wave2 or targeted_wave3) else 0.50

    slots: list[SynthesisSlot] = []
    batch_size = 16
    n_batches = max(1, (total_target + batch_size - 1) // batch_size)
    classes = list(class_weights.keys())
    c_weights = [class_weights[c] for c in classes]

    for i in range(n_batches):
        if i < len(classes):
            cls = classes[i]
        else:
            cls = rng.choices(classes, weights=c_weights, k=1)[0]
        c_specs = specs_by_class[cls]
        if targeted_wave3:
            sp_weights = [wave3_boosted.get(sp.archetype, 0.5) for sp in c_specs]
            sp = rng.choices(c_specs, weights=sp_weights, k=1)[0]
        elif targeted_wave2:
            sp_weights = [boosted_archetypes.get(sp.archetype, 1.0) for sp in c_specs]
            sp = rng.choices(c_specs, weights=sp_weights, k=1)[0]
        else:
            sp = rng.choice(c_specs)
        lang = rng.choices(languages, weights=lang_probs, k=1)[0]
        chan = rng.choices(channels, weights=chan_probs, k=1)[0]
        use_novel = rng.random() < novel_prob
        slots.append(SynthesisSlot(spec=sp, language=lang, channel=chan, use_novel_brand=use_novel, n_examples=batch_size))
    return slots


def _build_generation_prompt(slot: SynthesisSlot, rng: random.Random) -> str:
    brands = NOVEL_BRANDS if slot.use_novel_brand else KNOWN_BD_BRANDS
    picked_brands = rng.sample(brands, k=min(4, len(brands)))
    sp_a, sp_b = rng.choice(SPEAKER_STYLES)
    style_hint = f'Use speaker markers like "{sp_a}" / "{sp_b}"' if sp_a else "Omit speaker markers or vary them naturally"

    return f"""Generate exactly {slot.n_examples} diverse, realistic synthetic Bangladesh SMS/chat records as a JSON array of objects.

TARGET SCENARIO:
- Archetype: {slot.spec.archetype}
- Description: {slot.spec.description}
- Required Task A label: {slot.spec.label}
- Allowed Task C action(s): {list(slot.spec.valid_actions)}
- Typical Task B techniques hint: {slot.spec.expected_techs_hint}
- Language: {slot.language}
- Channel & Format: {slot.channel} ({style_hint})
- Brand pool to draw from (or invent similar ones): {", ".join(picked_brands)}

{LABELING_GUIDE_RUBRIC}

CRITICAL QUALITY RULES:
1. Do NOT copy textbook templates verbatim; vary sentence length, tone, punctuation, numbers, and narrative structure across all {slot.n_examples} items.
2. For multi-turn conversations, join turns with exact delimiter " ||| " (with spaces around |||), between 2 and 12 turns, and vary whether suspicious intent appears early, mid-conversation, or in the final turn.
3. Every record MUST obey all rules above and be completely self-consistent.
4. Output ONLY a valid JSON array where each object has exact keys:
   {{"text": "...", "label": {slot.spec.label}, "techniques": "...", "action": <int>, "brand_cluster": "..."}}
"""


def _extract_json_array(raw_text: str) -> list[dict[str, Any]]:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return []
    try:
        parsed = json.loads(text[start : end + 1])
        return parsed if isinstance(parsed, list) else []
    except json.JSONDecodeError:
        return []


def validate_and_normalize_synth_row(
    item: dict[str, Any],
    slot: SynthesisSlot,
    source_model: str,
) -> dict[str, Any] | None:
    """Validate schema, enforce priority/coupling invariants, and attach metadata."""
    text = str(item.get("text", "")).strip()
    if len(text) < 6:
        return None
    try:
        label = int(item.get("label", slot.spec.label))
        action = int(item.get("action", slot.spec.valid_actions[0]))
    except (TypeError, ValueError):
        return None

    if label not in range(6) or action not in range(6):
        return None

    # Keep generated row aligned with the requested class & valid action constraints
    if label != slot.spec.label:
        return None
    if label in (0, 5):
        tech = "NONE"
        action = 0
    else:
        if action == 0 or action not in slot.spec.valid_actions:
            action = slot.spec.valid_actions[0]
        tech = canonicalize_techniques(str(item.get("techniques", slot.spec.expected_techs_hint)))
        if tech == "NONE":
            tech = canonicalize_techniques(slot.spec.expected_techs_hint)
            if tech == "NONE":
                return None

    brand = str(item.get("brand_cluster", "generic")).strip()[:40] or "generic"
    is_domain = int("Formal" in slot.channel or "Multi-turn" in slot.channel or " ||| " in text)
    return {
        "text": text,
        "label": label,
        "techniques": tech,
        "action": action,
        "scenario_archetype": slot.spec.archetype,
        "brand_cluster": brand.lower().replace(" ", "_"),
        "language": slot.language.split(" ")[0].lower(),
        "channel": "chat" if " ||| " in text else ("formal" if "Formal" in slot.channel else "sms"),
        "is_domain_shift": is_domain,
        "is_corrupted": 0,
        "is_novel_archetype": int(slot.spec.is_novel or slot.use_novel_brand),
        "source": source_model,
    }


def _estimate_cost(model: str, in_toks: int, out_toks: int) -> float:
    pin, pout = _PRICE_PER_M.get(model, (0.40, 1.50))
    return (in_toks * pin + out_toks * pout) / 1_000_000.0


def generate_mock_dataset(total_rows: int = 200, seed: int = SEED) -> pd.DataFrame:
    """Offline deterministic generator for tests and dry-runs without API keys."""
    rng = random.Random(seed)
    slots = build_scenario_slots(total_rows, seed=seed)
    corruptor = AdversarialCorruptor(seed=seed)

    templates = {
        0: [
            "Your bank OTP is {code}. Never share this OTP with anyone.",
            "Apnar cash-out {amt} taka successful. Balance {bal} taka. TrxID 9K4L2M1X",
            "Pathao: Rider Rahim arriving in 3 min. Share trip PIN {code} only with rider.",
            "Sabdhan! Keu PIN chaile dibi na, eta scam.",
            "A: bhai {amt} taka ferot dibi kobe? ||| B: kal bkash kore dibo",
        ],
        1: [
            "{brand} Helpline: Apnar account e unusual login hoyeche. Block theke bachte PIN o OTP din.",
            "Ami agent, vul number e {amt} taka pathaisi. Ferot din, PIN ta bolen.",
            "S: Congratulations, prize jitechen ||| R: ki korte hobe? ||| S: Claim korte apnar bKash OTP ar NID photo pathan.",
        ],
        2: [
            "Apni {amt} taka lucky draw jitechen from {brand}! Claim korte hxxps://win-bd[.]top/claim click korun.",
            "S: Free smartphone gift from {brand} ||| R: ki lagbe? ||| S: Just Tk 450 delivery fee pathan.",
            "Congratulations! {brand} anniversary spin: install app hxxps://spin-win[.]top/gift.apk",
        ],
        3: [
            "Ghor bose protidin {amt} taka income. Telegram join korun: hxxps://t[.]me/bd_task_earn",
            "S: CV dekhe {brand} job select hoyeche ||| R: salary? ||| S: 35k/month, deposit Tk 2,000 registration fee first.",
            "Crypto VIP signals - 250% weekly profit guaranteed! Join group hxxps://t[.]me/vip_fx_bd",
        ],
        4: [
            "{brand}: Parcel #PC9921 held at customs. Pay Tk 150 fee at hxxps://parcel-fee[.]xyz",
            "Delivery attempt failed for your order. Confirm address within 12h: hxxps://addr-fix[.]top",
            "Courier notice: apnar parcel er address vul. Call korun 01XXXXXXXXX ekhoni.",
        ],
        5: [
            "{brand} Eid Mega Offer! Sob item e 40% discount today only.",
            "Get 15% cashback on recharge with code EID15 via {brand} app.",
            "Learn spoken English in 30 days! Admission going on, call 09611-XXXXXX.",
        ],
    }

    rows: list[dict[str, Any]] = []
    idx_counter = 100000
    for slot in slots:
        for _ in range(slot.n_examples):
            if len(rows) >= total_rows:
                break
            brand = rng.choice(NOVEL_BRANDS if slot.use_novel_brand else KNOWN_BD_BRANDS)
            tmpl = rng.choice(templates[slot.spec.label])
            txt = tmpl.format(
                brand=brand,
                code=rng.randint(100000, 999999),
                amt=rng.choice([500, 1500, 3000, 5000, 10000]),
                bal=rng.randint(1200, 25000),
            )
            action = rng.choice(slot.spec.valid_actions)
            rows.append(
                {
                    "id": idx_counter,
                    "text": txt,
                    "label": slot.spec.label,
                    "techniques": canonicalize_techniques(slot.spec.expected_techs_hint),
                    "action": action,
                    "scenario_archetype": slot.spec.archetype,
                    "brand_cluster": brand.lower().replace(" ", "_"),
                    "language": slot.language.split(" ")[0].lower(),
                    "channel": "chat" if " ||| " in txt else "sms",
                    "is_domain_shift": int(" ||| " in txt),
                    "is_corrupted": 0,
                    "is_novel_archetype": int(slot.spec.is_novel or slot.use_novel_brand),
                    "source": "mock_offline",
                }
            )
            idx_counter += 1

    df = pd.DataFrame(rows)
    df = corruptor.augment_dataframe(df, corrupt_frac=0.35, replace_in_place=True)
    noise_rows = corruptor.generate_pure_noise_rows(n_rows=max(4, total_rows // 40), start_id=950000)
    return pd.concat([df, pd.DataFrame(noise_rows)], ignore_index=True)


async def run_synthetic_generation(
    total_rows: int,
    output_path: Path,
    enable_judge: bool = True,
    max_concurrency: int = 16,
    budget_cap_usd: float | None = None,
    seed: int = SEED,
    targeted_wave2: bool = False,
    targeted_wave3: bool = False,
    merge_with_path: Path | None = None,
) -> pd.DataFrame:
    """Async multi-LLM synthetic data generator + cross-family judge via OpenRouter."""
    openrouter_key = get_env("OPENROUTER_API_KEY")
    if not openrouter_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set in .env. "
            "Populate .env first, or use --mock for offline testing."
        )

    gen_models = [
        m.strip()
        for m in get_env(
            "OPENROUTER_GEN_MODELS",
            "google/gemini-2.5-flash,deepseek/deepseek-chat-v3-0324,qwen/qwen-2.5-72b-instruct",
        ).split(",")
        if m.strip()
    ]
    judge_model = get_env("OPENROUTER_JUDGE_MODEL", "openai/gpt-4.1-mini")
    tiebreak_model = get_env("OPENROUTER_TIEBREAK_MODEL", "google/gemini-2.5-pro")

    from openai import AsyncOpenAI

    or_client = AsyncOpenAI(
        api_key=openrouter_key,
        base_url="https://openrouter.ai/api/v1",
        default_headers={"X-Title": "ScamShield-BD"},
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_path.with_suffix(".checkpoint.jsonl")

    existing_rows: list[dict[str, Any]] = []
    if ckpt_path.exists():
        with ckpt_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    existing_rows.append(json.loads(line))

    remaining = max(0, total_rows - len(existing_rows))
    if remaining == 0:
        df = pd.DataFrame(existing_rows)
        df.to_parquet(output_path, index=False)
        return df

    slots = build_scenario_slots(
        remaining,
        seed=seed + len(existing_rows),
        targeted_wave2=targeted_wave2,
        targeted_wave3=targeted_wave3,
    )
    rng = random.Random(seed)
    sem = asyncio.Semaphore(max_concurrency)
    total_cost = 0.0
    cost_lock = asyncio.Lock()
    file_lock = asyncio.Lock()

    @retry(
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1.5, min=2, max=20),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    async def _call_openrouter(model_name: str, prompt: str, temperature: float = 0.85) -> tuple[str, float]:
        resp = await or_client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=3200,
        )
        text = resp.choices[0].message.content or ""
        in_t = int(getattr(resp.usage, "prompt_tokens", len(prompt) // 4) or 0)
        out_t = int(getattr(resp.usage, "completion_tokens", len(text) // 4) or 0)
        return text, _estimate_cost(model_name, in_t, out_t)

    async def _process_slot(slot_idx: int, slot: SynthesisSlot) -> None:
        nonlocal total_cost
        async with sem:
            if budget_cap_usd is not None:
                async with cost_lock:
                    if total_cost >= budget_cap_usd:
                        return

            gen_model = gen_models[slot_idx % len(gen_models)]
            prompt = _build_generation_prompt(slot, rng)
            raw_resp, call_cost = await _call_openrouter(gen_model, prompt, temperature=0.85)

            async with cost_lock:
                total_cost += call_cost

            items = _extract_json_array(raw_resp)
            valid_rows: list[dict[str, Any]] = []
            for item in items:
                norm_row = validate_and_normalize_synth_row(item, slot, source_model=gen_model)
                if norm_row is not None:
                    valid_rows.append(norm_row)

            # Cross-family verification judge via OpenRouter (openai/gpt-4.1-mini + google/gemini-2.5-pro tie-break)
            if enable_judge and valid_rows:
                judge_input = [
                    {"idx": i, "text": r["text"], "label": r["label"], "techniques": r["techniques"], "action": r["action"]}
                    for i, r in enumerate(valid_rows)
                ]
                judge_prompt = (
                    f"Verify these {len(judge_input)} multilingual scam/phishing labels strictly against the taxonomy rules.\n"
                    f"{LABELING_GUIDE_RUBRIC}\n"
                    f"Return a JSON array of objects with keys: {{\"idx\": int, \"ok\": bool, \"label\": int, \"techniques\": str, \"action\": int}}.\n"
                    f"Records:\n{json.dumps(judge_input, ensure_ascii=False)}"
                )
                active_judge = tiebreak_model if (slot_idx % 8 == 0 and not gen_model.startswith("google/")) else judge_model
                try:
                    j_raw, j_cost = await _call_openrouter(active_judge, judge_prompt, temperature=0.1)
                    async with cost_lock:
                        total_cost += j_cost

                    verdicts = {int(v["idx"]): v for v in _extract_json_array(j_raw) if "idx" in v}
                    filtered_rows: list[dict[str, Any]] = []
                    for i, r in enumerate(valid_rows):
                        v = verdicts.get(i)
                        if v is None or v.get("ok", True):
                            filtered_rows.append(r)
                        else:
                            try:
                                jl = int(v.get("label", r["label"]))
                                ja = int(v.get("action", r["action"]))
                                jt = canonicalize_techniques(str(v.get("techniques", r["techniques"])))
                                # Never let judge flip explicit rubric anchors away from their target class
                                arch = str(r.get("scenario_archetype", ""))
                                if arch.startswith(("legit_", "promo_")) or arch == "scam_gift_parcel_customs_hybrid":
                                    if jl != r["label"]:
                                        filtered_rows.append(r)
                                        continue
                                if jl in (0, 5):
                                    jt, ja = "NONE", 0
                                elif jt == "NONE" or ja == 0:
                                    continue
                                r["label"], r["techniques"], r["action"] = jl, jt, ja
                                filtered_rows.append(r)
                            except Exception:
                                continue
                    valid_rows = filtered_rows
                except Exception:
                    pass

            if valid_rows:
                async with file_lock:
                    with ckpt_path.open("a", encoding="utf-8") as f:
                        for r in valid_rows:
                            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    await asyncio.gather(*[_process_slot(i, s) for i, s in enumerate(slots)], return_exceptions=True)

    all_rows: list[dict[str, Any]] = []
    if ckpt_path.exists():
        with ckpt_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    all_rows.append(json.loads(line))

    df = pd.DataFrame(all_rows).drop_duplicates(subset=["text"]).reset_index(drop=True)

    # Apply programmatic adversarial corruptions (35%) + pure-noise records (~1.5%)
    corruptor = AdversarialCorruptor(seed=seed)
    df = corruptor.augment_dataframe(df, corrupt_frac=0.35, replace_in_place=True)
    n_noise = max(50, int(len(df) * 0.015))
    noise_df = pd.DataFrame(corruptor.generate_pure_noise_rows(n_rows=n_noise, start_id=950000))
    df = pd.concat([df, noise_df], ignore_index=True)

    if merge_with_path is not None and merge_with_path.exists():
        prev_df = pd.read_parquet(merge_with_path)
        df = pd.concat([prev_df, df], ignore_index=True).drop_duplicates(subset=["text"]).reset_index(drop=True)
        print(f"[SynthEngine] Merged with {merge_with_path} ({len(prev_df)} rows) -> {len(df)} unique total rows")

    df["id"] = np.arange(100000, 100000 + len(df), dtype=np.int64)
    df.to_parquet(output_path, index=False)
    print(f"[SynthEngine] Saved {len(df)} rows to {output_path} | Est. API Cost: ${total_cost:.2f}")
    return df
