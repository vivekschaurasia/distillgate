# World Brief — Kestrel Supply Co.

Every document you generate must be consistent with the facts below.
Never invent facts that contradict them. If a detail is not specified
here, you may invent it, but keep it plausible and reuse it consistently.

## The company
Kestrel Supply Co. is an online-only retailer of small household
electronics. Founded 2016. No physical stores. Customer support is
chat and email only, 7am-9pm local time, no phone line.

## Product lines
1. Kitchen — blenders, kettles, coffee grinders, air fryers
2. Audio — bluetooth speakers, over-ear headphones, soundbars
3. Smart home — thermostats, door sensors, smart plugs
4. Personal care — electric shavers, hair dryers, electric toothbrushes

SKU format: KS-<LINE>-<4 digits>, e.g. KS-KIT-2041, KS-AUD-7733.

## Regions served
- US (default policies below)
- UK
- EU (Germany, France, Netherlands)
No other regions. No shipping to PO boxes.

## Core policies — treat as fixed facts
- Returns: 30 days from delivery, US. UK and EU: 14 days statutory
  withdrawal plus 16 goodwill days, so 30 days in practice.
- Unopened items: full refund, free return label.
- Opened items: full refund minus a 15% restocking fee, EXCEPT when
  faulty, in which case no fee applies in any region.
- Personal care items that have touched skin cannot be returned once
  opened, for hygiene reasons, unless faulty.
- Warranty: 2 years, all lines, all regions. Extended to 3 years for
  Kestrel Plus members.
- Shipping: standard free over $50 (£45 / €50). Below that, $5.95.
  Express is $12.95 and is free for Kestrel Plus members.
- Kestrel Plus: $39/year. Free express shipping, 3-year warranty,
  early access to sales, 60-day return window instead of 30.
- Payment: cards, PayPal, Apple Pay, Google Pay. No cash on delivery,
  no bank transfer, no cryptocurrency.
- Refunds are issued to the original payment method within 5 business
  days of the return being received.

## What Kestrel does NOT do
No installation services, no repairs outside warranty, no trade or
B2B accounts, no price matching, no gift wrapping, no financing or
credit. Support cannot give medical, legal, or financial advice, and
cannot discuss competitors' products or prices.

## Internal data the company tracks
Orders: order_id, customer_id, region, status, placed_at, shipped_at,
delivered_at, total_usd. Status is one of: placed, packed, shipped,
delivered, returned, cancelled.
Inventory: sku, warehouse (US-EAST, UK-MID, EU-CENTRAL), qty_on_hand.

## Tone
Plain, factual, customer-facing help-centre prose. No marketing fluff.
