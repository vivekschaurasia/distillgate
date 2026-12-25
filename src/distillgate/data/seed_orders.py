"""Seed the `ops` schema that `sql_lookup` queries.

    uv run python -m distillgate.data.seed_orders              # full seed
    uv run python -m distillgate.data.seed_orders --limit 200  # smoke mode
    uv run python -m distillgate.data.seed_orders --check      # verify, write nothing

Deterministic by construction: one seed drives every random choice and the
clock is pinned to AS_OF, so two runs produce byte-identical rows. That is
what lets `make data` be reproducible and what lets a sql_lookup eval set
have fixed expected answers.

Idempotent: truncates and reinserts. Never appends.

Facts must agree with prompts/world_brief.md. Column list must agree with
docker/orders_schema.sql and prompts/orders_schema.md.
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import psycopg

from distillgate.config import get_settings

# The constants below are the dataset definition, not tunables: they mirror
# docker/orders_schema.sql and prompts/world_brief.md, and changing any of them
# changes the seeded rows. They stay in code on purpose. Only the DSN comes
# from settings.

# Pinned "now". Moving this changes every date in the seed, so treat it as
# part of the dataset version, not as a thing to refresh casually.
AS_OF = datetime(2026, 12, 1, tzinfo=UTC)
HISTORY_DAYS = 540  # ~18 months of order history

DEFAULT_SEED = 1337
N_PRODUCTS_PER_LINE = 15
N_CUSTOMERS = 400
N_ORDERS = 2_000

REGIONS = ("US", "UK", "EU")
REGION_WEIGHTS = (0.62, 0.21, 0.17)
REGION_COUNTRIES = {"US": ["US"], "UK": ["GB"], "EU": ["DE", "FR", "NL"]}
REGION_WAREHOUSE = {"US": "US-EAST", "UK": "UK-MID", "EU": "EU-CENTRAL"}

STATUSES = ("placed", "packed", "shipped", "delivered", "returned", "cancelled")
STATUS_WEIGHTS = (0.04, 0.04, 0.09, 0.69, 0.09, 0.05)

PAYMENT_METHODS = ("card", "paypal", "apple_pay", "google_pay")
PAYMENT_WEIGHTS = (0.58, 0.22, 0.12, 0.08)

RETURN_REASONS = ("faulty", "changed_mind", "wrong_item", "damaged_in_transit", "late_delivery")
RETURN_WEIGHTS = (0.26, 0.44, 0.12, 0.13, 0.05)

RESTOCKING_RATE = 0.15  # opened + not faulty, per the world brief
FREE_SHIPPING_OVER = 50.00
STANDARD_FEE = 5.95
EXPRESS_FEE = 12.95

LINES: dict[str, tuple[str, list[str], tuple[float, float]]] = {
    # product_line: (sku code, name pool, price range)
    "kitchen": (
        "KIT",
        [
            "Countertop Blender",
            "Immersion Blender",
            "Electric Kettle",
            "Gooseneck Kettle",
            "Burr Coffee Grinder",
            "Blade Coffee Grinder",
            "Compact Air Fryer",
            "Dual-Basket Air Fryer",
            "Milk Frother",
            "Food Processor",
            "Stand Mixer",
            "Rice Cooker",
            "Espresso Machine",
            "Toaster Oven",
            "Sous Vide Stick",
        ],
        (24.0, 329.0),
    ),
    "audio": (
        "AUD",
        [
            "Portable Bluetooth Speaker",
            "Waterproof Shower Speaker",
            "Party Bluetooth Speaker",
            "Over-Ear Headphones",
            "Noise-Cancelling Headphones",
            "Studio Monitor Headphones",
            "Compact Soundbar",
            "Soundbar with Subwoofer",
            "Desktop Speakers",
            "Bookshelf Speaker Pair",
            "Wireless Earbuds",
            "Sport Earbuds",
            "Turntable Preamp",
            "USB Microphone",
            "Headphone Amplifier",
        ],
        (29.0, 449.0),
    ),
    "smart_home": (
        "SMT",
        [
            "Smart Thermostat",
            "Thermostat Room Sensor",
            "Door Contact Sensor",
            "Window Sensor Pack",
            "Motion Sensor",
            "Smart Plug",
            "Outdoor Smart Plug",
            "Smart Power Strip",
            "Water Leak Sensor",
            "Smart Light Switch",
            "Smart Dimmer",
            "Door Chime",
            "Hub Bridge",
            "Temperature Sensor Pack",
            "Smart Lock Keypad",
        ],
        (18.0, 269.0),
    ),
    "personal_care": (
        "PER",
        [
            "Rotary Electric Shaver",
            "Foil Electric Shaver",
            "Beard Trimmer",
            "Hair Clipper Set",
            "Ionic Hair Dryer",
            "Compact Travel Hair Dryer",
            "Diffuser Hair Dryer",
            "Sonic Electric Toothbrush",
            "Kids Electric Toothbrush",
            "Water Flosser",
            "Facial Cleansing Brush",
            "Nose and Ear Trimmer",
            "Hair Straightener",
            "Curling Wand",
            "Body Groomer",
        ],
        (19.0, 189.0),
    ),
}


@dataclass(frozen=True)
class Product:
    sku: str
    name: str
    line: str
    price: float
    hygiene_sealed: bool
    discontinued: bool


def money(value: float) -> float:
    return round(value + 1e-9, 2)


def build_products(rng: random.Random) -> list[Product]:
    products: list[Product] = []
    for line, (code, names, (lo, hi)) in LINES.items():
        used: set[int] = set()
        for i in range(N_PRODUCTS_PER_LINE):
            while True:
                num = rng.randint(1000, 9999)
                if num not in used:
                    used.add(num)
                    break
            products.append(
                Product(
                    sku=f"KS-{code}-{num}",
                    name=names[i % len(names)],
                    line=line,
                    price=money(rng.uniform(lo, hi)),
                    # Anything that touches skin is unreturnable once opened.
                    hygiene_sealed=(line == "personal_care" and rng.random() < 0.8),
                    discontinued=(rng.random() < 0.08),
                )
            )
    return products


def build_customers(rng: random.Random) -> list[tuple]:
    rows = []
    for i in range(1, N_CUSTOMERS + 1):
        region = rng.choices(REGIONS, REGION_WEIGHTS)[0]
        country = rng.choice(REGION_COUNTRIES[region])
        joined = (AS_OF - timedelta(days=rng.randint(30, 2600))).date()
        rows.append(
            (
                f"CUST-{i:06d}",
                region,
                country,
                rng.random() < 0.18,  # Kestrel Plus penetration
                joined,
            )
        )
    return rows


def build_orders(
    rng: random.Random, products: list[Product], customers: list[tuple], n_orders: int
):
    """Return (orders, order_items, returns)."""
    orders, items, returns = [], [], []
    by_sku = {p.sku: p for p in products}
    sellable = [p for p in products if not p.discontinued]
    return_seq = 0

    for n in range(1, n_orders + 1):
        cust = customers[rng.randrange(len(customers))]
        customer_id, region, _country, plus, _joined = cust
        order_id = f"KS-ORD-{100_000 + n}"

        placed_at = AS_OF - timedelta(
            days=rng.randint(0, HISTORY_DAYS),
            hours=rng.randint(0, 23),
            minutes=rng.randint(0, 59),
        )

        # ---- lines -------------------------------------------------
        n_lines = rng.choices((1, 2, 3, 4), (0.58, 0.26, 0.11, 0.05))[0]
        chosen = rng.sample(sellable, n_lines)
        subtotal = 0.0
        order_items = []
        for line_no, product in enumerate(chosen, start=1):
            qty = rng.choices((1, 2, 3), (0.82, 0.14, 0.04))[0]
            # Price at time of order drifts from the catalogue price.
            unit = money(product.price * rng.uniform(0.9, 1.0))
            subtotal += unit * qty
            order_items.append((order_id, line_no, product.sku, qty, unit))
        subtotal = money(subtotal)

        # ---- shipping ----------------------------------------------
        express = plus or rng.random() < 0.12
        tier = "express" if express else "standard"
        if tier == "express":
            fee = 0.0 if plus else EXPRESS_FEE
        else:
            fee = 0.0 if subtotal >= FREE_SHIPPING_OVER else STANDARD_FEE
        total = money(subtotal + fee)

        # ---- status and timeline -----------------------------------
        status = rng.choices(STATUSES, STATUS_WEIGHTS)[0]
        # An order placed two days ago cannot already be delivered-and-returned.
        age_days = (AS_OF - placed_at).days
        if age_days < 3 and status in ("delivered", "returned"):
            status = "shipped" if age_days >= 1 else "packed"
        if age_days > 30 and status in ("placed", "packed"):
            status = "delivered"

        shipped_at = delivered_at = None
        if status in ("shipped", "delivered", "returned"):
            lead = 1 if tier == "express" else rng.randint(1, 3)
            shipped_at = placed_at + timedelta(days=lead, hours=rng.randint(0, 12))
        if status in ("delivered", "returned"):
            if shipped_at is None:
                raise ValueError("Delivered order must have a shipping timestamp")

            transit = rng.randint(1, 3) if tier == "express" else rng.randint(2, 7)

            delivered_at = shipped_at + timedelta(days=transit, hours=rng.randint(0, 20))
            if delivered_at > AS_OF:
                delivered_at = AS_OF - timedelta(hours=rng.randint(1, 48))
                if delivered_at < shipped_at:
                    delivered_at = shipped_at + timedelta(hours=6)

        orders.append(
            (
                order_id,
                customer_id,
                region,
                status,
                placed_at,
                shipped_at,
                delivered_at,
                total,
                money(fee),
                tier,
                rng.choices(PAYMENT_METHODS, PAYMENT_WEIGHTS)[0],
            )
        )
        items.extend(order_items)

        # ---- returns ------------------------------------------------
        wants_return = status == "returned" or (
            status == "delivered" and delivered_at is not None and rng.random() < 0.05
        )
        if not wants_return:
            continue

        if delivered_at is None:
            raise ValueError("Returned order must have a delivery timestamp")

        line = order_items[rng.randrange(len(order_items))]
        _oid, _ln, sku, qty, unit = line
        product = by_sku[sku]
        reason = rng.choices(RETURN_REASONS, RETURN_WEIGHTS)[0]
        opened = reason in ("faulty", "damaged_in_transit") or rng.random() < 0.55
        window = 60 if plus else 30
        requested_at = delivered_at + timedelta(
            days=rng.randint(1, window), hours=rng.randint(0, 23)
        )
        if requested_at > AS_OF:
            requested_at = AS_OF - timedelta(hours=rng.randint(1, 72))
            if requested_at < delivered_at:
                requested_at = delivered_at + timedelta(hours=4)

        goods = money(unit * qty)

        refund: float | None

        # Hygiene rule: opened personal care cannot come back unless faulty.
        if product.hygiene_sealed and opened and reason != "faulty":
            rstatus, fee_usd, refund = "rejected", 0.0, 0.0
            received_at = refunded_at = None
        else:
            fee_usd = money(goods * RESTOCKING_RATE) if (opened and reason != "faulty") else 0.0
            refund = money(goods - fee_usd)
            roll = rng.random()
            if status == "returned" or roll < 0.7:
                rstatus = "refunded"
                received_at = requested_at + timedelta(days=rng.randint(2, 9))
                refunded_at = received_at + timedelta(days=rng.randint(1, 5))
                if refunded_at > AS_OF:
                    rstatus, refunded_at = "approved", None
                    if received_at > AS_OF:
                        received_at = None
                        rstatus = "requested"
                    refund = None if rstatus != "refunded" else refund
            elif roll < 0.9:
                rstatus, received_at, refunded_at = (
                    "approved",
                    (requested_at + timedelta(days=rng.randint(1, 6))),
                    None,
                )
                if received_at > AS_OF:
                    received_at, rstatus = None, "requested"
                refund = None
            else:
                rstatus, received_at, refunded_at, refund = "requested", None, None, None

        return_seq += 1
        returns.append(
            (
                f"KS-RET-{return_seq:05d}",
                order_id,
                sku,
                qty,
                reason,
                opened,
                rstatus,
                requested_at,
                received_at,
                refunded_at,
                refund,
                fee_usd,
            )
        )

    return orders, items, returns


def build_inventory(rng: random.Random, products: list[Product]) -> list[tuple]:
    rows = []
    for p in products:
        for warehouse in ("US-EAST", "UK-MID", "EU-CENTRAL"):
            base = 0 if p.discontinued else rng.randint(0, 420)
            rows.append(
                (
                    p.sku,
                    warehouse,
                    base,
                    rng.choice((10, 20, 20, 35, 50)),
                    AS_OF - timedelta(hours=rng.randint(0, 72)),
                )
            )
    return rows


def seed(dsn: str, n_orders: int, rng_seed: int, dry_run: bool = False) -> dict[str, int]:
    rng = random.Random(rng_seed)
    products = build_products(rng)
    customers = build_customers(rng)
    orders, items, returns = build_orders(rng, products, customers, n_orders)
    inventory = build_inventory(rng, products)

    counts = {
        "products": len(products),
        "customers": len(customers),
        "orders": len(orders),
        "order_items": len(items),
        "returns": len(returns),
        "inventory": len(inventory),
    }
    if dry_run:
        return counts

    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute("""
            TRUNCATE ops.returns, ops.order_items, ops.orders,
                     ops.inventory, ops.customers, ops.products CASCADE
        """)
        cur.executemany(
            "INSERT INTO ops.products (sku, name, product_line, unit_price_usd,"
            " hygiene_sealed, discontinued) VALUES (%s,%s,%s,%s,%s,%s)",
            [(p.sku, p.name, p.line, p.price, p.hygiene_sealed, p.discontinued) for p in products],
        )
        cur.executemany(
            "INSERT INTO ops.customers (customer_id, region, country, kestrel_plus,"
            " joined_at) VALUES (%s,%s,%s,%s,%s)",
            customers,
        )
        cur.executemany(
            "INSERT INTO ops.orders (order_id, customer_id, region, status, placed_at,"
            " shipped_at, delivered_at, total_usd, shipping_fee_usd, shipping_tier,"
            " payment_method) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            orders,
        )
        cur.executemany(
            "INSERT INTO ops.order_items (order_id, line_no, sku, qty, unit_price_usd)"
            " VALUES (%s,%s,%s,%s,%s)",
            items,
        )
        cur.executemany(
            "INSERT INTO ops.returns (return_id, order_id, sku, qty, reason, opened,"
            " status, requested_at, received_at, refunded_at, refund_usd,"
            " restocking_fee_usd) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            returns,
        )
        cur.executemany(
            "INSERT INTO ops.inventory (sku, warehouse, qty_on_hand, reorder_at,"
            " updated_at) VALUES (%s,%s,%s,%s,%s)",
            inventory,
        )
        conn.commit()
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description="Seed the ops (orders) schema.")
    ap.add_argument(
        "--limit",
        type=int,
        default=N_ORDERS,
        help=f"number of orders to generate (default {N_ORDERS})",
    )
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument(
        "--check", action="store_true", help="build the rows and print counts, write nothing"
    )
    ap.add_argument("--dsn", default=None, help="default: DATABASE_URL from .env")
    args = ap.parse_args()

    dsn = args.dsn
    if dsn is None:
        database_url = get_settings().database_url
        dsn = database_url.get_secret_value() if database_url is not None else None

    if not args.check and not dsn:
        raise SystemExit("DATABASE_URL is not set and --dsn was not given")

    counts = seed(dsn or "", args.limit, args.seed, dry_run=args.check)
    verb = "would insert" if args.check else "inserted"
    for table, n in counts.items():
        print(f"{verb:>13}  {n:>6,}  ops.{table}")


if __name__ == "__main__":
    main()
