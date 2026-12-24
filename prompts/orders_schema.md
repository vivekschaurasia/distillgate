# Orders Schema Card — `ops`

This is the schema description shown to the text-to-SQL model when the
router picks `sql_lookup`. It must stay in sync with
`docker/orders_schema.sql`. Facts come from `prompts/world_brief.md`.

**Rules for the generated SQL**
- Read-only. `SELECT` only — no `INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `GRANT`, `COPY`.
- Query the `ops` schema only. Never `chunks`, never `pg_catalog`, never `information_schema`.
- One statement. No semicolon-chaining, no CTE that writes.
- Always `LIMIT` (default 100) unless the query is an aggregate.
- Money is `numeric`, not float. Timestamps are `timestamptz`, UTC.
- If the question cannot be answered from these tables, return nothing and refuse — do not invent a column.

---

## `ops.products`
| column | type | notes |
|---|---|---|
| `sku` | text PK | `KS-KIT-2041`, `KS-AUD-7733`. Lines: `KIT`, `AUD`, `SMT`, `PER` |
| `name` | text | |
| `product_line` | text | `kitchen` \| `audio` \| `smart_home` \| `personal_care` |
| `unit_price_usd` | numeric(10,2) | |
| `hygiene_sealed` | boolean | true for personal-care items that cannot be returned once opened |
| `discontinued` | boolean | |

## `ops.customers`
| column | type | notes |
|---|---|---|
| `customer_id` | text PK | `CUST-004821` |
| `region` | text | `US` \| `UK` \| `EU` |
| `country` | text | `US` \| `GB` \| `DE` \| `FR` \| `NL` |
| `kestrel_plus` | boolean | $39/yr: free express, 3-year warranty, 60-day returns |
| `joined_at` | date | |

## `ops.orders`
| column | type | notes |
|---|---|---|
| `order_id` | text PK | `KS-ORD-104312` |
| `customer_id` | text FK | → `ops.customers` |
| `region` | text | `US` \| `UK` \| `EU` |
| `status` | text | `placed` \| `packed` \| `shipped` \| `delivered` \| `returned` \| `cancelled` |
| `placed_at` | timestamptz | always set |
| `shipped_at` | timestamptz | null until shipped |
| `delivered_at` | timestamptz | null until delivered |
| `total_usd` | numeric(10,2) | items + shipping |
| `shipping_fee_usd` | numeric(10,2) | 0 when free; $5.95 standard under $50; $12.95 express |
| `shipping_tier` | text | `standard` \| `express` |
| `payment_method` | text | `card` \| `paypal` \| `apple_pay` \| `google_pay` |

Timeline is constrained: `placed_at <= shipped_at <= delivered_at`.
`shipped`/`delivered`/`returned` rows always have the matching date.

## `ops.order_items`
| column | type | notes |
|---|---|---|
| `order_id` | text FK | PK part 1 |
| `line_no` | int | PK part 2, starts at 1 |
| `sku` | text FK | → `ops.products` |
| `qty` | int | |
| `unit_price_usd` | numeric(10,2) | price at time of order, may differ from catalogue |

## `ops.returns`
| column | type | notes |
|---|---|---|
| `return_id` | text PK | `KS-RET-00417` |
| `order_id` | text FK | |
| `sku` | text FK | |
| `qty` | int | |
| `reason` | text | `faulty` \| `changed_mind` \| `wrong_item` \| `damaged_in_transit` \| `late_delivery` |
| `opened` | boolean | drives the 15% restocking fee |
| `status` | text | `requested` \| `approved` \| `rejected` \| `refunded` |
| `requested_at` / `received_at` / `refunded_at` | timestamptz | |
| `refund_usd` | numeric(10,2) | |
| `restocking_fee_usd` | numeric(10,2) | always 0 when `reason = 'faulty'` |

## `ops.inventory`
| column | type | notes |
|---|---|---|
| `sku` | text FK | PK part 1 |
| `warehouse` | text | `US-EAST` \| `UK-MID` \| `EU-CENTRAL`, PK part 2 |
| `qty_on_hand` | int | |
| `reorder_at` | int | threshold |
| `updated_at` | timestamptz | |

## Views
- `ops.order_summary` — one row per order with `kestrel_plus`, `line_count`, `unit_count`.
- `ops.inventory_status` — inventory joined to product, with `needs_reorder`.

---

## Worked examples

```sql
-- Where is order KS-ORD-104312?
SELECT order_id, status, placed_at, shipped_at, delivered_at
FROM ops.orders WHERE order_id = 'KS-ORD-104312';
```

```sql
-- How many EU orders were returned last month?
SELECT count(*) FROM ops.orders
WHERE region = 'EU' AND status = 'returned'
  AND placed_at >= date_trunc('month', now()) - interval '1 month'
  AND placed_at <  date_trunc('month', now());
```

```sql
-- Top 5 SKUs by units sold, delivered orders only
SELECT i.sku, p.name, sum(i.qty) AS units
FROM ops.order_items i
JOIN ops.orders o   ON o.order_id = i.order_id
JOIN ops.products p ON p.sku = i.sku
WHERE o.status = 'delivered'
GROUP BY i.sku, p.name
ORDER BY units DESC
LIMIT 5;
```

```sql
-- Which SKUs need reordering in the UK warehouse?
SELECT sku, name, qty_on_hand, reorder_at
FROM ops.inventory_status
WHERE warehouse = 'UK-MID' AND needs_reorder
ORDER BY qty_on_hand
LIMIT 100;
```

```sql
-- Average refund on opened, non-faulty returns (the 15% fee case)
SELECT round(avg(refund_usd), 2) AS avg_refund,
       round(avg(restocking_fee_usd), 2) AS avg_fee
FROM ops.returns
WHERE opened AND reason <> 'faulty' AND status = 'refunded';
```

## Out of scope for `sql_lookup`
Policy wording ("can I return an opened blender?") is `rag_search`, not SQL.
The database holds *what happened*; the corpus holds *what the rules are*.
A question needing both is `rag_search` with the order facts injected.
