"""Generates a deliberately messy customer_orders.csv for the demo task."""
from __future__ import annotations

import csv
import random
from datetime import date, timedelta
from pathlib import Path

DEMO_TASK = ("Analyze the customer_orders.csv file, identify data-quality problems, clean the data, "
             "create a DuckDB database, generate SQL analytics, and produce an HTML report.")

PRODUCTS = {"Laptop": 1199.0, "Monitor": 249.99, "Keyboard": 79.5, "Mouse": 29.99, "Headset": 89.0,
            "Webcam": 64.5, "Dock": 189.0, "USB-C Cable": 14.99}
COUNTRIES = ["United States", "Canada", "Germany", "United Kingdom", "France", "Japan"]
STATUSES = ["delivered", "shipped", "processing", "cancelled", "returned"]
FIRST = ["Ana", "Ben", "Chen", "Dara", "Eli", "Fatima", "Gus", "Hana", "Ivan", "Jade", "Kofi", "Lena",
         "Marco", "Nia", "Omar", "Priya", "Quinn", "Rosa", "Sam", "Tara"]
LAST = ["Lopez", "Smith", "Wang", "Okafor", "Müller", "Dubois", "Sato", "Patel", "Novak", "Kim"]


def make_orders(path: str | Path, n: int = 600, seed: int = 7) -> Path:
    rng = random.Random(seed)
    customers = []
    for cid in range(1001, 1121):
        f, l = rng.choice(FIRST), rng.choice(LAST)
        customers.append((f"C{cid}", f"{f} {l}", f"{f.lower()}.{l.lower()}{cid % 97}@example.com",
                          rng.choice(COUNTRIES)))
    rows = []
    start = date(2025, 1, 1)
    for i in range(n):
        cid, name, email, country = rng.choice(customers)
        prod = rng.choice(list(PRODUCTS))
        qty = rng.choices([1, 2, 3, 4, 5], [50, 25, 12, 8, 5])[0]
        price = PRODUCTS[prod]
        d = start + timedelta(days=rng.randrange(0, 330))
        rows.append({"order_id": f"ORD-{20000 + i}", "customer_id": cid, "customer_name": name,
                     "email": email, "country": country, "order_date": d.isoformat(), "product": prod,
                     "quantity": str(qty), "unit_price": f"{price:.2f}",
                     "status": rng.choices(STATUSES, [60, 15, 10, 9, 6])[0]})

    # ---- inject data-quality problems (counts are deterministic for the seed)
    def pick(k):
        return rng.sample(range(len(rows)), k)

    for i in pick(18):
        rows[i]["email"] = ""                                   # missing emails
    for i in pick(6):
        rows[i]["email"] = rows[i]["email"].replace("@", "_at_")  # invalid emails
    for i in pick(9):
        rows[i]["quantity"] = rng.choice(["-1", "-2", "0"])     # invalid quantities
    for i in pick(7):
        rows[i]["unit_price"] = ""                              # missing prices
    for i in pick(10):
        rows[i]["unit_price"] = "$" + rows[i]["unit_price"]     # currency-formatted prices
    for i in pick(8):
        d = date.fromisoformat(rows[i]["order_date"])
        rows[i]["order_date"] = d.strftime("%m/%d/%Y")          # inconsistent date format
    for i in pick(4):
        rows[i]["order_date"] = rng.choice(["2025-02-30", "not a date", ""])  # invalid dates
    for i in pick(3):
        rows[i]["order_date"] = "2031-06-15"                    # future dates
    for i in pick(25):
        c = rows[i]["country"]
        rows[i]["country"] = rng.choice([c.upper(), c.lower(), f" {c} ", {"United States": "USA",
                                         "United Kingdom": "UK"}.get(c, c.upper())])
    for i in pick(12):
        rows[i]["status"] = rng.choice(["Delivered", "SHIPPED", "delivred", " processing"])
    for i in pick(5):
        rows[i]["customer_name"] = "  " + rows[i]["customer_name"] + " "
    dups = [dict(rows[i]) for i in pick(15)]                    # exact duplicate rows
    near = []
    for i in pick(6):                                           # same order_id, different data
        r = dict(rows[i])
        r["status"] = "shipped" if r["status"] != "shipped" else "delivered"
        near.append(r)
    rows += dups + near
    rng.shuffle(rows)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path
