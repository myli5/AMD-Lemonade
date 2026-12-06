"""Generate a small, verifiable sample dataset (unit conversions) for testing the pipeline end to end."""
import json
import random
import sys
from pathlib import Path

CONVERSIONS = [
    ("kilometers", "miles", lambda v: v * 0.621371),
    ("miles", "kilometers", lambda v: v / 0.621371),
    ("kilograms", "pounds", lambda v: v * 2.20462),
    ("pounds", "kilograms", lambda v: v / 2.20462),
    ("Celsius", "Fahrenheit", lambda v: v * 9 / 5 + 32),
    ("Fahrenheit", "Celsius", lambda v: (v - 32) * 5 / 9),
    ("meters", "feet", lambda v: v * 3.28084),
    ("feet", "meters", lambda v: v / 3.28084),
    ("liters", "gallons", lambda v: v * 0.264172),
    ("inches", "centimeters", lambda v: v * 2.54),
]
TEMPLATES = [
    "Convert {v} {a} to {b}.",
    "How many {b} is {v} {a}?",
    "{v} {a} in {b}?",
    "What is {v} {a} expressed in {b}?",
    "Please convert {v} {a} into {b}.",
]


def main(out: str = "data/sample/unit_conversions.jsonl", n: int = 800, seed: int = 7) -> None:
    rng = random.Random(seed)
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for _ in range(n):
            a, b, fn = rng.choice(CONVERSIONS)
            v = rng.choice([rng.randint(1, 500), round(rng.uniform(0.5, 250), 1)])
            q = rng.choice(TEMPLATES).format(v=v, a=a, b=b)
            ans = f"{fn(v):.2f} {b}"
            fh.write(json.dumps({"messages": [{"role": "user", "content": q},
                                              {"role": "assistant", "content": ans}]}) + "\n")
    print(f"wrote {n} examples to {path}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
