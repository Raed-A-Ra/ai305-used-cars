"""Call both API endpoints with a few example cars and print the answers.

Usage:  python scripts/test_endpoints.py [base_url]     (default http://localhost:8000)
Uses only the standard library, so it runs without installing anything.
"""
import json
import sys
import urllib.error
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"


def call(method, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def show(title, method, path, body=None):
    status, out = call(method, path, body)
    print(f"\n=== {title}\n{method} {path} -> HTTP {status}")
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return status, out


camry = {"Make": "Toyota", "Type": "Camry", "Year": 2018, "Origin": "Saudi", "Color": "White",
         "Options": "Full", "Engine_Size": 2.5, "Fuel_Type": "Gas", "Mileage": 90000, "Region": "Riyadh"}
hilux = {"Make": "Toyota", "Type": "Hilux", "Year": 2012, "Origin": "Saudi", "Color": "White",
         "Options": "Standard", "Engine_Size": 2.7, "Fuel_Type": "Gas", "Mileage": 250000, "Region": "Jeddah"}

checks = []
checks.append(show("health check", "GET", "/")[0] == 200)

s, out = show("price: 2018 Camry Full, 90k km", "POST", "/predict/price", {**camry, "Gear_Type": "Automatic"})
checks.append(s == 200 and 20_000 < out["predicted_price_sar"] < 200_000)

s, out = show("price: Land Cruiser, engine size unknown", "POST", "/predict/price",
              {**camry, "Type": "Land Cruiser", "Engine_Size": None, "Year": 2020, "Mileage": 40000})
checks.append(s == 200 and any("Engine_Size" in w for w in out["warnings"]))

s, out = show("gear: 2012 Hilux pickup, price 38,000", "POST", "/predict/gear", {**hilux, "Price": 38000})
checks.append(s == 200 and out["predicted_gear_type"] in ("Automatic", "Manual"))

s, out = show("gear: 2018 Camry, negotiable price", "POST", "/predict/gear", {**camry, "Negotiable": True})
checks.append(s == 200 and out["predicted_gear_type"] == "Automatic")

s, out = show("invalid input (Year is text) -> expect 422", "POST", "/predict/price",
              {**camry, "Year": "twenty", "Gear_Type": "Automatic"})
checks.append(s == 422)

print(f"\n{sum(checks)}/{len(checks)} checks passed")
sys.exit(0 if all(checks) else 1)
