import time
import requests

HEADERS = {"User-Agent": "chess-cheat-detector (learning project)"}
names = ["jhopp_pp", "PinaColaps", "Xkingslayer", "slowpepper26", "Beepir"]

for name in names:
    r = requests.get(f"https://lichess.org/api/user/{name}", headers=HEADERS, timeout=30)
    print(name, "| status", r.status_code)
    if r.status_code == 200:
        u = r.json()
        for key in ["closed", "disabled", "tosViolation", "createdAt", "seenAt"]:
            print("   ", key, "=", u.get(key, "(missing)"))
    time.sleep(3)