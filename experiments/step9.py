import time
import requests
from pathlib import Path

HEADERS = {"User-Agent": "chess-cheat-detector (learning project)"}
path = Path(__file__).parent / "usernames.txt"
names = path.read_text(encoding="utf-8").split("\n")

flagged, clean = [], []

# the API accepts up to 300 names per request, so send them in batches
for i in range(0, len(names), 100):
    batch = names[i:i + 100]
    r = requests.post("https://lichess.org/api/users",
                      data=",".join(batch), headers=HEADERS)
    r.raise_for_status()
    for user in r.json():
        if user.get("tosViolation"):
            flagged.append(user["username"])
        else:
            clean.append(user["username"])
    time.sleep(2)   # be polite so we don't get blocked

print("Checked:", len(flagged) + len(clean))
print("Flagged:", len(flagged))
print("Flagged accounts:", flagged)

Path(__file__).parent.joinpath("flagged.txt").write_text("\n".join(flagged), encoding="utf-8")
Path(__file__).parent.joinpath("clean.txt").write_text("\n".join(clean), encoding="utf-8")