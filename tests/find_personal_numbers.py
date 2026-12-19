
import re
from pathlib import Path

text = Path(
    "datasets/personal/personal.txt"
).read_text(encoding="utf-8")

for line_number, line in enumerate(text.splitlines(), start=1):
    if re.search(r"[0-9%]", line):
        print(f"Line {line_number}: {line}")
