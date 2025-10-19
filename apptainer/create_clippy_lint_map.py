import requests
import json
import re

url = "https://rust-lang.github.io/rust-clippy/master/index.html"
resp = requests.get(url)
resp.raise_for_status()
content = resp.text

pat = r"<article id=\"(.*?)\">.*?lint-group group-(.*?)\">"

group_to_lint_file = "clippy_group_to_lint.json"
group_to_lint = {}
for lint, group in re.findall(pat, content, re.DOTALL):
    group_to_lint.setdefault(group, [])
    group_to_lint[group].append(lint)


lint_to_group_file = "clippy_lint_to_group.json"
lint_to_group = {}
for group, lints in group_to_lint.items():
    for lint in lints:
        lint_to_group[lint] = group


for dct, file in [
    (group_to_lint, group_to_lint_file),
    (lint_to_group, lint_to_group_file),
]:
    with open(file, "w") as fd:
        json.dump(dct, fd, indent=4)
        print(f"Created {file}")
