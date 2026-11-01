from __future__ import annotations

import argparse
import json
import sys
from os import getenv
from pathlib import Path

import requests
from bs4 import BeautifulSoup

from idm_agent.utils import getLogger

logger = getLogger(__name__)


class ClippyLintMap:
    DEFAULT_URL = "https://rust-lang.github.io/rust-clippy/master/index.html"
    CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache"
    JSON_DIR = Path(getenv("CLIPPY_CONF_DIR", CACHE_DIR))

    GROUP_TO_LINT_FILE = JSON_DIR / "clippy_group_to_lint.json"
    LINT_TO_GROUP_FILE = JSON_DIR / "clippy_lint_to_group.json"

    def __init__(
        self,
        url: str = DEFAULT_URL,
        group_to_lint_file=GROUP_TO_LINT_FILE,
        lint_to_group_file=LINT_TO_GROUP_FILE,
    ):
        self.url = url
        self.group_to_lint_file = group_to_lint_file
        self.lint_to_group_file = lint_to_group_file

    def load_lint_to_group(self) -> dict:
        logger.debug(f"Loading {self.lint_to_group_file}")
        return self._load_lint_map(self.lint_to_group_file)

    def load_group_to_lint(self) -> dict:
        logger.debug(f"Loading {self.group_to_lint_file}")
        return self._load_lint_map(self.group_to_lint_file)

    def _load_lint_map(self, file: Path) -> dict:
        if not file.exists():
            ok = self.create_clippy_maps()
            if not ok:
                logger.critical("Could not create clippy maps")
                return {}

        with file.open("r") as fp:
            try:
                return json.load(fp)
            except Exception as e:
                logger.error("Invalid stored clippy map", exc_info=e)
                return {}

    def _fetch_content(self) -> BeautifulSoup | None:
        try:
            resp = requests.get(self.url)
            resp.raise_for_status()
            content = resp.text
            soup = BeautifulSoup(content, "html.parser")
            logger.info(f"Fetched {self.url}")
            return soup
        except Exception as e:
            logger.exception(f"During fetching of {self.url}", exc_info=e)
            return None

    def create_clippy_maps(self):
        soup = self._fetch_content()
        if not soup:
            return False

        group_to_lint = {}

        for article in soup.find_all("article"):
            lint = str(article["id"]).strip()

            lint_group = article.find("span", class_="lint-group")
            if not lint_group:
                logger.warning(f"No lint group found for {lint}")
                continue

            group = lint_group.text.strip()

            past_names = []
            past_names_heading = article.find(name="h3", string="Past names")  # type: ignore
            if past_names_heading:
                ul_tag = past_names_heading.find_next_sibling("ul")
                if ul_tag:
                    li_items = ul_tag.find_all("li")
                    for li in li_items:
                        past_names.append(li.get_text(strip=True))

            group_to_lint.setdefault(group, [])
            group_to_lint[group].extend([lint] + past_names)

        lint_to_group = {}
        for group, lints in group_to_lint.items():
            for lint in lints:
                lint_to_group[lint] = group

        for dct, file in [
            (group_to_lint, self.group_to_lint_file),
            (lint_to_group, self.lint_to_group_file),
        ]:
            file.parent.mkdir(parents=True, exist_ok=True)
            with file.open("wt") as fd:
                json.dump(dct, fd, indent=2)
                logger.info(f"Created {file}")

        return True


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fetch and cache Clippy lint-to-group mappings.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Directory to save the clippy JSON maps "
            "(defaults to $CLIPPY_CONF_DIR or src/.cache)"
        ),
    )
    parser.add_argument(
        "--url",
        type=str,
        default=ClippyLintMap.DEFAULT_URL,
        help="Clippy documentation index URL to scrape",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-fetching and overwriting existing cached maps",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = get_parser()
    args = parser.parse_args(argv)

    out_dir = args.output_dir or ClippyLintMap.JSON_DIR
    group_file = out_dir / "clippy_group_to_lint.json"
    lint_file = out_dir / "clippy_lint_to_group.json"

    if not args.force and group_file.exists() and lint_file.exists():
        logger.info(f"Clippy maps already exist in {out_dir}; skipping fetch.")
        return 0

    logger.info(f"Fetching clippy lint map from {args.url} to {out_dir}...")
    mapper = ClippyLintMap(
        url=args.url,
        group_to_lint_file=group_file,
        lint_to_group_file=lint_file,
    )
    try:
        ok = mapper.create_clippy_maps()
        if not ok:
            logger.critical(f"Failed to generate clippy maps in {out_dir}")
            return 1
    except Exception as e:
        logger.critical(f"Failed to generate clippy maps in {out_dir}", exc_info=e)
        return 1

    logger.info(f"Clippy maps successfully generated in {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
