"""Download and cache Yu-Gi-Oh! card details and reference images."""

import argparse
import json
from io import BytesIO
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic, sleep
from typing import Optional

import requests
from PIL import Image

API_URL = "https://db.ygoprodeck.com/api/v7/cardinfo.php"
FORMATS = ("tcg", "ocg", "goat")
BAN_STATUSES = {
    "forbidden": "Forbidden",
    "limited": "Limited",
    "semilimited": "Semi-Limited",
    "unlimited": "Unlimited",
}

BAN_MAX_COPIES = {
    "Forbidden": 0,
    "Limited": 1,
    "Semi-Limited": 2,
    "Unlimited": 3,
}


def _copy_limit_phrase(copies: int) -> str:
    noun = "copy" if copies == 1 else "copies"
    return f"{copies} {noun}"


def format_ban_status_label(status: str) -> str:
    """Append deck copy limit for banlist tiers (e.g. Limited (1 copy))."""
    copies = BAN_MAX_COPIES.get(status)
    if copies is None:
        return status
    return f"{status} ({_copy_limit_phrase(copies)})"


def normalize_ban_status(value: Optional[str]) -> str:
    key = "".join(char for char in (value or "").casefold() if char.isalpha())
    return BAN_STATUSES.get(key, "Unlimited")


@dataclass
class YgoCardDetails:
    card_id: int
    name: str
    card_type: str
    desc: str
    atk: Optional[int]
    defense: Optional[int]
    level: Optional[int]
    ban_tcg: str
    ban_ocg: str
    ban_goat: str
    image_path: Optional[str] = None
    image_url: Optional[str] = None

    def ban_status(self, fmt: str = "tcg") -> str:
        fmt = fmt.strip().casefold()
        if fmt not in FORMATS:
            raise ValueError(f"Unknown banlist format: {fmt!r}")
        return getattr(self, f"ban_{fmt}")


def parse_card(card: dict) -> YgoCardDetails:
    card_id = int(card["id"])
    images = card.get("card_images") or []
    image = next(
        (image for image in images if image.get("id") == card_id),
        images[0] if images else {},
    )
    banlist = card.get("banlist_info") or {}
    return YgoCardDetails(
        card_id=card_id,
        name=card["name"],
        card_type=card["type"],
        desc=card.get("desc") or "",
        atk=card.get("atk"),
        defense=card.get("def"),
        level=card.get("level"),
        ban_tcg=normalize_ban_status(banlist.get("ban_tcg")),
        ban_ocg=normalize_ban_status(banlist.get("ban_ocg")),
        ban_goat=normalize_ban_status(banlist.get("ban_goat")),
        image_url=image.get("image_url"),
    )


def load_catalog(data_dir: str = "data/ygo") -> dict[int, YgoCardDetails]:
    try:
        rows = json.loads((Path(data_dir) / "catalog.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    cards = (YgoCardDetails(**row) for row in rows)
    return {card.card_id: card for card in cards}


def atomic_write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


class YgoApiClient:
    def __init__(self, session: requests.Session):
        self.session = session
        self.last_request = None

    def get(self, url: str, **kwargs) -> requests.Response:
        if self.last_request is not None:
            sleep(max(0.0, 0.2 - (monotonic() - self.last_request)))
        self.last_request = monotonic()
        response = self.session.get(url, timeout=30, **kwargs)
        response.raise_for_status()
        return response

    def fetch_cards(self, names: Optional[list[str]] = None) -> list[YgoCardDetails]:
        params = {"name": "|".join(names)} if names else {}
        payload = self.get(API_URL, params=params).json()
        return [parse_card(card) for card in payload["data"]]


def download_reference_image(url: str, destination: Path) -> Path:
    with requests.Session() as session:
        content = YgoApiClient(session).get(url).content
    with Image.open(BytesIO(content)) as image:
        image.load()
    atomic_write(destination, content)
    return destination


def download_catalog(
    data_dir: str = "data/ygo",
    limit: int = 1000,
    include_banlist: bool = True,
    names: Optional[list[str]] = None,
) -> int:
    root = Path(data_dir)
    catalog = load_catalog(data_dir)
    with requests.Session() as session:
        client = YgoApiClient(session)
        if names:
            cached = {card.name.casefold(): card for card in catalog.values()}
            missing = {name.casefold(): name for name in names if name.casefold() not in cached}
            if missing:
                fetched = client.fetch_cards(list(missing.values()))
                cached.update({card.name.casefold(): card for card in fetched})
            unmatched = [name for name in names if name.casefold() not in cached]
            if unmatched:
                raise ValueError(f"Cards not found: {', '.join(unmatched)}")
            selected = [cached[key] for key in dict.fromkeys(name.casefold() for name in names)]
        else:
            selected = client.fetch_cards()
            if include_banlist:
                selected.sort(
                    key=lambda card: all(card.ban_status(fmt) == "Unlimited" for fmt in FORMATS)
                )
            selected = selected[:limit]

        for card in selected:
            relative_path = Path("images") / f"{card.card_id}.jpg"
            image_path = root / relative_path
            if card.image_url and not image_path.is_file():
                atomic_write(image_path, client.get(card.image_url).content)
            card.image_path = relative_path.as_posix() if image_path.is_file() else None
            catalog[card.card_id] = card

    content = json.dumps([asdict(card) for card in catalog.values()], ensure_ascii=False, indent=2)
    atomic_write(root / "catalog.json", content.encode("utf-8"))
    return len(selected)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--download", action="store_true")
    action.add_argument("--names", help="Comma-separated exact card names")
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--include-banlist", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--data-dir", default="data/ygo")
    args = parser.parse_args()
    names = None
    if args.names is not None:
        names = [name.strip() for name in args.names.split(",") if name.strip()]
    if names == [] or args.limit < 1:
        parser.error("Provide at least one card name and a positive limit.")
    try:
        count = download_catalog(args.data_dir, args.limit, args.include_banlist, names)
    except (requests.RequestException, OSError, ValueError) as exc:
        parser.exit(1, f"Catalog download failed: {exc}\n")
    print(f"Cached {count} cards in {args.data_dir}")


if __name__ == "__main__":
    main()
