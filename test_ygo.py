"""Offline tests for the Yu-Gi-Oh! catalog and image index."""

import json
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import cv2
import numpy as np

from ygo_catalog import API_URL, YgoApiClient, download_catalog, load_catalog, parse_card
from ygo_recognition import YgoRecognizer


def api_card(card_id, name, **fields):
    return {"id": card_id, "name": name, "type": "Monster", **fields}


class CatalogTests(unittest.TestCase):
    def test_api_response_parses_banlist_details_and_primary_image(self):
        session = Mock()
        session.get.return_value.json.return_value = {
            "data": [
                api_card(
                    1, "Card One", desc="Effect", atk=0, **{"def": 900}, level=2,
                    banlist_info={
                        "ban_tcg": " forbidden ", "ban_ocg": "LIMITED", "ban_goat": "Semi Limited"
                    },
                    card_images=[
                        {"id": 3, "image_url": "https://example.com/alternate.jpg"},
                        {"id": 1, "image_url": "https://example.com/primary.jpg"},
                    ],
                ),
                api_card(2, "Card Two", banlist_info={"ban_tcg": "Unlimited"}),
            ],
        }
        first, second = YgoApiClient(session).fetch_cards(["Card One", "Card Two"])
        session.get.assert_called_once_with(API_URL, params={"name": "Card One|Card Two"}, timeout=30)
        self.assertEqual((first.ban_tcg, first.ban_ocg, first.ban_goat),
                         ("Forbidden", "Limited", "Semi-Limited"))
        self.assertEqual((first.desc, first.atk, first.defense, first.level), ("Effect", 0, 900, 2))
        self.assertEqual(first.image_url, "https://example.com/primary.jpg")
        self.assertEqual((second.ban_tcg, second.ban_ocg, second.ban_goat), ("Unlimited",) * 3)
        self.assertIsNone(second.defense)
        self.assertIsNone(second.image_url)

    def test_ban_status(self):
        card = parse_card(api_card(1, "Card One", banlist_info={
            "ban_tcg": "Forbidden", "ban_ocg": "Limited", "ban_goat": "Semi-Limited",
        }))
        self.assertEqual(card.ban_status(), "Forbidden")
        self.assertEqual(card.ban_status(" OCG "), "Limited")
        self.assertEqual(card.ban_status("goat"), "Semi-Limited")
        with self.assertRaises(ValueError):
            card.ban_status("unknown")

    @patch("ygo_catalog.YgoApiClient")
    def test_bulk_prioritizes_restricted_cards_and_names_reuse_cache(self, client_class):
        regular = parse_card(api_card(1, "Unlimited Card"))
        restricted = parse_card(api_card(
            2, "Limited Card", banlist_info={"ban_ocg": "Limited"},
            card_images=[{"id": 2, "image_url": "https://example.com/2.jpg"}],
        ))
        client = client_class.return_value
        client.fetch_cards.return_value = [regular, restricted]
        client.get.return_value.content = b"reference image"
        with TemporaryDirectory() as directory:
            self.assertEqual(download_catalog(directory, limit=1), 1)
            cards = load_catalog(directory)
            self.assertEqual(list(cards), [2])
            self.assertEqual(cards[2].image_path, "images/2.jpg")
            self.assertEqual((Path(directory) / "images/2.jpg").read_bytes(), b"reference image")
            self.assertEqual(download_catalog(directory, names=["limited card"]), 1)
            client.fetch_cards.assert_called_once_with()
            client.get.assert_called_once_with(restricted.image_url)


class RecognitionTests(unittest.TestCase):
    def test_build_and_query_both_orientations(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "images").mkdir()
            first = np.zeros((80, 56, 3), dtype=np.uint8)
            first[:40] = (0, 0, 255)
            first[40:] = (255, 0, 0)
            second = np.full_like(first, (0, 255, 0))
            cards = []
            for card_id, image in enumerate([first, second], start=1):
                cards.append(asdict(parse_card(api_card(card_id, f"Card {card_id}"))))
                self.assertTrue(cv2.imwrite(str(root / "images" / f"{card_id}.jpg"), image))
            (root / "catalog.json").write_text(json.dumps(cards), encoding="utf-8")

            self.assertEqual(YgoRecognizer(directory, "color_hist").build_index(), 2)
            embeddings = np.load(root / "index_color_hist.npy")
            self.assertEqual(embeddings.dtype, np.float32)
            np.testing.assert_allclose(np.linalg.norm(embeddings, axis=1), 1)
            index_ids = json.loads((root / "index_color_hist_ids.json").read_text())
            self.assertEqual(index_ids, [1, 2])

            recognizer = YgoRecognizer(directory, "color_hist", min_score=0.9)
            self.assertTrue(recognizer.is_ready())
            for image in (first, cv2.rotate(first, cv2.ROTATE_180)):
                with self.subTest(first_pixel=image[0, 0]):
                    result = recognizer.recognize(image)
                    self.assertIsNotNone(result)
                    self.assertEqual((result.card_id, result.name), (1, "Card 1"))
                    self.assertGreaterEqual(result.score, 0.9)
                    self.assertEqual(result.details, recognizer.get_details(1))
            self.assertEqual(recognizer.recognize(second, top_k=2).card_id, 2)
            self.assertIsNone(recognizer.recognize(np.full_like(first, 255)))
            self.assertIsNone(recognizer.get_details(999))

    def test_missing_index(self):
        with TemporaryDirectory() as directory:
            recognizer = YgoRecognizer(directory, "color_hist")
            self.assertFalse(recognizer.is_ready())
            self.assertIsNone(recognizer.recognize(np.zeros((8, 8, 3), dtype=np.uint8)))


if __name__ == "__main__":
    unittest.main()
