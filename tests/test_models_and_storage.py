import json
import socket
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.customer_manager import CustomerManager
from src.models import Customer, verify_email_domain_dns
from src.storage import load_customers, save_customers


class TestModelsAndStorage(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = TemporaryDirectory()
        self.base_path = Path(self.tmp_dir.name)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_customer_validation_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            Customer(id=0, name="Ahmed", email="ahmed@gmail.com", message="Test")
        with self.assertRaises(ValueError):
            Customer(id=1, name="   ", email="ahmed@gmail.com", message="Test")
        with self.assertRaises(ValueError):
            Customer(id=1, name="Ahmed", email="invalid-email", message="Test")
        with self.assertRaises(ValueError):
            Customer(id=1, name="Ahmed", email="ahmed@missingdot", message="Test")
        with self.assertRaises(ValueError):
            Customer(id=1, name="Ahmed", email="ahmed@example.com", message="Test")
        with self.assertRaises(ValueError):
            Customer(id=1, name="Ahmed", email="sara@exmple.com", message="Test")
        with self.assertRaises(ValueError):
            Customer(id=1, name="Ahmed", email="ahmed@gmail.com", message="   ")
        with self.assertRaises(ValueError):
            Customer(id=1, name="Ahmed", email="ahmed@gmail.com", message="Test", status="unknown")

    def test_verify_email_domain_dns(self) -> None:
        with patch("src.models.socket.getaddrinfo", side_effect=socket.gaierror("NXDOMAIN")):
            with self.assertRaises(ValueError):
                verify_email_domain_dns("user@domaine-introuvable-xyz.com")

        with patch("src.models.socket.getaddrinfo", return_value=[]):
            verify_email_domain_dns("user@gmail.com")

    def test_storage_handles_missing_empty_and_corrupted_json(self) -> None:
        missing = self.base_path / "missing.json"
        self.assertEqual(load_customers(missing), [])

        empty = self.base_path / "empty.json"
        empty.write_text("   ", encoding="utf-8")
        self.assertEqual(load_customers(empty), [])

        invalid_type = self.base_path / "object.json"
        invalid_type.write_text(json.dumps({"not": "a list"}), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_customers(invalid_type)

    def test_atomic_save_and_manager_crud(self) -> None:
        json_path = self.base_path / "customers.json"
        manager = CustomerManager(storage_path=json_path)

        c1 = manager.add_client("Ahmed", "ahmed@gmail.com", "Suivi colis ?")
        self.assertEqual(c1.id, 1)
        self.assertIsNotNone(manager.search_client(1))
        self.assertIsNone(manager.search_client(99))

        self.assertTrue(manager.update_status(1, "resolved"))
        self.assertFalse(manager.update_status(99, "resolved"))

        save_customers(manager.clients, json_path)
        tmp_leftovers = list(self.base_path.glob("*.tmp"))
        self.assertEqual(tmp_leftovers, [])

        reloaded = load_customers(json_path)
        self.assertEqual(len(reloaded), 1)
        self.assertEqual(reloaded[0].status, "resolved")


if __name__ == "__main__":
    unittest.main()
