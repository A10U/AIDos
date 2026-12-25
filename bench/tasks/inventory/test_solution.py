import unittest

from solution import Inventory, OutOfStock


class InventoryTest(unittest.TestCase):
    def setUp(self):
        self.inventory = Inventory()
        self.inventory.add("pen", 10, 5)

    def test_cannot_reserve_more_than_available(self):
        self.inventory.reserve("pen", 7)
        with self.assertRaises(OutOfStock):
            self.inventory.reserve("pen", 4)

    def test_reserve_the_rest(self):
        self.inventory.reserve("pen", 7)
        self.inventory.reserve("pen", 3)
        self.assertEqual(self.inventory.available("pen"), 0)

    def test_ship(self):
        self.inventory.reserve("pen", 2)
        self.assertEqual(self.inventory.ship("pen", 2), 10)
        self.assertEqual(self.inventory.available("pen"), 8)


if __name__ == "__main__":
    unittest.main()
