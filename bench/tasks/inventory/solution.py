class OutOfStock(Exception):
    pass


class Inventory:
    """Tracks stock per item and the reservations made against it."""

    def __init__(self):
        self.stock = {}
        self.reserved = {}
        self.prices = {}

    def add(self, item, quantity, price):
        if quantity <= 0:
            raise ValueError("quantity must be positive")
        if price < 0:
            raise ValueError("price must not be negative")
        self.stock[item] = self.stock.get(item, 0) + quantity
        self.prices[item] = price

    def available(self, item):
        return self.stock.get(item, 0) - self.reserved.get(item, 0)

    def reserve(self, item, quantity):
        if quantity <= 0:
            raise ValueError("quantity must be positive")
        if quantity > self.stock.get(item, 0):
            raise OutOfStock(item)
        self.reserved[item] = self.reserved.get(item, 0) + quantity

    def release(self, item, quantity):
        held = self.reserved.get(item, 0)
        if quantity <= 0 or quantity > held:
            raise ValueError("cannot release that many")
        self.reserved[item] = held - quantity

    def ship(self, item, quantity):
        self.release(item, quantity)
        self.stock[item] -= quantity
        return quantity * self.prices[item]

    def total_value(self):
        return sum(count * self.prices[item] for item, count in self.stock.items())

    def low_stock(self, threshold):
        return sorted(item for item in self.stock if self.available(item) < threshold)
