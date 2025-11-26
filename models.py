"""
Pydantic Models for Structured Agent Inputs and Outputs
"""

from pydantic import BaseModel, Field


# Input Models for Agent Communication
class OrderLine(BaseModel):
    """Represents a single line item in an order"""

    item_name: str = Field(description='Exact item name from catalog')
    quantity: int = Field(description='Quantity in sheets/units')
    unit_price: float = Field(description='Base unit price from catalog')


class OrderRequest(BaseModel):
    """Structured order data passed between agents"""

    items: list[OrderLine] = Field(description='List of order line items')
    request_date: str = Field(description='Order date (YYYY-MM-DD)')


# Quote Agent Models
class QuoteItem(BaseModel):
    item_name: str = Field(description='Name of the item')
    quantity: int = Field(description='Quantity ordered')
    unit_price: float = Field(description='Base unit price')
    discounted_unit_price: float = Field(description='Price after discount')
    discount_percent: int = Field(description='Discount percentage applied (0-100)')


class Quote(BaseModel):
    items: list[QuoteItem] = Field(description='List of quoted items')
    total: float = Field(description='Total before discount')
    discounted_total: int = Field(
        description='Total after discount (rounded to dollar)'
    )
    quote_text: str = Field(description='Customer-facing quote message')


# Inventory Agent Models
class InventoryItem(BaseModel):
    item_name: str = Field(description='Name of the item being checked')
    stock: int = Field(description='Current stock level')
    needs_restock: bool = Field(description='Whether restocking is needed')
    delivery_date: str | None = Field(
        default=None, description='Estimated delivery date if restocking (YYYY-MM-DD)'
    )


class InventoryCheck(BaseModel):
    can_fulfill: bool = Field(description='Whether the order can be fulfilled')
    items: list[InventoryItem] = Field(description='Stock status for each item')
    error: str | None = Field(
        default=None, description='Error message if cannot fulfill'
    )


# Order Agent Models
class TransactionRecord(BaseModel):
    transaction_id: int = Field(description='Database transaction ID')
    item_name: str = Field(description='Name of the item')
    transaction_type: str = Field(description="Type: 'sale' or 'stock_order'")
    quantity: int = Field(description='Quantity in transaction')
    price: float = Field(description='Total price of transaction')


class OrderFulfillment(BaseModel):
    success: bool = Field(description='Whether fulfillment was successful')
    transactions: list[TransactionRecord] = Field(
        description='List of all transactions created'
    )
    message: str = Field(description='Summary message of fulfillment')
