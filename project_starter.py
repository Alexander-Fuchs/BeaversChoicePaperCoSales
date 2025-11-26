import ast
import functools
import json
import os
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import AsyncOpenAI, OpenAI
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.tools import Tool
from sqlalchemy import Engine, create_engine
from sqlalchemy.pool import NullPool
from sqlalchemy.sql import text

# Import Pydantic models from separate file
from models import (
    InventoryCheck,
    OrderLine,
    OrderRequest,
    Quote,
)

# Create an SQLite database with connection pooling disabled and increased timeout
db_engine = create_engine(
    'sqlite:///munder_difflin.db',
    connect_args={'timeout': 30, 'check_same_thread': False},
    poolclass=NullPool,  # Disable connection pooling for SQLite to avoid locking
    echo=False,  # Set to True for SQL debugging
)

# List containing the different kinds of papers
paper_supplies = [
    # Paper Types (priced per sheet unless specified)
    {'item_name': 'A4 paper', 'category': 'paper', 'unit_price': 0.05},
    {'item_name': 'Letter-sized paper', 'category': 'paper', 'unit_price': 0.06},
    {'item_name': 'Cardstock', 'category': 'paper', 'unit_price': 0.15},
    {'item_name': 'Colored paper', 'category': 'paper', 'unit_price': 0.10},
    {'item_name': 'Glossy paper', 'category': 'paper', 'unit_price': 0.20},
    {'item_name': 'Matte paper', 'category': 'paper', 'unit_price': 0.18},
    {'item_name': 'Recycled paper', 'category': 'paper', 'unit_price': 0.08},
    {'item_name': 'Eco-friendly paper', 'category': 'paper', 'unit_price': 0.12},
    {'item_name': 'Poster paper', 'category': 'paper', 'unit_price': 0.25},
    {'item_name': 'Banner paper', 'category': 'paper', 'unit_price': 0.30},
    {'item_name': 'Kraft paper', 'category': 'paper', 'unit_price': 0.10},
    {'item_name': 'Construction paper', 'category': 'paper', 'unit_price': 0.07},
    {'item_name': 'Wrapping paper', 'category': 'paper', 'unit_price': 0.15},
    {'item_name': 'Glitter paper', 'category': 'paper', 'unit_price': 0.22},
    {'item_name': 'Decorative paper', 'category': 'paper', 'unit_price': 0.18},
    {'item_name': 'Letterhead paper', 'category': 'paper', 'unit_price': 0.12},
    {'item_name': 'Legal-size paper', 'category': 'paper', 'unit_price': 0.08},
    {'item_name': 'Crepe paper', 'category': 'paper', 'unit_price': 0.05},
    {'item_name': 'Photo paper', 'category': 'paper', 'unit_price': 0.25},
    {'item_name': 'Uncoated paper', 'category': 'paper', 'unit_price': 0.06},
    {'item_name': 'Butcher paper', 'category': 'paper', 'unit_price': 0.10},
    {'item_name': 'Heavyweight paper', 'category': 'paper', 'unit_price': 0.20},
    {'item_name': 'Standard copy paper', 'category': 'paper', 'unit_price': 0.04},
    {'item_name': 'Bright-colored paper', 'category': 'paper', 'unit_price': 0.12},
    {'item_name': 'Patterned paper', 'category': 'paper', 'unit_price': 0.15},
    # Product Types (priced per unit)
    {
        'item_name': 'Paper plates',
        'category': 'product',
        'unit_price': 0.10,
    },  # per plate
    {'item_name': 'Paper cups', 'category': 'product', 'unit_price': 0.08},  # per cup
    {
        'item_name': 'Paper napkins',
        'category': 'product',
        'unit_price': 0.02,
    },  # per napkin
    {
        'item_name': 'Disposable cups',
        'category': 'product',
        'unit_price': 0.10,
    },  # per cup
    {
        'item_name': 'Table covers',
        'category': 'product',
        'unit_price': 1.50,
    },  # per cover
    {
        'item_name': 'Envelopes',
        'category': 'product',
        'unit_price': 0.05,
    },  # per envelope
    {
        'item_name': 'Sticky notes',
        'category': 'product',
        'unit_price': 0.03,
    },  # per sheet
    {'item_name': 'Notepads', 'category': 'product', 'unit_price': 2.00},  # per pad
    {
        'item_name': 'Invitation cards',
        'category': 'product',
        'unit_price': 0.50,
    },  # per card
    {'item_name': 'Flyers', 'category': 'product', 'unit_price': 0.15},  # per flyer
    {
        'item_name': 'Party streamers',
        'category': 'product',
        'unit_price': 0.05,
    },  # per roll
    {
        'item_name': 'Decorative adhesive tape (washi tape)',
        'category': 'product',
        'unit_price': 0.20,
    },  # per roll
    {
        'item_name': 'Paper party bags',
        'category': 'product',
        'unit_price': 0.25,
    },  # per bag
    {
        'item_name': 'Name tags with lanyards',
        'category': 'product',
        'unit_price': 0.75,
    },  # per tag
    {
        'item_name': 'Presentation folders',
        'category': 'product',
        'unit_price': 0.50,
    },  # per folder
    # Large-format items (priced per unit)
    {
        'item_name': 'Large poster paper (24x36 inches)',
        'category': 'large_format',
        'unit_price': 1.00,
    },
    {
        'item_name': 'Rolls of banner paper (36-inch width)',
        'category': 'large_format',
        'unit_price': 2.50,
    },
    # Specialty papers
    {'item_name': '100 lb cover stock', 'category': 'specialty', 'unit_price': 0.50},
    {'item_name': '80 lb text paper', 'category': 'specialty', 'unit_price': 0.40},
    {'item_name': '250 gsm cardstock', 'category': 'specialty', 'unit_price': 0.30},
    {'item_name': '220 gsm poster paper', 'category': 'specialty', 'unit_price': 0.35},
]

# Given below are some utility functions you can use to implement your multi-agent system


def generate_sample_inventory(
    paper_supplies: list, coverage: float = 0.4, seed: int = 137
) -> pd.DataFrame:
    """
    Generate inventory for exactly a specified percentage of items from the full paper supply list.

    This function randomly selects exactly `coverage` × N items from the `paper_supplies` list,
    and assigns each selected item:
    - a random stock quantity between 200 and 800,
    - a minimum stock level between 50 and 150.

    The random seed ensures reproducibility of selection and stock levels.

    Args:
        paper_supplies (list): A list of dictionaries, each representing a paper item with
                               keys 'item_name', 'category', and 'unit_price'.
        coverage (float, optional): Fraction of items to include in the inventory (default is 0.4, or 40%).
        seed (int, optional): Random seed for reproducibility (default is 137).

    Returns:
        pd.DataFrame: A DataFrame with the selected items and assigned inventory values, including:
                      - item_name
                      - category
                      - unit_price
                      - current_stock
                      - min_stock_level
    """
    # Ensure reproducible random output
    np.random.seed(seed)

    # Calculate number of items to include based on coverage
    num_items = int(len(paper_supplies) * coverage)

    # Randomly select item indices without replacement
    selected_indices = np.random.choice(
        range(len(paper_supplies)), size=num_items, replace=False
    )

    # Extract selected items from paper_supplies list
    selected_items = [paper_supplies[i] for i in selected_indices]

    # Construct inventory records
    inventory = []
    for item in selected_items:
        inventory.append(
            {
                'item_name': item['item_name'],
                'category': item['category'],
                'unit_price': item['unit_price'],
                'current_stock': np.random.randint(200, 800),  # Realistic stock range
                'min_stock_level': np.random.randint(
                    50, 150
                ),  # Reasonable threshold for reordering
            }
        )

    # Return inventory as a pandas DataFrame
    return pd.DataFrame(inventory)


def init_database(db_engine: Engine, seed: int = 137) -> Engine:
    """
    Set up the Munder Difflin database with all required tables and initial records.

    This function performs the following tasks:
    - Creates the 'transactions' table for logging stock orders and sales
    - Loads customer inquiries from 'quote_requests.csv' into a 'quote_requests' table
    - Loads previous quotes from 'quotes.csv' into a 'quotes' table, extracting useful metadata
    - Generates a random subset of paper inventory using `generate_sample_inventory`
    - Inserts initial financial records including available cash and starting stock levels

    Args:
        db_engine (Engine): A SQLAlchemy engine connected to the SQLite database.
        seed (int, optional): A random seed used to control reproducibility of inventory stock levels.
                              Default is 137.

    Returns:
        Engine: The same SQLAlchemy engine, after initializing all necessary tables and records.

    Raises:
        Exception: If an error occurs during setup, the exception is printed and raised.
    """
    try:
        # ----------------------------
        # 1. Create an empty 'transactions' table schema
        # ----------------------------
        transactions_schema = pd.DataFrame(
            {
                'id': [],
                'item_name': [],
                'transaction_type': [],  # 'stock_orders' or 'sales'
                'units': [],  # Quantity involved
                'price': [],  # Total price for the transaction
                'transaction_date': [],  # ISO-formatted date
            }
        )
        transactions_schema.to_sql(
            'transactions', db_engine, if_exists='replace', index=False
        )

        # Set a consistent starting date
        initial_date = datetime(2025, 1, 1).isoformat()

        # ----------------------------
        # 2. Load and initialize 'quote_requests' table
        # ----------------------------
        quote_requests_df = pd.read_csv('quote_requests.csv')
        quote_requests_df['id'] = range(1, len(quote_requests_df) + 1)
        quote_requests_df.to_sql(
            'quote_requests', db_engine, if_exists='replace', index=False
        )

        # ----------------------------
        # 3. Load and transform 'quotes' table
        # ----------------------------
        quotes_df = pd.read_csv('quotes.csv')
        quotes_df['request_id'] = range(1, len(quotes_df) + 1)
        quotes_df['order_date'] = initial_date

        # Unpack metadata fields (job_type, order_size, event_type) if present
        if 'request_metadata' in quotes_df.columns:
            quotes_df['request_metadata'] = quotes_df['request_metadata'].apply(
                lambda x: ast.literal_eval(x) if isinstance(x, str) else x
            )
            quotes_df['job_type'] = quotes_df['request_metadata'].apply(
                lambda x: x.get('job_type', '')
            )
            quotes_df['order_size'] = quotes_df['request_metadata'].apply(
                lambda x: x.get('order_size', '')
            )
            quotes_df['event_type'] = quotes_df['request_metadata'].apply(
                lambda x: x.get('event_type', '')
            )

        # Retain only relevant columns
        quotes_df = quotes_df[
            [
                'request_id',
                'total_amount',
                'quote_explanation',
                'order_date',
                'job_type',
                'order_size',
                'event_type',
            ]
        ]
        quotes_df.to_sql('quotes', db_engine, if_exists='replace', index=False)

        # ----------------------------
        # 4. Generate inventory and seed stock
        # ----------------------------
        inventory_df = generate_sample_inventory(paper_supplies, seed=seed)

        # Seed initial transactions
        initial_transactions = []

        # Add a starting cash balance via a dummy sales transaction
        initial_transactions.append(
            {
                'item_name': None,
                'transaction_type': 'sales',
                'units': None,
                'price': 50000.0,
                'transaction_date': initial_date,
            }
        )

        # Add one stock order transaction per inventory item
        for _, item in inventory_df.iterrows():
            initial_transactions.append(
                {
                    'item_name': item['item_name'],
                    'transaction_type': 'stock_orders',
                    'units': item['current_stock'],
                    'price': item['current_stock'] * item['unit_price'],
                    'transaction_date': initial_date,
                }
            )

        # Commit transactions to database with explicit transaction control
        with db_engine.begin() as conn:
            pd.DataFrame(initial_transactions).to_sql(
                'transactions', conn, if_exists='append', index=False
            )
            # Save the inventory reference table
            inventory_df.to_sql('inventory', conn, if_exists='replace', index=False)

        return db_engine

    except Exception as e:
        print(f'Error initializing database: {e}')
        raise


def create_transaction(
    item_name: str,
    transaction_type: str,
    quantity: int,
    price: float,
    date: str | datetime,
) -> int:
    """
    This function records a transaction of type 'stock_orders' or 'sales' with a specified
    item name, quantity, total price, and transaction date into the 'transactions' table of the database.

    Args:
        item_name (str): The name of the item involved in the transaction.
        transaction_type (str): Either 'stock_orders' or 'sales'.
        quantity (int): Number of units involved in the transaction.
        price (float): Total price of the transaction.
        date (str or datetime): Date of the transaction in ISO 8601 format.

    Returns:
        int: The ID of the newly inserted transaction.

    Raises:
        ValueError: If `transaction_type` is not 'stock_orders' or 'sales'.
        Exception: For other database or execution errors.
    """
    try:
        # Convert datetime to ISO string if necessary
        date_str = date.isoformat() if isinstance(date, datetime) else date

        # Validate transaction type
        if transaction_type not in {'stock_orders', 'sales'}:
            raise ValueError("Transaction type must be 'stock_orders' or 'sales'")

        # Generate unique ID (workaround for pandas empty DataFrame issue)
        txn_id = get_next_transaction_id()

        # Prepare transaction record as a single-row DataFrame
        transaction = pd.DataFrame(
            [
                {
                    'id': txn_id,
                    'item_name': item_name,
                    'transaction_type': transaction_type,
                    'units': quantity,
                    'price': price,
                    'transaction_date': date_str,
                }
            ]
        )

        # Insert the record into the database
        transaction.to_sql('transactions', db_engine, if_exists='append', index=False)

        # Return the generated ID
        return txn_id

    except Exception as e:
        print(f'Error creating transaction: {e}')
        raise


def get_all_inventory(as_of_date: str) -> dict[str, int]:
    """
    Retrieve a snapshot of available inventory as of a specific date.

    This function calculates the net quantity of each item by summing
    all stock orders and subtracting all sales up to and including the given date.

    Only items with positive stock are included in the result.

    Args:
        as_of_date (str): ISO-formatted date string (YYYY-MM-DD) representing the inventory cutoff.

    Returns:
        Dict[str, int]: A dictionary mapping item names to their current stock levels.
    """
    # SQL query to compute stock levels per item as of the given date
    query = """
        SELECT
            item_name,
            SUM(CASE
                WHEN transaction_type = 'stock_orders' THEN units
                WHEN transaction_type = 'sales' THEN -units
                ELSE 0
            END) as stock
        FROM transactions
        WHERE item_name IS NOT NULL
        AND transaction_date <= :as_of_date
        GROUP BY item_name
        HAVING stock > 0
    """

    # Execute the query with the date parameter
    result = pd.read_sql(query, db_engine, params={'as_of_date': as_of_date})

    # Convert the result into a dictionary {item_name: stock}
    return dict(zip(result['item_name'], result['stock']))


def get_stock_level(item_name: str, as_of_date: str | datetime) -> pd.DataFrame:
    """
    Retrieve the stock level of a specific item as of a given date.

    This function calculates the net stock by summing all 'stock_orders' and
    subtracting all 'sales' transactions for the specified item up to the given date.

    Args:
        item_name (str): The name of the item to look up.
        as_of_date (str or datetime): The cutoff date (inclusive) for calculating stock.

    Returns:
        pd.DataFrame: A single-row DataFrame with columns 'item_name' and 'current_stock'.
    """
    # Convert date to ISO string format if it's a datetime object
    if isinstance(as_of_date, datetime):
        as_of_date = as_of_date.isoformat()

    # SQL query to compute net stock level for the item
    stock_query = """
        SELECT
            item_name,
            COALESCE(SUM(CASE
                WHEN transaction_type = 'stock_orders' THEN units
                WHEN transaction_type = 'sales' THEN -units
                ELSE 0
            END), 0) AS current_stock
        FROM transactions
        WHERE item_name = :item_name
        AND transaction_date <= :as_of_date
    """

    # Execute query and return result as a DataFrame
    return pd.read_sql(
        stock_query,
        db_engine,
        params={'item_name': item_name, 'as_of_date': as_of_date},
    )


def get_supplier_delivery_date(input_date_str: str, quantity: int) -> str:
    """
    Estimate the supplier delivery date based on the requested order quantity and a starting date.

    Delivery lead time increases with order size:
        - ≤10 units: same day
        - 11–100 units: 1 day
        - 101–1000 units: 4 days
        - >1000 units: 7 days

    Args:
        input_date_str (str): The starting date in ISO format (YYYY-MM-DD).
        quantity (int): The number of units in the order.

    Returns:
        str: Estimated delivery date in ISO format (YYYY-MM-DD).
    """
    # Debug log (comment out in production if needed)
    print(
        f"FUNC (get_supplier_delivery_date): Calculating for qty {quantity} from date string '{input_date_str}'"
    )

    # Attempt to parse the input date
    try:
        input_date_dt = datetime.fromisoformat(input_date_str.split('T', maxsplit=1)[0])
    except (ValueError, TypeError):
        # Fallback to current date on format error
        print(
            f"WARN (get_supplier_delivery_date): Invalid date format '{input_date_str}', using today as base."
        )
        input_date_dt = datetime.now()

    # Determine delivery delay based on quantity
    if quantity <= 10:
        days = 0
    elif quantity <= 100:
        days = 1
    elif quantity <= 1000:
        days = 4
    else:
        days = 7

    # Add delivery days to the starting date
    delivery_date_dt = input_date_dt + timedelta(days=days)

    # Return formatted delivery date
    return delivery_date_dt.strftime('%Y-%m-%d')


def get_cash_balance(as_of_date: str | datetime) -> float:
    """
    Calculate the current cash balance as of a specified date.

    The balance is computed by subtracting total stock purchase costs ('stock_orders')
    from total revenue ('sales') recorded in the transactions table up to the given date.

    Args:
        as_of_date (str or datetime): The cutoff date (inclusive) in ISO format or as a datetime object.

    Returns:
        float: Net cash balance as of the given date. Returns 0.0 if no transactions exist or an error occurs.
    """
    try:
        # Convert date to ISO format if it's a datetime object
        if isinstance(as_of_date, datetime):
            as_of_date = as_of_date.isoformat()

        # Query all transactions on or before the specified date
        transactions = pd.read_sql(
            'SELECT * FROM transactions WHERE transaction_date <= :as_of_date',
            db_engine,
            params={'as_of_date': as_of_date},
        )

        # Compute the difference between sales and stock purchases
        if not transactions.empty:
            total_sales = transactions.loc[
                transactions['transaction_type'] == 'sales', 'price'
            ].sum()
            total_purchases = transactions.loc[
                transactions['transaction_type'] == 'stock_orders', 'price'
            ].sum()
            return float(total_sales - total_purchases)

        return 0.0

    except Exception as e:
        print(f'Error getting cash balance: {e}')
        return 0.0


def generate_financial_report(as_of_date: str | datetime) -> dict:
    """
    Generate a complete financial report for the company as of a specific date.

    This includes:
    - Cash balance
    - Inventory valuation
    - Combined asset total
    - Itemized inventory breakdown
    - Top 5 best-selling products

    Args:
        as_of_date (str or datetime): The date (inclusive) for which to generate the report.

    Returns:
        Dict: A dictionary containing the financial report fields:
            - 'as_of_date': The date of the report
            - 'cash_balance': Total cash available
            - 'inventory_value': Total value of inventory
            - 'total_assets': Combined cash and inventory value
            - 'inventory_summary': List of items with stock and valuation details
            - 'top_selling_products': List of top 5 products by revenue
    """
    # Normalize date input
    if isinstance(as_of_date, datetime):
        as_of_date = as_of_date.isoformat()

    # Get current cash balance
    cash = get_cash_balance(as_of_date)

    # Get current inventory snapshot
    inventory_df = pd.read_sql('SELECT * FROM inventory', db_engine)
    inventory_value = 0.0
    inventory_summary = []

    # Compute total inventory value and summary by item
    for _, item in inventory_df.iterrows():
        stock_info = get_stock_level(item['item_name'], as_of_date)
        stock = stock_info['current_stock'].iloc[0]
        item_value = stock * item['unit_price']
        inventory_value += item_value

        inventory_summary.append(
            {
                'item_name': item['item_name'],
                'stock': stock,
                'unit_price': item['unit_price'],
                'value': item_value,
            }
        )

    # Identify top-selling products by revenue
    top_sales_query = """
        SELECT item_name, SUM(units) as total_units, SUM(price) as total_revenue
        FROM transactions
        WHERE transaction_type = 'sales' AND transaction_date <= :date
        GROUP BY item_name
        ORDER BY total_revenue DESC
        LIMIT 5
    """
    top_sales = pd.read_sql(top_sales_query, db_engine, params={'date': as_of_date})
    top_selling_products = top_sales.to_dict(orient='records')

    return {
        'as_of_date': as_of_date,
        'cash_balance': cash,
        'inventory_value': inventory_value,
        'total_assets': cash + inventory_value,
        'inventory_summary': inventory_summary,
        'top_selling_products': top_selling_products,
    }


def search_quote_history(search_terms: list[str], limit: int = 5) -> list[dict]:
    """
    Retrieve a list of historical quotes that match any of the provided search terms.

    The function searches both the original customer request (from `quote_requests`) and
    the explanation for the quote (from `quotes`) for each keyword. Results are sorted by
    most recent order date and limited by the `limit` parameter.

    Args:
        search_terms (List[str]): List of terms to match against customer requests and explanations.
        limit (int, optional): Maximum number of quote records to return. Default is 5.

    Returns:
        List[Dict]: A list of matching quotes, each represented as a dictionary with fields:
            - original_request
            - total_amount
            - quote_explanation
            - job_type
            - order_size
            - event_type
            - order_date
    """
    conditions = []
    params = {}

    # Build SQL WHERE clause using LIKE filters for each search term
    for i, term in enumerate(search_terms):
        param_name = f'term_{i}'
        conditions.append(
            f'(LOWER(qr.response) LIKE :{param_name} OR '
            f'LOWER(q.quote_explanation) LIKE :{param_name})'
        )
        params[param_name] = f'%{term.lower()}%'

    # Combine conditions; fallback to always-true if no terms provided
    where_clause = ' AND '.join(conditions) if conditions else '1=1'

    # Final SQL query to join quotes with quote_requests
    query = f"""
        SELECT
            qr.response AS original_request,
            q.total_amount,
            q.quote_explanation,
            q.job_type,
            q.order_size,
            q.event_type,
            q.order_date
        FROM quotes q
        JOIN quote_requests qr ON q.request_id = qr.id
        WHERE {where_clause}
        ORDER BY q.order_date DESC
        LIMIT {limit}
    """

    # Execute parameterized query
    with db_engine.connect() as conn:
        result = conn.execute(text(query), params)
        return [dict(row._mapping) for row in result]


########################
########################
########################
# YOUR MULTI AGENT STARTS HERE
########################
########################
########################


# Transaction ID counter (workaround for pandas empty DataFrame issue)
_transaction_id_counter = 0


def get_next_transaction_id():
    """
    Generate unique transaction IDs.
    Simple counter-based approach since pandas empty DataFrame doesn't create proper AUTOINCREMENT.
    """
    global _transaction_id_counter

    # Initialize counter from max ID in database if first call
    if _transaction_id_counter == 0:
        with db_engine.connect() as conn:
            result = conn.execute(text("""
                SELECT COALESCE(MAX(ROWID), 0) as max_id FROM transactions
            """))
            row = result.fetchone()
            _transaction_id_counter = row[0] if row and row[0] is not None else 0

    _transaction_id_counter += 1
    return _transaction_id_counter


# Set up and load your env parameters and instantiate your model.
load_dotenv(override=True)

openai_api_key = os.getenv('UDACITY_OPENAI_API_KEY')

openai_client = OpenAI(api_key=openai_api_key)  # For extraction (sync)
async_client = AsyncOpenAI(api_key=openai_api_key)  # For Pydantic AI agents
provider = OpenAIProvider(openai_client=async_client)

model = OpenAIModel('gpt-4o', provider=provider)

"""Set up tools for your agents to use, these should be methods that combine the database functions above
 and apply criteria to them to ensure that the flow of the system is correct."""


# Tool decorator for Pydantic AI
def tool(func):
    """
    Decorator to mark a function as a Pydantic-AI Tool to be used by agents.
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)

    return Tool(wrapper)


# Tools for inventory agent


@tool
def get_db_stock_level(item_name: str, as_of_date: str) -> int:
    """
    Retrieves the stock level of a specific item as of a given date.

    Args:
        item_name: The name of the item.
        as_of_date: The date to check stock as of (YYYY-MM-DD).

    Returns:
        int: Current stock level.
    """
    inventory_dict = get_all_inventory(as_of_date)
    return inventory_dict.get(item_name, 0)


@tool
def get_delivery_estimate(start_date: str, quantity: int) -> str:
    """
    Estimate supplier delivery date for a quantity starting from a date.

    Args:
        start_date: ISO date string (YYYY-MM-DD).
        quantity: Number of units.

    Returns:
        str: Delivery date (YYYY-MM-DD).
    """
    return get_supplier_delivery_date(start_date, quantity)


@tool
def check_global_stock(as_of_date: str) -> str:
    """
    Retrieves the stock levels for ALL items in the inventory as of a specific date.
    Useful for getting a complete overview of what is available or checking multiple items at once.

    Args:
        as_of_date: The date to check stock as of (YYYY-MM-DD).

    Returns:
        str: A JSON string mapping item names to their current stock levels.
    """
    stocks = get_all_inventory(as_of_date)
    return json.dumps(stocks, indent=2)


# Tools for quoting agent


@tool
def search_past_quotes(keywords: list[str]) -> list[dict]:
    """
    Search historical quotes for context.

    Args:
        keywords: List of terms to search.

    Returns:
        List[Dict]: Matching quotes.
    """
    return search_quote_history(keywords)


@tool
def calculate_volume_discount(quantity: int) -> dict:
    """
    Calculate volume-based discount for a given quantity.

    Args:
        quantity: Number of units ordered

    Returns:
        dict: Contains discount_percent (int) and discount_multiplier (float)
    """
    if quantity >= 1000:
        return {'discount_percent': 15, 'discount_multiplier': 0.85}
    if quantity >= 500:
        return {'discount_percent': 10, 'discount_multiplier': 0.90}
    if quantity >= 200:
        return {'discount_percent': 5, 'discount_multiplier': 0.95}

    return {'discount_percent': 0, 'discount_multiplier': 1.0}


class TransactionHandler:

    def process_order_transactions(
        self, order_request: OrderRequest, quote: Quote, request_date: str
    ) -> Quote:
        """
        Process all transactions for an order.

        Args:
            order_request: Order with base prices for each item
            quote: Quote with discounted prices and quantities
            request_date: Date of the transaction

        Returns:
            Quote: The quote object (unchanged)
        """
        # Map base prices from original order
        base_prices = {item.item_name: item.unit_price for item in order_request.items}

        # Process each item in the quote
        for quote_item in quote.items:
            item_name = quote_item.item_name
            quantity = quote_item.quantity
            base_price = base_prices.get(item_name, quote_item.unit_price)
            discounted_price = quote_item.discounted_unit_price

            # Get current stock level
            inventory_dict = get_all_inventory(request_date)
            stock = inventory_dict.get(item_name, 0)

            # Create stock order if inventory is insufficient
            if stock < quantity:
                shortage = quantity - stock
                stock_order_price = shortage * base_price

                create_transaction(
                    item_name=item_name,
                    transaction_type='stock_orders',
                    quantity=shortage,
                    price=stock_order_price,
                    date=request_date,
                )

            # Always create sales transaction
            sales_price = quantity * discounted_price

            create_transaction(
                item_name=item_name,
                transaction_type='sales',
                quantity=quantity,
                price=sales_price,
                date=request_date,
            )

        return quote


class Orchestrator:

    def __init__(
        self,
        model,
        inventory_agent: Agent,
        quote_agent: Agent,
        transaction_handler: TransactionHandler,
    ):
        self.model = model
        self.inventory_agent = inventory_agent
        self.quote_agent = quote_agent
        self.transaction_handler = transaction_handler

    def _extract_order_lines(
        self, request_text: str, request_date: str
    ) -> OrderRequest:
        """
        LLM does semantic matching to catalog, Python handles quantity conversion only.
        """
        item_names = [item['item_name'] for item in paper_supplies]
        catalog_price_lookup = {
            item['item_name']: item['unit_price'] for item in paper_supplies
        }

        prompt = (
            f'CATALOG:\n{json.dumps(item_names, indent=2)}\n\n'
            f'CUSTOMER ORDER:\n{request_text}\n\n'
            'For each item, extract:\n'
            '- catalog_name: Best matching catalog product\n'
            '- quantity_value: The numeric amount\n'
            '- quantity_unit: Use these units:\n'
            '  * "sheets" or "units" = individual items (paper sheets, envelopes, napkins, cups)\n'
            '  * "reams" = 500 sheets (only for bulk paper)\n'
            '  * "packs" = 100 sheets (only for packaged paper)\n'
            '  * "boxes" = 5000 units (only for large bulk orders)\n\n'
            'IMPORTANT: For products like envelopes, napkins, cups, plates → use "units", NOT "packs"'
        )

        try:
            response = openai_client.chat.completions.create(
                model='gpt-4o',
                temperature=0.3,
                messages=[
                    {
                        'role': 'system',
                        'content': (
                            'You are a product matching expert. Match customer items as close as possible to catalog products.\n\n'
                            'CORE PRINCIPLES:\n'
                            '1. Match ONE product per customer item\n'
                            '2. Descriptive words like "recycled", "high-quality", "colorful", "white" are qualifiers\n'
                            '3. Material matters: "board" is not "paper", "cardboard" is not "paper" (different physical products)\n'
                            '4. If item not in catalog → set catalog_name to "SKIP"\n\n'
                            'KEY MAPPINGS:\n'
                            '• "colorful poster paper" → Poster paper (colorful is qualifier)\n'
                            '• "colorful cardstock" → Cardstock (colorful is qualifier)\n'
                            '• "poster boards (24x36)" → Large poster paper (24x36 inches)\n'
                            '• "recycled cardstock" → Cardstock (recycled is qualifier)\n'
                            '• "heavyweight cardstock" → Heavyweight paper (material spec)\n'
                            '• "A4 printer paper" / "white printer paper" → A4 paper\n'
                            '• "printer paper" / "copy paper" (without size) → Standard copy paper\n'
                            '• "A4 glossy" → Glossy paper\n'
                            '• "A4 matte" → Matte paper\n'
                            '• "poster board" → SKIP (board is not paper)\n'
                            '• "kraft envelopes" → Envelopes\n'
                            '• "table napkins" → Paper napkins\n'
                            '• "biodegradable cups" / "paper cups" → Paper cups\n'
                            '• "biodegradable plates" / "paper plates" → Paper plates'
                        ),
                    },
                    {'role': 'user', 'content': prompt},
                ],
                response_format={
                    'type': 'json_schema',
                    'json_schema': {
                        'name': 'order_extraction',
                        'schema': {
                            'type': 'object',
                            'properties': {
                                'items': {
                                    'type': 'array',
                                    'items': {
                                        'type': 'object',
                                        'properties': {
                                            'catalog_name': {
                                                'type': 'string',
                                                'enum': item_names + ['SKIP'],
                                            },
                                            'quantity_value': {'type': 'integer'},
                                            'quantity_unit': {
                                                'type': 'string',
                                                'enum': [
                                                    'sheets',
                                                    'units',
                                                    'reams',
                                                    'packs',
                                                    'boxes',
                                                ],
                                            },
                                        },
                                        'required': [
                                            'catalog_name',
                                            'quantity_value',
                                            'quantity_unit',
                                        ],
                                    },
                                }
                            },
                            'required': ['items'],
                        },
                    },
                },
            )

            content = response.choices[0].message.content
            if not content:
                return OrderRequest(items=[], request_date=request_date)

            data = json.loads(content)
            items = data.get('items', [])

            # Check if LLM marked any items as SKIP (not in catalog)
            has_skip = any(item['catalog_name'] == 'SKIP' for item in items)
            if has_skip:
                print(f'\n❌ EXTRACTION: Item(s) not in catalog → Rejecting entire order')
                return OrderRequest(items=[], request_date=request_date)
            
            # Process all items (none are SKIP)
            order_lines = []
            for item in items:
                catalog_name = item['catalog_name']
                qty_value = item['quantity_value']
                qty_unit = item['quantity_unit']

                # Deterministic unit conversion
                if qty_unit == 'reams':
                    final_qty = qty_value * 500
                elif qty_unit == 'packs':
                    final_qty = qty_value * 100
                elif qty_unit == 'boxes':
                    final_qty = qty_value * 5000
                else:  # sheets or units
                    final_qty = qty_value

                price = catalog_price_lookup.get(catalog_name)
                if price:
                    order_lines.append(
                        OrderLine(
                            item_name=catalog_name, quantity=final_qty, unit_price=price
                        )
                    )

            print(f'\n📦 EXTRACTION: {len(order_lines)} items')

            return OrderRequest(items=order_lines, request_date=request_date)

        except Exception as e:
            print(f'❌ EXTRACTION ERROR: {e}')
            return OrderRequest(items=[], request_date=request_date)

    def _generate_structured_quote(self, order_request: OrderRequest) -> Quote:
        """
        Generate a structured quote using Pydantic AI quote_agent.
        Returns a validated Quote object with Python-calculated totals.
        """
        quote_prompt = (
            f'Generate a quote for this pre-validated order.\n\n'
            f'COMPLETE ORDER DATA (DO NOT MODIFY):\n'
            f'{order_request.model_dump_json(indent=2)}\n\n'
            'MANDATORY PROCESS:\n'
            f'1. Quote ALL {len(order_request.items)} items from the order.items list above\n'
            '2. For EACH item:\n'
            '   - Use item.item_name EXACTLY as provided (do NOT modify)\n'
            '   - Use item.quantity EXACTLY as provided (do NOT modify)\n'
            '   - Use item.unit_price EXACTLY as provided (do NOT modify)\n'
            '   - Call calculate_volume_discount(item.quantity) to get discount info\n'
            '   - Set discount_percent from the tool result\n'
            '   - Calculate discounted_unit_price = item.unit_price x discount_multiplier\n'
            f'3. Return ALL {len(order_request.items)} items in your quote.items list\n'
            '4. For total and discounted_total: set them to 0.0 (Python will calculate)\n'
            '5. Generate friendly quote_text mentioning savings\n\n'
            'CRITICAL: This is a validated order. Do NOT add, remove, modify, or re-interpret items. '
            'Quote EXACTLY what was provided.'
        )

        result = self.quote_agent.run_sync(quote_prompt)
        quote = result.output

        # Python calculates totals for accuracy
        total = sum(item.quantity * item.unit_price for item in quote.items)
        discounted_total = round(
            sum(item.quantity * item.discounted_unit_price for item in quote.items)
        )

        return Quote(
            items=quote.items,
            total=total,
            discounted_total=discounted_total,
            quote_text=quote.quote_text,
        )

    def process_quote_request(self, request_text: str, request_date: str) -> str:
        """
        Main orchestration logic.
        """
        # Step 1: Extract (returns typed OrderRequest)
        order_request = self._extract_order_lines(request_text, request_date)
        if not order_request.items:
            return (
                "We apologize, but we cannot fulfill this order. Some items in your request "
                "are not available in our catalog. Please revise your request with items from "
                "our available product range."
            )

        # Step 2: Inventory Check
        inventory_prompt = (
            f'Check stock for these items as of {request_date}:\n'
            f'{order_request.model_dump_json(indent=2)}\n\n'
            'For each item in the items list, check stock and delivery estimates.'
        )

        inventory_result = self.inventory_agent.run_sync(inventory_prompt)
        inventory_check = inventory_result.output

        if not inventory_check.can_fulfill:
            return f'Ordering Error: {inventory_check.error}'

        # Step 3: Quote
        quote = self._generate_structured_quote(order_request)

        print('\n💰 QUOTE DEBUG:')
        print(f'   Total: ${quote.total:.2f}')
        print(f'   Discounted: ${quote.discounted_total}')
        print(f'   Items: {len(quote.items)} products quoted')

        # Step 4: Process Transactions
        quote = self.transaction_handler.process_order_transactions(
            order_request, quote, request_date
        )

        # Step 5: Format final output
        discounted_total = quote.discounted_total
        quote_text = quote.quote_text

        # Build metadata
        total_quantity = sum(item.quantity for item in order_request.items)
        metadata = {
            'job_type': 'event manager',
            'order_size': 'large' if total_quantity > 1000 else 'small',
            'event_type': 'meeting',
        }

        return f'{discounted_total}, {quote_text}, {json.dumps(metadata)}'


def build_orchestrator() -> Orchestrator:

    inventory_agent = Agent(
        model,
        output_type=InventoryCheck,
        system_prompt=(
            'You are an Inventory Agent. Process each item in the order:\n\n'
            'FOR EACH ITEM:\n'
            '1. Call get_db_stock_level(item_name, as_of_date) to check current stock\n'
            '2. If stock >= quantity: item is available, set needs_restock=false\n'
            '3. If stock < quantity:\n'
            '   - Call get_delivery_estimate(as_of_date, quantity) to check restock time\n'
            '   - Parse delivery date from response\n'
            '   - Set needs_restock=true and include delivery_date\n'
            '   - Check if delivery is within 14 days\n\n'
            'FINAL DECISION:\n'
            '- Set can_fulfill=true if ALL items can be fulfilled (either in stock OR restock <= 14 days)\n'
            '- Set can_fulfill=false ONLY if any item needs restock > 14 days\n'
            '- If can_fulfill=false, set error message explaining which item(s) take too long\n\n'
            'IMPORTANT: Call tools for EVERY item, even if previous items had issues.'
        ),
        tools=[get_db_stock_level, get_delivery_estimate, check_global_stock],
    )

    quote_agent = Agent(
        model,
        output_type=Quote,
        system_prompt=(
            'You are a Quoting Agent. You will receive a pre-validated OrderRequest with item details.\n\n'
            'YOUR JOB:\n'
            '1. Quote EXACTLY the items provided - do NOT add, remove, or modify items\n'
            '2. For EACH item in the order.items list:\n'
            '   - Call calculate_volume_discount(item.quantity) for accurate discount\n'
            '   - Calculate discounted_unit_price = item.unit_price × discount_multiplier (from tool)\n'
            '   - Keep item.item_name and item.quantity unchanged\n'
            '3. Calculate total = sum(unit_price × quantity) for ALL items\n'
            '4. Calculate discounted_total = sum(discounted_unit_price × quantity), ROUND to integer\n'
            '5. Generate brief, friendly quote_text\n\n'
            'STRICT RULES:\n'
            '- Return ALL items from the input order (same count)\n'
            '- Use EXACT item_name, quantity, unit_price from input\n'
            '- Call calculate_volume_discount for EVERY item (mandatory)\n'
            '- Do NOT interpret, match, or modify the order\n'
            '- Do NOT call search_past_quotes unless you want quote_text inspiration'
        ),
        tools=[calculate_volume_discount, search_past_quotes],
    )

    transaction_handler = TransactionHandler()

    return Orchestrator(
        model=model,
        inventory_agent=inventory_agent,
        quote_agent=quote_agent,
        transaction_handler=transaction_handler,
    )


# Run your test scenarios by writing them here. Make sure to keep track of them.


def run_test_scenarios():

    print('Initializing Database...')
    init_database(db_engine)
    try:
        quote_requests_sample = pd.read_csv('quote_requests_sample.csv')
        quote_requests_sample['request_date'] = pd.to_datetime(
            quote_requests_sample['request_date'], format='%m/%d/%y', errors='coerce'
        )
        quote_requests_sample.dropna(subset=['request_date'], inplace=True)
        quote_requests_sample = quote_requests_sample.sort_values('request_date')
    except Exception as e:
        print(f'FATAL: Error loading test data: {e}')
        return None

    quote_requests_sample = pd.read_csv('quote_requests_sample.csv')

    # Sort by date
    quote_requests_sample['request_date'] = pd.to_datetime(
        quote_requests_sample['request_date']
    )
    quote_requests_sample = quote_requests_sample.sort_values('request_date')

    # Get initial state
    initial_date = quote_requests_sample['request_date'].min().strftime('%Y-%m-%d')
    report = generate_financial_report(initial_date)
    current_cash = report['cash_balance']
    current_inventory = report['inventory_value']

    ############
    ############
    ############
    # INITIALIZE YOUR MULTI AGENT SYSTEM HERE
    ############
    ############
    ############

    orchestrator = build_orchestrator()

    results = []
    for idx, row in quote_requests_sample.iterrows():
        request_date = row['request_date'].strftime('%Y-%m-%d')

        print(f'\n=== Request {idx + 1} ===')
        print(f"Context: {row['job']} organizing {row['event']}")
        print(f'Request Date: {request_date}')
        print(f'Cash Balance: ${current_cash:.2f}')
        print(f'Inventory Value: ${current_inventory:.2f}')

        # Process request
        request_text = row['request']

        ############
        ############
        ############
        # USE YOUR MULTI AGENT SYSTEM TO HANDLE THE REQUEST
        ############
        ############
        ############

        response = orchestrator.process_quote_request(request_text, request_date)

        # Update state
        report = generate_financial_report(request_date)
        current_cash = report['cash_balance']
        current_inventory = report['inventory_value']

        print(f'Response: {response}')
        print(f'Updated Cash: ${current_cash:.2f}')
        print(f'Updated Inventory: ${current_inventory:.2f}')

        results.append(
            {
                'request_id': idx + 1,
                'request_date': request_date,
                'cash_balance': current_cash,
                'inventory_value': current_inventory,
                'response': response,
            }
        )

        time.sleep(1)

    # Final report
    final_date = quote_requests_sample['request_date'].max().strftime('%Y-%m-%d')
    final_report = generate_financial_report(final_date)
    print('\n===== FINAL FINANCIAL REPORT =====')
    print(f"Final Cash: ${final_report['cash_balance']:.2f}")
    print(f"Final Inventory: ${final_report['inventory_value']:.2f}")

    # Save results
    pd.DataFrame(results).to_csv('test_results.csv', index=False)
    return results


if __name__ == '__main__':
    results = run_test_scenarios()
