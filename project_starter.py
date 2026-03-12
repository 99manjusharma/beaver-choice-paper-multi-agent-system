"""
=============================================================================
Beaver's Choice Paper Company — Multi-Agent System
=============================================================================
Framework  : OpenAI SDK (function calling / tool use)
Model      : gpt-4o  via Vocareum OpenAI-compatible proxy
Database   : SQLite  via SQLAlchemy
Agents     : 4  (Orchestrator + 3 Worker Agents)
=============================================================================

AGENT ARCHITECTURE
------------------
1. Orchestrator Agent  — parses customer requests, routes to workers,
                         assembles the final customer-facing response.
2. Inventory Agent     — checks stock levels, triggers reorders when stock
                         falls below the minimum threshold.
3. Quoting Agent       — searches quote history, calculates prices and
                         applies bulk discounts where appropriate.
4. Order Agent         — verifies cash & stock, records sales transactions,
                         returns supplier delivery estimates.
=============================================================================
"""

# ---------------------------------------------------------------------------
# Standard-library & third-party imports
# ---------------------------------------------------------------------------
import os
import json
import time
import ast

import dotenv
import pandas as pd
import numpy as np

from datetime import datetime, timedelta
from typing import Dict, List, Union

from openai import OpenAI
from sqlalchemy import create_engine, Engine
from sqlalchemy.sql import text

# ---------------------------------------------------------------------------
# Environment & global singletons
# ---------------------------------------------------------------------------
dotenv.load_dotenv()

# OpenAI-compatible client pointing at the Vocareum proxy
client = OpenAI(
    api_key=os.getenv("UDACITY_OPENAI_API_KEY"),
    base_url="https://openai.vocareum.com/v1",
)

# The LLM model name used by the Vocareum proxy
MODEL = "gpt-4o"

# SQLite database engine (file created in the working directory)
db_engine = create_engine("sqlite:///munder_difflin.db")

# ---------------------------------------------------------------------------
# Master catalogue of every paper / product the company sells
# ---------------------------------------------------------------------------
paper_supplies = [
    {"item_name": "A4 paper",                              "category": "paper",        "unit_price": 0.05},
    {"item_name": "Letter-sized paper",                    "category": "paper",        "unit_price": 0.06},
    {"item_name": "Cardstock",                             "category": "paper",        "unit_price": 0.15},
    {"item_name": "Colored paper",                         "category": "paper",        "unit_price": 0.10},
    {"item_name": "Glossy paper",                          "category": "paper",        "unit_price": 0.20},
    {"item_name": "Matte paper",                           "category": "paper",        "unit_price": 0.18},
    {"item_name": "Recycled paper",                        "category": "paper",        "unit_price": 0.08},
    {"item_name": "Eco-friendly paper",                    "category": "paper",        "unit_price": 0.12},
    {"item_name": "Poster paper",                          "category": "paper",        "unit_price": 0.25},
    {"item_name": "Banner paper",                          "category": "paper",        "unit_price": 0.30},
    {"item_name": "Kraft paper",                           "category": "paper",        "unit_price": 0.10},
    {"item_name": "Construction paper",                    "category": "paper",        "unit_price": 0.07},
    {"item_name": "Wrapping paper",                        "category": "paper",        "unit_price": 0.15},
    {"item_name": "Glitter paper",                         "category": "paper",        "unit_price": 0.22},
    {"item_name": "Decorative paper",                      "category": "paper",        "unit_price": 0.18},
    {"item_name": "Letterhead paper",                      "category": "paper",        "unit_price": 0.12},
    {"item_name": "Legal-size paper",                      "category": "paper",        "unit_price": 0.08},
    {"item_name": "Crepe paper",                           "category": "paper",        "unit_price": 0.05},
    {"item_name": "Photo paper",                           "category": "paper",        "unit_price": 0.25},
    {"item_name": "Uncoated paper",                        "category": "paper",        "unit_price": 0.06},
    {"item_name": "Butcher paper",                         "category": "paper",        "unit_price": 0.10},
    {"item_name": "Heavyweight paper",                     "category": "paper",        "unit_price": 0.20},
    {"item_name": "Standard copy paper",                   "category": "paper",        "unit_price": 0.04},
    {"item_name": "Bright-colored paper",                  "category": "paper",        "unit_price": 0.12},
    {"item_name": "Patterned paper",                       "category": "paper",        "unit_price": 0.15},
    {"item_name": "Paper plates",                          "category": "product",      "unit_price": 0.10},
    {"item_name": "Paper cups",                            "category": "product",      "unit_price": 0.08},
    {"item_name": "Paper napkins",                         "category": "product",      "unit_price": 0.02},
    {"item_name": "Disposable cups",                       "category": "product",      "unit_price": 0.10},
    {"item_name": "Table covers",                          "category": "product",      "unit_price": 1.50},
    {"item_name": "Envelopes",                             "category": "product",      "unit_price": 0.05},
    {"item_name": "Sticky notes",                          "category": "product",      "unit_price": 0.03},
    {"item_name": "Notepads",                              "category": "product",      "unit_price": 2.00},
    {"item_name": "Invitation cards",                      "category": "product",      "unit_price": 0.50},
    {"item_name": "Flyers",                                "category": "product",      "unit_price": 0.15},
    {"item_name": "Party streamers",                       "category": "product",      "unit_price": 0.05},
    {"item_name": "Decorative adhesive tape (washi tape)", "category": "product",      "unit_price": 0.20},
    {"item_name": "Paper party bags",                      "category": "product",      "unit_price": 0.25},
    {"item_name": "Name tags with lanyards",               "category": "product",      "unit_price": 0.75},
    {"item_name": "Presentation folders",                  "category": "product",      "unit_price": 0.50},
    {"item_name": "Large poster paper (24x36 inches)",     "category": "large_format", "unit_price": 1.00},
    {"item_name": "Rolls of banner paper (36-inch width)", "category": "large_format", "unit_price": 2.50},
    {"item_name": "100 lb cover stock",                    "category": "specialty",    "unit_price": 0.50},
    {"item_name": "80 lb text paper",                      "category": "specialty",    "unit_price": 0.40},
    {"item_name": "250 gsm cardstock",                     "category": "specialty",    "unit_price": 0.30},
    {"item_name": "220 gsm poster paper",                  "category": "specialty",    "unit_price": 0.35},
]

# Build a quick lookup dict: item_name → unit_price
PRICE_LOOKUP: Dict[str, float] = {
    item["item_name"]: item["unit_price"] for item in paper_supplies
}

# ---------------------------------------------------------------------------
#   HELPER FUNCTIONS  
# ---------------------------------------------------------------------------

def generate_sample_inventory(paper_supplies: list,
                               coverage: float = 0.4,
                               seed: int = 137) -> pd.DataFrame:
    """
    Generate inventory for a random subset of the paper catalogue.

    Randomly selects `coverage` × N items, assigns each a stock level
    between 200–800 units and a minimum reorder threshold of 50–150 units.

    Args:
        paper_supplies : Full product catalogue list.
        coverage       : Fraction of items to stock (default 0.4 → 40 %).
        seed           : Random seed for reproducibility (default 137).

    Returns:
        pd.DataFrame with columns: item_name, category, unit_price,
                                   current_stock, min_stock_level.
    """
    np.random.seed(seed)
    num_items = int(len(paper_supplies) * coverage)
    selected_indices = np.random.choice(range(len(paper_supplies)),
                                        size=num_items, replace=False)
    selected_items = [paper_supplies[i] for i in selected_indices]

    inventory = []
    for item in selected_items:
        inventory.append({
            "item_name":       item["item_name"],
            "category":        item["category"],
            "unit_price":      item["unit_price"],
            "current_stock":   np.random.randint(200, 800),
            "min_stock_level": np.random.randint(50, 150),
        })
    return pd.DataFrame(inventory)


def init_database(db_engine: Engine = db_engine, seed: int = 137) -> Engine:
    """
    Initialise the SQLite database with all required tables and seed data.

    Creates tables: transactions, quote_requests, quotes, inventory.
    Seeds $50,000 starting cash and initial stock-order transactions.

    Args:
        db_engine : SQLAlchemy engine (defaults to global db_engine).
        seed      : Random seed for inventory generation.

    Returns:
        The same engine after all tables are created and seeded.
    """
    try:
        # 1. Empty transactions schema
        transactions_schema = pd.DataFrame({
            "id": [], "item_name": [], "transaction_type": [],
            "units": [], "price": [], "transaction_date": [],
        })
        transactions_schema.to_sql("transactions", db_engine,
                                   if_exists="replace", index=False)

        initial_date = datetime(2025, 1, 1).isoformat()

        # 2. quote_requests table
        quote_requests_df = pd.read_csv("quote_requests.csv")
        quote_requests_df["id"] = range(1, len(quote_requests_df) + 1)
        quote_requests_df.to_sql("quote_requests", db_engine,
                                 if_exists="replace", index=False)

        # 3. quotes table
        quotes_df = pd.read_csv("quotes.csv")
        quotes_df["request_id"] = range(1, len(quotes_df) + 1)
        quotes_df["order_date"] = initial_date

        if "request_metadata" in quotes_df.columns:
            quotes_df["request_metadata"] = quotes_df["request_metadata"].apply(
                lambda x: ast.literal_eval(x) if isinstance(x, str) else x
            )
            quotes_df["job_type"]   = quotes_df["request_metadata"].apply(lambda x: x.get("job_type", ""))
            quotes_df["order_size"] = quotes_df["request_metadata"].apply(lambda x: x.get("order_size", ""))
            quotes_df["event_type"] = quotes_df["request_metadata"].apply(lambda x: x.get("event_type", ""))

        quotes_df = quotes_df[[
            "request_id", "total_amount", "quote_explanation",
            "order_date", "job_type", "order_size", "event_type",
        ]]
        quotes_df.to_sql("quotes", db_engine, if_exists="replace", index=False)

        # 4. Inventory + seed transactions
        inventory_df = generate_sample_inventory(paper_supplies, seed=seed)
        initial_transactions = [{
            "item_name": None, "transaction_type": "sales",
            "units": None, "price": 50000.0, "transaction_date": initial_date,
        }]
        for _, item in inventory_df.iterrows():
            initial_transactions.append({
                "item_name":        item["item_name"],
                "transaction_type": "stock_orders",
                "units":            item["current_stock"],
                "price":            item["current_stock"] * item["unit_price"],
                "transaction_date": initial_date,
            })

        pd.DataFrame(initial_transactions).to_sql(
            "transactions", db_engine, if_exists="append", index=False
        )
        inventory_df.to_sql("inventory", db_engine,
                            if_exists="replace", index=False)

        print("✅ Database initialised successfully.")
        return db_engine

    except Exception as e:
        print(f"❌ Error initialising database: {e}")
        raise


def create_transaction(item_name: str,
                       transaction_type: str,
                       quantity: int,
                       price: float,
                       date: Union[str, datetime]) -> int:
    """
    Record a stock order or sales transaction in the database.

    Args:
        item_name        : Name of the item being bought or sold.
        transaction_type : 'stock_orders' (buying stock) or 'sales' (selling).
        quantity         : Number of units involved.
        price            : Total monetary value of the transaction.
        date             : ISO date string or datetime object.

    Returns:
        Integer ID of the newly inserted transaction row.
    """
    try:
        date_str = date.isoformat() if isinstance(date, datetime) else date

        if transaction_type not in {"stock_orders", "sales"}:
            raise ValueError("transaction_type must be 'stock_orders' or 'sales'")

        transaction = pd.DataFrame([{
            "item_name":        item_name,
            "transaction_type": transaction_type,
            "units":            quantity,
            "price":            price,
            "transaction_date": date_str,
        }])
        transaction.to_sql("transactions", db_engine,
                           if_exists="append", index=False)

        result = pd.read_sql("SELECT last_insert_rowid() as id", db_engine)
        return int(result.iloc[0]["id"])

    except Exception as e:
        print(f"❌ Error creating transaction: {e}")
        raise


def get_all_inventory(as_of_date: str) -> Dict[str, int]:
    """
    Return a snapshot of all items with positive stock as of the given date.

    Calculates net stock per item: sum(stock_orders) − sum(sales).

    Args:
        as_of_date : ISO date string (YYYY-MM-DD).

    Returns:
        Dict mapping item_name → current_stock (only items with stock > 0).
    """
    query = """
        SELECT item_name,
               SUM(CASE
                   WHEN transaction_type = 'stock_orders' THEN units
                   WHEN transaction_type = 'sales'        THEN -units
                   ELSE 0
               END) AS stock
        FROM transactions
        WHERE item_name IS NOT NULL
          AND transaction_date <= :as_of_date
        GROUP BY item_name
        HAVING stock > 0
    """
    result = pd.read_sql(query, db_engine, params={"as_of_date": as_of_date})
    return dict(zip(result["item_name"], result["stock"]))


def get_stock_level(item_name: str,
                    as_of_date: Union[str, datetime]) -> pd.DataFrame:
    """
    Retrieve the current stock level for a single item as of a given date.

    Args:
        item_name  : Exact item name as stored in the database.
        as_of_date : ISO date string or datetime object.

    Returns:
        Single-row DataFrame with columns: item_name, current_stock.
    """
    if isinstance(as_of_date, datetime):
        as_of_date = as_of_date.isoformat()

    stock_query = """
        SELECT item_name,
               COALESCE(SUM(CASE
                   WHEN transaction_type = 'stock_orders' THEN units
                   WHEN transaction_type = 'sales'        THEN -units
                   ELSE 0
               END), 0) AS current_stock
        FROM transactions
        WHERE item_name   = :item_name
          AND transaction_date <= :as_of_date
    """
    return pd.read_sql(stock_query, db_engine,
                       params={"item_name": item_name, "as_of_date": as_of_date})


def get_supplier_delivery_date(input_date_str: str, quantity: int) -> str:
    """
    Estimate the supplier delivery date based on order quantity.

    Lead-time rules:
        ≤ 10 units   → same day  (0 days)
        11–100       → 1 day
        101–1 000    → 4 days
        > 1 000      → 7 days

    Args:
        input_date_str : Starting date in ISO format (YYYY-MM-DD).
        quantity       : Number of units ordered.

    Returns:
        Estimated delivery date as ISO string (YYYY-MM-DD).
    """
    print(f"FUNC (get_supplier_delivery_date): qty={quantity} from '{input_date_str}'")
    try:
        input_date_dt = datetime.fromisoformat(input_date_str.split("T")[0])
    except (ValueError, TypeError):
        print(f"WARN: Invalid date '{input_date_str}', using today.")
        input_date_dt = datetime.now()

    if quantity <= 10:
        days = 0
    elif quantity <= 100:
        days = 1
    elif quantity <= 1000:
        days = 4
    else:
        days = 7

    return (input_date_dt + timedelta(days=days)).strftime("%Y-%m-%d")


def get_cash_balance(as_of_date: Union[str, datetime]) -> float:
    """
    Calculate the company's net cash balance up to a given date.

    Formula: total sales revenue − total stock purchase costs.

    Args:
        as_of_date : ISO date string or datetime object.

    Returns:
        Float representing the net cash available.
    """
    try:
        if isinstance(as_of_date, datetime):
            as_of_date = as_of_date.isoformat()

        transactions = pd.read_sql(
            "SELECT * FROM transactions WHERE transaction_date <= :as_of_date",
            db_engine, params={"as_of_date": as_of_date},
        )
        if not transactions.empty:
            total_sales     = transactions.loc[transactions["transaction_type"] == "sales",       "price"].sum()
            total_purchases = transactions.loc[transactions["transaction_type"] == "stock_orders", "price"].sum()
            return float(total_sales - total_purchases)
        return 0.0

    except Exception as e:
        print(f"❌ Error getting cash balance: {e}")
        return 0.0


def generate_financial_report(as_of_date: Union[str, datetime]) -> Dict:
    """
    Produce a complete financial snapshot for the company.

    Includes cash balance, inventory valuation, total assets,
    itemised inventory breakdown, and the top-5 best-selling products.

    Args:
        as_of_date : ISO date string or datetime object.

    Returns:
        Dict with keys: as_of_date, cash_balance, inventory_value,
                        total_assets, inventory_summary, top_selling_products.
    """
    if isinstance(as_of_date, datetime):
        as_of_date = as_of_date.isoformat()

    cash         = get_cash_balance(as_of_date)
    inventory_df = pd.read_sql("SELECT * FROM inventory", db_engine)
    inventory_value   = 0.0
    inventory_summary = []

    for _, item in inventory_df.iterrows():
        stock_info = get_stock_level(item["item_name"], as_of_date)
        stock      = stock_info["current_stock"].iloc[0]
        item_value = stock * item["unit_price"]
        inventory_value += item_value
        inventory_summary.append({
            "item_name":  item["item_name"],
            "stock":      stock,
            "unit_price": item["unit_price"],
            "value":      item_value,
        })

    top_sales_query = """
        SELECT item_name,
               SUM(units) AS total_units,
               SUM(price) AS total_revenue
        FROM transactions
        WHERE transaction_type = 'sales'
          AND transaction_date <= :date
        GROUP BY item_name
        ORDER BY total_revenue DESC
        LIMIT 5
    """
    top_sales = pd.read_sql(top_sales_query, db_engine,
                            params={"date": as_of_date})

    return {
        "as_of_date":          as_of_date,
        "cash_balance":        cash,
        "inventory_value":     inventory_value,
        "total_assets":        cash + inventory_value,
        "inventory_summary":   inventory_summary,
        "top_selling_products": top_sales.to_dict(orient="records"),
    }


def search_quote_history(search_terms: List[str], limit: int = 5) -> List[Dict]:
    """
    Retrieve historical quotes matching any of the provided search terms.

    Searches both the original customer request text and the quote explanation
    for each keyword using case-insensitive LIKE matching.

    Args:
        search_terms : List of keywords to search for.
        limit        : Maximum number of results to return (default 5).

    Returns:
        List of dicts, each representing a matching historical quote.
    """
    conditions = []
    params     = {}

    for i, term in enumerate(search_terms):
        param_name = f"term_{i}"
        conditions.append(
            f"(LOWER(qr.response) LIKE :{param_name} OR "
            f"LOWER(q.quote_explanation) LIKE :{param_name})"
        )
        params[param_name] = f"%{term.lower()}%"

    where_clause = " AND ".join(conditions) if conditions else "1=1"

    query = f"""
        SELECT qr.response       AS original_request,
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
    with db_engine.connect() as conn:
        result = conn.execute(text(query), params)
        return [dict(row._mapping) for row in result]


# ---------------------------------------------------------------------------
#   TOOL DEFINITIONS  
# Each tool is a JSON schema consumed by the OpenAI function-calling API.
# ---------------------------------------------------------------------------

# ── Inventory Agent tools ───────────────────────────────────────────────────
INVENTORY_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_all_inventory",
            "description": (
                "Retrieve all items currently in stock as of a given date. "
                "Returns a dictionary mapping item names to available quantities."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "as_of_date": {
                        "type": "string",
                        "description": "ISO date string (YYYY-MM-DD) for the inventory snapshot.",
                    }
                },
                "required": ["as_of_date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_stock_level",
            "description": (
                "Check the stock level of a specific item as of a given date."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "item_name": {
                        "type": "string",
                        "description": "Exact name of the item to check.",
                    },
                    "as_of_date": {
                        "type": "string",
                        "description": "ISO date string (YYYY-MM-DD).",
                    },
                },
                "required": ["item_name", "as_of_date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_supplier_delivery_date",
            "description": (
                "Estimate when a supplier reorder will arrive based on quantity. "
                "Use this when stock is low and a restock is needed."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "input_date_str": {
                        "type": "string",
                        "description": "Starting date for the order (YYYY-MM-DD).",
                    },
                    "quantity": {
                        "type": "integer",
                        "description": "Number of units being ordered from the supplier.",
                    },
                },
                "required": ["input_date_str", "quantity"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_transaction",
            "description": (
                "Record a stock reorder transaction when inventory falls below "
                "the minimum threshold. Use transaction_type='stock_orders'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "item_name":        {"type": "string",  "description": "Name of the item being restocked."},
                    "transaction_type": {"type": "string",  "description": "Must be 'stock_orders' for a reorder."},
                    "quantity":         {"type": "integer", "description": "Units being ordered from the supplier."},
                    "price":            {"type": "number",  "description": "Total cost of the reorder."},
                    "date":             {"type": "string",  "description": "ISO date string for the transaction."},
                },
                "required": ["item_name", "transaction_type", "quantity", "price", "date"],
            },
        },
    },
]

#  Quoting Agent tools 
QUOTING_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_quote_history",
            "description": (
                "Search past quotes using keywords to find relevant historical pricing. "
                "Use terms from the customer request such as item types and event type."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "search_terms": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of keywords to search in quote history.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max number of historical quotes to retrieve (default 5).",
                    },
                },
                "required": ["search_terms"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_all_inventory",
            "description": "Get all available inventory to confirm which items can be quoted.",
            "parameters": {
                "type": "object",
                "properties": {
                    "as_of_date": {
                        "type": "string",
                        "description": "ISO date string (YYYY-MM-DD).",
                    }
                },
                "required": ["as_of_date"],
            },
        },
    },
]

#  Order Agent tools 
ORDER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_cash_balance",
            "description": "Get the current cash balance to verify the company can afford a restock.",
            "parameters": {
                "type": "object",
                "properties": {
                    "as_of_date": {
                        "type": "string",
                        "description": "ISO date string (YYYY-MM-DD).",
                    }
                },
                "required": ["as_of_date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_stock_level",
            "description": "Verify available stock for an item before recording a sale.",
            "parameters": {
                "type": "object",
                "properties": {
                    "item_name":  {"type": "string", "description": "Name of the item."},
                    "as_of_date": {"type": "string", "description": "ISO date string (YYYY-MM-DD)."},
                },
                "required": ["item_name", "as_of_date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_transaction",
            "description": (
                "Record a completed sales transaction in the database. "
                "Use transaction_type='sales'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "item_name":        {"type": "string",  "description": "Item sold."},
                    "transaction_type": {"type": "string",  "description": "Must be 'sales'."},
                    "quantity":         {"type": "integer", "description": "Units sold."},
                    "price":            {"type": "number",  "description": "Total sale price."},
                    "date":             {"type": "string",  "description": "ISO date string."},
                },
                "required": ["item_name", "transaction_type", "quantity", "price", "date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_supplier_delivery_date",
            "description": "Estimate delivery date so it can be communicated to the customer.",
            "parameters": {
                "type": "object",
                "properties": {
                    "input_date_str": {"type": "string",  "description": "Order start date (YYYY-MM-DD)."},
                    "quantity":       {"type": "integer", "description": "Total units ordered."},
                },
                "required": ["input_date_str", "quantity"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_financial_report",
            "description": "Generate a financial summary after completing a sale.",
            "parameters": {
                "type": "object",
                "properties": {
                    "as_of_date": {
                        "type": "string",
                        "description": "ISO date string (YYYY-MM-DD).",
                    }
                },
                "required": ["as_of_date"],
            },
        },
    },
]


# ---------------------------------------------------------------------------
#   TOOL EXECUTION DISPATCHER  
# Routes tool-call names from the LLM to the actual Python functions.
# ---------------------------------------------------------------------------

def execute_tool(tool_name: str, tool_args: dict):
    """
    Execute a named tool with the provided arguments.

    This dispatcher maps LLM tool-call names to the corresponding
    Python helper functions and returns their results.

    Args:
        tool_name : The function name requested by the LLM.
        tool_args : Dictionary of arguments parsed from the LLM response.

    Returns:
        The result of the called helper function (any type).
    """
    print(f"  🔧 Tool called: {tool_name}({tool_args})")

    if tool_name == "get_all_inventory":
        return get_all_inventory(tool_args["as_of_date"])

    elif tool_name == "get_stock_level":
        df = get_stock_level(tool_args["item_name"], tool_args["as_of_date"])
        return df.to_dict(orient="records")

    elif tool_name == "get_supplier_delivery_date":
        return get_supplier_delivery_date(
            tool_args["input_date_str"], tool_args["quantity"]
        )

    elif tool_name == "create_transaction":
        return create_transaction(
            tool_args["item_name"],
            tool_args["transaction_type"],
            tool_args["quantity"],
            tool_args["price"],
            tool_args["date"],
        )

    elif tool_name == "get_cash_balance":
        return get_cash_balance(tool_args["as_of_date"])

    elif tool_name == "generate_financial_report":
        return generate_financial_report(tool_args["as_of_date"])

    elif tool_name == "search_quote_history":
        return search_quote_history(
            tool_args["search_terms"],
            tool_args.get("limit", 5),
        )

    else:
        return {"error": f"Unknown tool: {tool_name}"}


# ---------------------------------------------------------------------------
#   AGENT RUNNER  
# Generic agentic loop: sends messages to the LLM, executes tool calls,
# feeds results back, and repeats until the model returns a final answer.
# ---------------------------------------------------------------------------

def run_agent(system_prompt: str,
              user_message: str,
              tools: list,
              max_iterations: int = 8) -> str:
    """
    Run an agentic loop for a single worker agent.

    Sends the user message to the LLM with the provided tools. If the
    model requests a tool call, the tool is executed and the result is
    appended to the conversation. This continues until the model produces
    a plain-text final response or the iteration limit is reached.

    Args:
        system_prompt  : The agent's role and instructions.
        user_message   : The task description for this agent.
        tools          : List of tool schemas available to this agent.
        max_iterations : Safety limit on the number of tool-call rounds.

    Returns:
        The agent's final text response as a string.
    """
    messages = [
        {"role": "system",  "content": system_prompt},
        {"role": "user",    "content": user_message},
    ]

    for iteration in range(max_iterations):
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )

        choice = response.choices[0]

        #  Model wants to call tools 
        if choice.finish_reason == "tool_calls":
            assistant_message = choice.message
            messages.append(assistant_message)

            for tool_call in assistant_message.tool_calls:
                tool_name = tool_call.function.name
                tool_args = json.loads(tool_call.function.arguments)
                tool_result = execute_tool(tool_name, tool_args)

                messages.append({
                    "role":         "tool",
                    "tool_call_id": tool_call.id,
                    "content":      json.dumps(tool_result, default=str),
                })

        #  Model returned a final answer 
        else:
            return choice.message.content or "No response generated."

    return "Max iterations reached without a final answer."


# ---------------------------------------------------------------------------
#   WORKER AGENTS  
# ---------------------------------------------------------------------------

def inventory_agent(request: str, request_date: str) -> str:
    """
    Inventory Agent — checks stock levels and triggers reorders if needed.

    Analyses the customer request to identify which items are required,
    checks their current stock, and places a reorder for any item that
    falls below its minimum stock level after the sale would be processed.

    Args:
        request      : The customer's original request text.
        request_date : ISO date string of the request (YYYY-MM-DD).

    Returns:
        A text summary of available stock and any reorders placed.
    """
    system_prompt = """You are the Inventory Agent for Beaver's Choice Paper Company.

Your responsibilities:
1. Check current stock levels for items mentioned in the customer request.
2. Identify items that are available and their quantities.
3. Flag any items that are out of stock or have insufficient quantity.
4. If an item's stock after a potential sale would fall below 150 units,
   place a reorder of 500 units using create_transaction with type 'stock_orders'.
5. Report clearly which items are available, which are insufficient,
   and any reorders placed.

Be precise with item names — use the exact names from the inventory.
Always check get_all_inventory first to see what is available."""

    user_message = f"""
Customer Request: {request}
Request Date: {request_date}

Please check inventory for all items mentioned in this request and report:
- Which items are available and their current stock levels
- Which items are out of stock or insufficient
- Any reorders you have placed
"""
    return run_agent(system_prompt, user_message, INVENTORY_TOOLS)


def quoting_agent(request: str, request_date: str,
                  inventory_report: str) -> str:
    """
    Quoting Agent — generates a competitive, itemised price quote.

    Uses historical quote data to inform pricing, applies a 10% bulk
    discount for orders totalling 500+ units, and provides a clear
    explanation of the pricing for the customer.

    Args:
        request          : The customer's original request text.
        request_date     : ISO date string of the request.
        inventory_report : Summary from the Inventory Agent.

    Returns:
        A customer-facing quote with itemised pricing and total.
    """
    # Build a compact price reference for the prompt
    price_reference = "\n".join(
        f"  - {item['item_name']}: ${item['unit_price']:.2f} per unit"
        for item in paper_supplies
    )

    system_prompt = f"""You are the Quoting Agent for Beaver's Choice Paper Company.

Your responsibilities:
1. Search quote history for similar past orders to inform your pricing.
2. Calculate prices using the official price list below.
3. Apply a 10% bulk discount when the total order quantity is 500+ units.
4. Only quote items that are confirmed as available in the inventory report.
5. Provide a clear, itemised quote with a total amount.
6. Include a friendly explanation of your pricing decisions.

OFFICIAL PRICE LIST:
{price_reference}

DISCOUNT POLICY:
- Orders of 500+ total units: 10% discount on the entire order
- Orders of 1000+ total units: 15% discount on the entire order
- Always round totals to the nearest dollar

Do NOT reveal internal cost structures or profit margins."""

    user_message = f"""
Customer Request: {request}
Request Date: {request_date}

Inventory Report from Inventory Agent:
{inventory_report}

Please generate a competitive quote for all available items in this request.
Search quote history for similar orders first to ensure competitive pricing.
"""
    return run_agent(system_prompt, user_message, QUOTING_TOOLS)


def order_agent(request: str, request_date: str,
                quote: str, inventory_report: str) -> str:
    """
    Order Fulfilment Agent — finalises the sale and records the transaction.

    Verifies the company has sufficient cash and stock, records a sales
    transaction for each item sold, and returns a delivery estimate.

    Args:
        request          : The customer's original request text.
        request_date     : ISO date string of the request.
        quote            : The price quote from the Quoting Agent.
        inventory_report : Stock availability from the Inventory Agent.

    Returns:
        An order confirmation or a clear explanation of why the order
        cannot be fulfilled.
    """
    system_prompt = """You are the Order Fulfilment Agent for Beaver's Choice Paper Company.

Your responsibilities:
1. Verify the company has sufficient cash balance to cover any restocking costs.
2. Verify stock is available for each item in the order (use get_stock_level).
3. For each item that can be fulfilled:
   - Record a sales transaction using create_transaction with type='sales'.
   - The price for each line item should match the quoted price.
4. Get the supplier delivery date for the total order quantity.
5. Return a clear order confirmation including:
   - Items fulfilled and quantities
   - Total amount charged
   - Expected delivery date
6. If an item cannot be fulfilled (insufficient stock), clearly state why.

Important: Only record transactions for items that actually have sufficient stock.
Do not reveal internal cash balance or profit margins to the customer."""

    user_message = f"""
Customer Request: {request}
Request Date: {request_date}

Quote from Quoting Agent:
{quote}

Inventory Report:
{inventory_report}

Please process this order. Verify stock and cash, record all sales transactions,
and provide an order confirmation with delivery date.
"""
    return run_agent(system_prompt, user_message, ORDER_TOOLS)


# ---------------------------------------------------------------------------
#   ORCHESTRATOR AGENT  
# ---------------------------------------------------------------------------

def orchestrator_agent(request: str, request_date: str) -> str:
    """
    Orchestrator Agent — coordinates all worker agents end-to-end.

    This is the main entry point for each customer request. It:
    1. Calls the Inventory Agent to check stock availability.
    2. Calls the Quoting Agent to generate a price quote.
    3. Calls the Order Agent to finalise the transaction.
    4. Assembles a single, professional customer-facing response.

    Args:
        request      : Full customer request text (may include date suffix).
        request_date : ISO date string of the request (YYYY-MM-DD).

    Returns:
        A complete customer-facing response string.
    """
    print(f"\n{'='*60}")
    print(f"🎯 ORCHESTRATOR processing request for {request_date}")
    print(f"{'='*60}")

    #  Step 1: Inventory check
    print("\n📦 [1/3] Running Inventory Agent...")
    try:
        inventory_report = inventory_agent(request, request_date)
        print(f"  Inventory Report: {inventory_report[:120]}...")
    except Exception as e:
        inventory_report = f"Inventory check failed: {e}"
        print(f"  ❌ {inventory_report}")

    #  Step 2: Generate quote 
    print("\n💰 [2/3] Running Quoting Agent...")
    try:
        quote = quoting_agent(request, request_date, inventory_report)
        print(f"  Quote: {quote[:120]}...")
    except Exception as e:
        quote = f"Quote generation failed: {e}"
        print(f"  ❌ {quote}")

    #  Step 3: Fulfil order 
    print("\n✅ [3/3] Running Order Fulfilment Agent...")
    try:
        order_confirmation = order_agent(
            request, request_date, quote, inventory_report
        )
        print(f"  Confirmation: {order_confirmation[:120]}...")
    except Exception as e:
        order_confirmation = f"Order processing failed: {e}"
        print(f"  ❌ {order_confirmation}")

    #  Step 4: Assemble final customer response 
    final_response = f"""
=== BEAVER'S CHOICE PAPER COMPANY ===
Date: {request_date}

QUOTE SUMMARY:
{quote}

ORDER CONFIRMATION:
{order_confirmation}
""".strip()

    return final_response


# ---------------------------------------------------------------------------
#   TEST SCENARIO RUNNER  
# ---------------------------------------------------------------------------

def run_test_scenarios():
    """
    Run all requests from quote_requests_sample.csv through the multi-agent
    system and save results to test_results.csv.

    For each request:
    - Tracks cash balance and inventory value before and after
    - Records the agent response
    - Saves all results to test_results.csv
    """
    print("🚀 Initialising Database...")
    init_database()

    # Load and prepare test data
    try:
        quote_requests_sample = pd.read_csv("quote_requests_sample.csv")
        quote_requests_sample["request_date"] = pd.to_datetime(
            quote_requests_sample["request_date"], format="%m/%d/%y", errors="coerce"
        )
        quote_requests_sample.dropna(subset=["request_date"], inplace=True)
        quote_requests_sample = quote_requests_sample.sort_values("request_date")
    except Exception as e:
        print(f"❌ FATAL: Error loading test data: {e}")
        return

    # Initial financial state
    initial_date = quote_requests_sample["request_date"].min().strftime("%Y-%m-%d")
    report           = generate_financial_report(initial_date)
    current_cash     = report["cash_balance"]
    current_inventory = report["inventory_value"]

    print(f"\n📊 Initial State:")
    print(f"   Cash Balance   : ${current_cash:,.2f}")
    print(f"   Inventory Value: ${current_inventory:,.2f}")

    results = []

    for idx, row in quote_requests_sample.iterrows():
        request_date = row["request_date"].strftime("%Y-%m-%d")

        print(f"\n{'='*60}")
        print(f"📋 Request {idx+1}/{len(quote_requests_sample)}")
        print(f"   Context : {row['job']} organising {row['event']}")
        print(f"   Date    : {request_date}")
        print(f"   Cash    : ${current_cash:,.2f}")
        print(f"   Inv.    : ${current_inventory:,.2f}")

        # Append date context to the request
        request_with_date = (
            f"{row['request']} (Date of request: {request_date})"
        )

        #  Run the multi-agent system 
        try:
            response = orchestrator_agent(request_with_date, request_date)
        except Exception as e:
            response = f"System error processing request: {e}"
            print(f"❌ Agent error: {e}")

        # Update financial state
        report            = generate_financial_report(request_date)
        current_cash      = report["cash_balance"]
        current_inventory = report["inventory_value"]

        print(f"\n💬 Response (truncated): {response[:200]}...")
        print(f"   Updated Cash    : ${current_cash:,.2f}")
        print(f"   Updated Inv.    : ${current_inventory:,.2f}")

        results.append({
            "request_id":      idx + 1,
            "request_date":    request_date,
            "job":             row.get("job", ""),
            "event":           row.get("event", ""),
            "cash_balance":    current_cash,
            "inventory_value": current_inventory,
            "response":        response,
        })

        # Polite delay to avoid rate-limiting
        time.sleep(1)

    # Final financial report
    final_date   = quote_requests_sample["request_date"].max().strftime("%Y-%m-%d")
    final_report = generate_financial_report(final_date)

    print(f"\n{'='*60}")
    print("📊 FINAL FINANCIAL REPORT")
    print(f"{'='*60}")
    print(f"   Final Cash Balance   : ${final_report['cash_balance']:,.2f}")
    print(f"   Final Inventory Value: ${final_report['inventory_value']:,.2f}")
    print(f"   Total Assets         : ${final_report['total_assets']:,.2f}")

    if final_report["top_selling_products"]:
        print("\n   Top Selling Products:")
        for p in final_report["top_selling_products"]:
            if p.get("item_name"):
                print(f"     - {p['item_name']}: ${p.get('total_revenue', 0):,.2f}")

    # Save results
    results_df = pd.DataFrame(results)
    results_df.to_csv("test_results.csv", index=False)
    print(f"\n✅ Results saved to test_results.csv ({len(results)} rows)")

    return results


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    results = run_test_scenarios()
