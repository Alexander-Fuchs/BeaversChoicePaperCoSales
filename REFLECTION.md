# Multi-Agent System Reflection Report

## System Architecture

I designed a multi-agent system with three main components that work together to process customer quote requests:

**InventoryAgent** checks if we have enough stock for each item. It uses `get_db_stock_level` to check current inventory and `get_delivery_estimate` to calculate restock times. If an item is out of stock but can be restocked within 14 days, the agent marks it as fulfillable. If any item takes longer than 14 days, the entire order gets rejected.

**QuoteAgent** generates price quotes with volume discounts. It uses `calculate_volume_discount` to apply the correct discount tier (5%, 10%, or 15% based on quantity). The agent creates a friendly quote message for the customer. I let Python handle the final math calculations because LLMs sometimes make arithmetic errors.

**TransactionHandler** is an imperative component (not LLM-based) that creates database transactions. For each item, it checks stock levels and creates a stock order if needed, then always creates a sales transaction. I chose to implement this as deterministic Python code instead of an LLM agent because transaction logic needs to be 100% reliable.

The **Orchestrator** coordinates everything: Extract → Inventory Check → Quote → Transactions → Response.

## Evaluation Results

Looking at test_results.csv, the system processed all 20 requests from the sample data:
- **12 requests were successfully fulfilled** with accurate quotes and transactions
- **8 requests were rejected** because they contained items not available in our catalog (like balloons, A3 paper, or tickets)

**Key strengths I observed:**
- All fulfilled orders had correct discount calculations (validated against ground truth)
- The system correctly rejected orders with unavailable items instead of doing partial fulfillment
- Stock orders were automatically created when inventory was insufficient
- Cash balance and inventory values tracked correctly throughout all transactions

The system handled different scenarios well: small orders with in-stock items, large bulk orders requiring restocking, and mixed scenarios. The rejection logic ensures customers get complete orders rather than partial shipments.

## Suggestions for Improvement

**1. Add partial order fulfillment option**

Currently, if one item in an order is unavailable, we reject the entire order. A better approach would be to offer customers the choice: "We can fulfill 4 out of 5 items immediately. Would you like to proceed with a partial order?" This gives customers more flexibility.

**2. Implement customer notification system**

When items need restocking, we should notify customers about expected delivery dates. The system could send automatic updates when stock arrives or if delivery estimates change. This would improve transparency and customer satisfaction.

**3. Smarter discount strategies**

Right now discounts are only based on quantity. We could enhance this by considering customer history, seasonal promotions, or bundle deals. For example, "Buy construction paper and cardstock together, get 5% extra off."

