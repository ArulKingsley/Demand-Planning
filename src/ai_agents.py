"""LLM-powered agent layer for EDA, forecast explanation, and cold-start."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

from groq import Groq
import polars as pl
import pandas as pd


@dataclass(frozen=True)
class LLMConfig:
    """Runtime model provider configuration."""
    provider: str = os.getenv("LLM_PROVIDER", "groq")
    groq_model: str = "llama-3.3-70b-versatile"


class LLMClient:
    """Abstraction for Groq LLM provider."""

    def __init__(self, provider: str = "groq") -> None:
        self.provider = provider

    def complete(self, system: str, user: str, max_tokens: int = 500) -> str:
        """Generate chat completion using Groq."""
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key or "your_groq_key" in api_key:
            return "[AI Agent Error: GROQ_API_KEY is not configured. Please set a valid key in .env]"
        
        try:
            client = Groq(api_key=api_key)
            response = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user}
                ],
                temperature=0.2,
                max_tokens=max_tokens,
            )
            return response.choices[0].message.content or ""
        except Exception as e:
            return f"[AI Agent Error: Groq request failed - {str(e)}]"


class DemandAgents:
    """Task-specific agents for EDA, explainability, and cold-start."""

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm: LLMClient = llm_client or LLMClient()

    def eda_agent(self, item_id: str, store_id: str, df: pl.DataFrame) -> str:
        """Explain SKU demand pattern in 4 bullet points."""
        sku = df.filter((pl.col("item_id") == item_id) & (pl.col("store_id") == store_id))
        if len(sku) == 0:
            return "No data found for this SKU/Store."

        # Compute stats
        sales = sku["units_sold"].to_numpy()
        total_sales = float(sales.sum())
        mean_sales = float(sales.mean())
        max_sales = float(sales.max())
        min_sales = float(sales.min())
        
        # Most common value
        try:
            mode_val = float(sku["units_sold"].mode()[0])
        except:
            mode_val = mean_sales

        # CV
        std_sales = float(sales.std())
        cv = std_sales / (mean_sales + 0.01)

        # SNAP uplift
        snap_mean = float(sku.filter(pl.col("snap_flag") == 1)["units_sold"].mean() or 0.0)
        non_snap_mean = float(sku.filter(pl.col("snap_flag") == 0)["units_sold"].mean() or 0.1)
        snap_uplift = (snap_mean - non_snap_mean) / non_snap_mean

        stats = {
            "total_sales": total_sales,
            "mean_daily": mean_sales,
            "max": max_sales,
            "min": min_sales,
            "common_value": mode_val,
            "coefficient_of_variation": cv,
            "snap_uplift_pct": snap_uplift * 100
        }

        system = "You are a retail data analyst. Given sales statistics for a Walmart product, explain the demand pattern in 4 bullet points. Be specific with numbers. Keep it under 150 words."
        user = f"Product: {item_id}, Store: {store_id}. Stats: {json.dumps(stats)}"
        
        return self.llm.complete(system, user)

    def forecast_explainer(self, forecast_dict: dict) -> str:
        """Explain a 28-day forecast and recommended action."""
        system = "You are a demand planning expert. Given a 28-day sales forecast and the top factors driving it, explain in plain English what is expected to happen and what action the supply chain team should take. Be specific. Under 150 words."
        user = f"Forecast Data: {json.dumps(forecast_dict)}"
        return self.llm.complete(system, user)

    def cold_start_agent(self, attributes: dict, similar_skus: list[dict]) -> str:
        """Estimate week-1 demand for a new product with zero history."""
        system = "You are a retail forecasting expert. A new product is launching with zero sales history. Given its attributes and 5 similar products, estimate week-1 demand and explain your reasoning. Give a number range. Under 150 words."
        user = f"New Product Attributes: {json.dumps(attributes)}\nSimilar SKUs Sales Stats: {json.dumps(similar_skus)}"
        return self.llm.complete(system, user)

    def conversational_agent(self, question: str) -> str:
        """Handle greetings and general commerce-related chat."""
        system = "You are NEXUS, a professional and helpful supply chain AI assistant for a Walmart demand forecasting engine. If the user greets you, greet them back warmly and explain what you can do (analyze demand, forecast trends, etc.). If they ask a general commerce question, provide a brief, professional answer. Keep it friendly and concise. Under 80 words."
        return self.llm.complete(system, question)

    def decision_agent(self, inventory_stats: dict) -> str:
        """Provide proactive replenishment advice."""
        system = "You are a senior supply chain manager. Given current inventory status (stock, ROP, Safety Stock), suggest the exact action to take. Be decisive. If stock < ROP, recommend an order. If stock is extremely high, suggest pausing replenishment. Keep it under 100 words."
        user = f"Inventory Stats: {json.dumps(inventory_stats)}"
        return self.llm.complete(system, user)
