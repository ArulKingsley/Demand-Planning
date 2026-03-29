"""LLM-powered agent layer for EDA, forecast explanation, and cold-start."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import polars as pl


@dataclass(frozen=True)
class LLMConfig:
    """Runtime model provider configuration."""
    provider: str = os.getenv("LLM_PROVIDER", "openai")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    anthropic_model: str = os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-latest")
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")


class LLMClient:
    """Abstraction for OpenAI / Anthropic / Groq chat providers."""

    def __init__(self, provider: str | None = None) -> None:
        self.config = LLMConfig()
        self.provider = (provider or self.config.provider).strip().lower()

    @staticmethod
    def _normalize_history(history: list[dict[str, str]] | None) -> list[dict[str, str]]:
        cleaned: list[dict[str, str]] = []
        for turn in (history or [])[-5:]:
            role = (turn.get("role") or "user").strip().lower()
            content = (turn.get("content") or "").strip()
            if not content:
                continue
            if role not in {"user", "assistant"}:
                role = "user"
            cleaned.append({"role": role, "content": content})
        return cleaned

    def _complete_openai(
        self,
        system: str,
        user: str,
        history: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
    ) -> str:
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            return "[AI Agent Error: OPENAI_API_KEY is not configured.]"

        try:
            from openai import OpenAI
        except Exception:
            return "[AI Agent Error: openai package is not installed. Add openai to requirements.]"

        client = OpenAI(api_key=api_key)
        messages = [{"role": "system", "content": system}, *history, {"role": "user", "content": user}]
        response = client.chat.completions.create(
            model=self.config.openai_model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return (response.choices[0].message.content or "").strip()

    def _complete_anthropic(
        self,
        system: str,
        user: str,
        history: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
    ) -> str:
        api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
        if not api_key:
            return "[AI Agent Error: ANTHROPIC_API_KEY is not configured.]"

        try:
            from anthropic import Anthropic
        except Exception:
            return "[AI Agent Error: anthropic package is not installed. Add anthropic to requirements.]"

        client = Anthropic(api_key=api_key)
        messages = [*history, {"role": "user", "content": user}]
        response = client.messages.create(
            model=self.config.anthropic_model,
            system=system,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        parts: list[str] = []
        for block in response.content:
            text = getattr(block, "text", None)
            if text:
                parts.append(text)
        return "\n".join(parts).strip()

    def _complete_groq(
        self,
        system: str,
        user: str,
        history: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
    ) -> str:
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key or "your_groq_key" in api_key.lower():
            return "[AI Agent Error: GROQ_API_KEY is not configured.]"

        try:
            from groq import Groq
        except Exception:
            return "[AI Agent Error: groq package is not installed.]"

        client = Groq(api_key=api_key)
        messages = [{"role": "system", "content": system}, *history, {"role": "user", "content": user}]
        response = client.chat.completions.create(
            model=self.config.groq_model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return (response.choices[0].message.content or "").strip()

    def complete(
        self,
        system: str,
        user: str,
        history: list[dict[str, str]] | None = None,
        max_tokens: int = 500,
        temperature: float = 0.2,
    ) -> str:
        """Generate chat completion with 5-turn context passed to the selected provider."""
        normalized_history = self._normalize_history(history)

        try:
            if self.provider == "openai":
                return self._complete_openai(system, user, normalized_history, max_tokens, temperature)
            if self.provider == "anthropic":
                return self._complete_anthropic(system, user, normalized_history, max_tokens, temperature)
            if self.provider == "groq":
                return self._complete_groq(system, user, normalized_history, max_tokens, temperature)
            if self.provider == "auto":
                if os.getenv("OPENAI_API_KEY", "").strip():
                    return self._complete_openai(system, user, normalized_history, max_tokens, temperature)
                if os.getenv("ANTHROPIC_API_KEY", "").strip():
                    return self._complete_anthropic(system, user, normalized_history, max_tokens, temperature)
                if os.getenv("GROQ_API_KEY", "").strip():
                    return self._complete_groq(system, user, normalized_history, max_tokens, temperature)
                return "[AI Agent Error: No API key configured (OPENAI_API_KEY / ANTHROPIC_API_KEY / GROQ_API_KEY).]"

            return f"[AI Agent Error: Unsupported LLM_PROVIDER '{self.provider}'. Use openai, anthropic, groq, or auto.]"
        except Exception as e:
            return f"[AI Agent Error: provider request failed - {str(e)}]"


class DemandAgents:
    """Task-specific agents for EDA, explainability, and cold-start."""

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm: LLMClient = llm_client or LLMClient()

    def classify_intent(self, message: str, history: list[dict[str, str]] | None = None) -> str:
        """Classify user intent for routing with continuity-friendly labels."""
        text = (message or "").lower().strip()
        if not text:
            return "general"

        history = history or []
        follow_up_cues = {"and", "also", "then", "what about", "how about", "continue", "that one", "same"}
        if any(cue in text for cue in follow_up_cues):
            last_assistant = " ".join([h.get("content", "") for h in history[-2:] if h.get("role") == "assistant"]).lower()
            if "forecast" in last_assistant:
                return "forecast"
            if "inventory" in last_assistant or "stock" in last_assistant:
                return "inventory"
            if "cold" in last_assistant or "new product" in last_assistant:
                return "cold_start"

        if any(k in text for k in ["cold", "new sku", "new product", "launch", "bootstrap", "similar"]):
            return "cold_start"
        if any(k in text for k in ["forecast", "predict", "trend", "future", "demand", "projection"]):
            return "forecast"
        if any(k in text for k in ["inventory", "stock", "reorder", "replenish", "safety stock", "overstock", "stockout"]):
            return "inventory"
        if any(k in text for k in ["driver", "explain", "why", "what caused"]):
            return "drivers"
        if any(k in text for k in ["data", "eda", "summary", "pattern", "history", "analytics", "analyze"]):
            return "eda"
        if any(k in text for k in ["hi", "hello", "hey", "good morning", "good evening"]):
            return "greeting"
        return "general"

    def eda_agent(self, item_id: str, store_id: str, df: pl.DataFrame, history: list[dict[str, str]] | None = None) -> str:
        """Explain SKU demand pattern in 4 bullet points."""
        sku = df.filter((pl.col("item_id") == item_id) & (pl.col("store_id") == store_id))

        if len(sku) == 0:
            stats = {
                "item_id": item_id,
                "store_id": store_id,
                "data_available": False,
                "message": "No rows found for this SKU/store combination.",
            }
            system = "You are a retail data analyst. The requested SKU/store has no data. Respond briefly with what this means and what the planner should try next. Under 90 words."
            user = json.dumps(stats)
            return self.llm.complete(system, user, history=history, max_tokens=220)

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
        
        return self.llm.complete(system, user, history=history)

    def forecast_explainer(
        self,
        forecast_dict: dict,
        question: str,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        """Explain a 28-day forecast and recommended action."""
        system = "You are a demand planning expert. Given a 28-day sales forecast and the top factors driving it, explain in plain English what is expected to happen and what action the supply chain team should take. Be specific. Under 150 words."
        user = f"User question: {question}\nForecast Data: {json.dumps(forecast_dict)}"
        return self.llm.complete(system, user, history=history)

    def cold_start_agent(
        self,
        attributes: dict,
        similar_skus: list[dict],
        question: str,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        """Estimate week-1 demand for a new product with zero history."""
        system = "You are a retail forecasting expert. A new product is launching with zero sales history. Given its attributes and 5 similar products, estimate week-1 demand and explain your reasoning. Give a number range. Under 150 words."
        user = (
            f"User question: {question}\n"
            f"New Product Attributes: {json.dumps(attributes)}\n"
            f"Similar SKUs Sales Stats: {json.dumps(similar_skus)}"
        )
        return self.llm.complete(system, user, history=history)

    def conversational_agent(self, question: str, history: list[dict[str, str]] | None = None) -> str:
        """Handle greetings and general commerce-related chat."""
        system = "You are DEMAND IQ, a professional and helpful supply chain AI assistant for a Walmart demand forecasting engine. If the user greets you, greet them back warmly and explain what you can do (analyze demand, forecast trends, etc.). If they ask a general commerce question, provide a brief, professional answer. Keep it friendly and concise. Under 80 words."
        user = f"User: {question}"
        return self.llm.complete(system, user, history=history, max_tokens=180)

    def decision_agent(
        self,
        inventory_stats: dict,
        question: str,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        """Provide proactive replenishment advice."""
        system = "You are a senior supply chain manager. Given current inventory status (stock, ROP, Safety Stock), suggest the exact action to take. Be decisive. If stock < ROP, recommend an order. If stock is extremely high, suggest pausing replenishment. Keep it under 100 words."
        user = f"User question: {question}\nInventory Stats: {json.dumps(inventory_stats)}"
        return self.llm.complete(system, user, history=history)
