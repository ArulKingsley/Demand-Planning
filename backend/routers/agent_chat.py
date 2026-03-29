"""AI chat endpoint router with intelligent routing."""

from __future__ import annotations

import pandas as pd
import polars as pl
from fastapi import APIRouter, Request, HTTPException

from backend.runtime import ensure_master_df
from backend.schemas import AgentChatRequest, AgentChatResponse
from src.ai_agents import DemandAgents


router = APIRouter(prefix="/agent-chat", tags=["agent-chat"])


@router.post("", response_model=AgentChatResponse)
@router.post("/", response_model=AgentChatResponse)
async def agent_chat_endpoint(payload: AgentChatRequest, request: Request) -> AgentChatResponse:
    """Route free-text questions to the most relevant demand-planning agent."""
    master = ensure_master_df(request)
    if master is None:
        raise HTTPException(status_code=500, detail="Master dataframe not loaded.")
    
    # Support both 'question' (frontend sends this) and 'message' fields
    user_message = (payload.question or payload.message or "").strip()
    if not user_message:
        return AgentChatResponse(
            response="Please provide a question.", agent_used="system",
            agent="system", answer="Please provide a question."
        )
    
    agents = DemandAgents()
    history = (payload.history or [])[-5:]
    intent = agents.classify_intent(user_message, history)

    # Follow-up continuity: preserve active business intent if current turn is generic/greeting.
    active_intent = (payload.active_intent or "").strip().lower()
    business_intents = {"forecast", "inventory", "cold_start", "drivers", "eda"}
    if active_intent in business_intents and intent in {"general", "greeting"}:
        intent = active_intent
    
    try:
        if intent == "cold_start":
            catalog = (
                master.to_pandas()
                .groupby(["item_id", "cat_id", "dept_id", "store_id", "state_id"], as_index=False)
                .agg(avg_weekly_sales=("units_sold", "mean"), sell_price=("sell_price", "mean"))
                .fillna(0.0)
            )
            query_attr = {
                "cat_id": "FOODS", "dept_id": "FOODS_1",
                "store_id": "CA_1", "state_id": "CA",
                "sell_price": catalog["sell_price"].median()
            }
            answer = agents.cold_start_agent(
                attributes=query_attr,
                similar_skus=catalog.head(5)[["item_id", "avg_weekly_sales"]].to_dict(orient="records"),
                question=user_message,
                history=history,
            )
            agent_used = "cold_start"
        elif intent in {"forecast", "drivers"}:
            item_id = payload.item_id or "FOODS_1_001"
            store_id = payload.store_id or "CA_1"
            sku = master.filter((pl.col("item_id") == item_id) & (pl.col("store_id") == store_id)).sort("date")
            if len(sku) > 0:
                recent = sku.tail(28)
                stats = {
                    "item_id": item_id, "store_id": store_id,
                    "mean_sales_28d": float(recent["units_sold"].mean()),
                    "std_sales_28d": float(recent["units_sold"].std()),
                    "min_sales_28d": float(recent["units_sold"].min()),
                    "max_sales_28d": float(recent["units_sold"].max()),
                    "total_rows": len(sku),
                    "data_available": True,
                }
                answer = agents.forecast_explainer(forecast_dict=stats, question=user_message, history=history)
            else:
                answer = agents.forecast_explainer(
                    forecast_dict={
                        "item_id": item_id,
                        "store_id": store_id,
                        "data_available": False,
                        "message": "No rows found for this SKU/store.",
                    },
                    question=user_message,
                    history=history,
                )
            agent_used = "forecast_explainer"
        elif intent == "inventory":
            item_id = payload.item_id or "FOODS_1_001"
            store_id = payload.store_id or "CA_1"
            
            # Get latest inventory context
            df_sku = master.filter((pl.col("item_id") == item_id) & (pl.col("store_id") == store_id))
            if len(df_sku) > 0:
                recent_sales = df_sku.tail(28)["units_sold"].to_list()
                current_stock = sum(recent_sales[-7:]) / 7
                avg_demand = sum(recent_sales) / 28
                std_dev = pd.Series(recent_sales).std() or 0.1
                
                # Mock ROP/SafetyStock logic for agent context
                safety_stock = 1.65 * std_dev * 2.64 # sqrt(7)
                reorder_point = (avg_demand * 7) + safety_stock
                
                stats = {
                    "item_id": item_id,
                    "store_id": store_id,
                    "current_stock": round(current_stock, 2),
                    "reorder_point": round(reorder_point, 2),
                    "safety_stock": round(safety_stock, 2),
                    "avg_demand": round(avg_demand, 2),
                    "data_available": True,
                }
                answer = agents.decision_agent(inventory_stats=stats, question=user_message, history=history)
            else:
                answer = agents.decision_agent(
                    inventory_stats={
                        "item_id": item_id,
                        "store_id": store_id,
                        "data_available": False,
                        "message": "No inventory rows found for this SKU/store.",
                    },
                    question=user_message,
                    history=history,
                )
            agent_used = "decision_agent"
        elif intent == "eda":
            item_id = payload.item_id or "FOODS_1_001"
            store_id = payload.store_id or "CA_1"
            answer = agents.eda_agent(item_id=item_id, store_id=store_id, df=master, history=history)
            agent_used = "eda"
        else:
            # Greetings are only allowed when there is no active business intent.
            if intent == "greeting" and active_intent in business_intents:
                intent = active_intent

            answer = agents.conversational_agent(question=user_message, history=history)
            agent_used = "conversational"
    except Exception as e:
        answer = f"Agent error: {str(e)}. The AI service may be temporarily unavailable."
        agent_used = "error_handler"
    
    return AgentChatResponse(
        response=answer, agent_used=agent_used, sources=[],
        agent=agent_used, answer=answer, resolved_intent=intent
    )
