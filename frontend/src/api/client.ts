export type ForecastPoint = {
  date: string;
  predicted: number;
  lower_bound: number;
  upper_bound: number;
};

export type ForecastResponse = {
  item_id: string;
  store_id: string;
  horizon: number;
  points: ForecastPoint[];
  feature_importances: Record<string, number>;
  wrmsse_score?: number;
  /** 0–1 score from relative forecast band width (narrower = higher) */
  calibration_coverage?: number;
  last_28_actual_dates?: string[];
  last_28_actual?: number[];
  trend_vs_last_period_pct?: number | "insufficient_history" | null;
  seasonality_context?: string;
  seasonality_index?: number;
  seasonality_index_source?: string;
  seasonality_category?: string;
  seasonality_month?: number;
};

export type ForecastOptionsItem = {
  item_id: string;
  stores: string[];
};

export type ForecastOptionsResponse = {
  items: ForecastOptionsItem[];
};

export type InventoryAlert = {
  item_id: string;
  store_id: string;
  current_stock: number;
  expected_demand: number;
  risk_type: "stockout" | "overstock" | "healthy";
  severity: number;
  reorder_point: number;
  safety_stock: number;
  recommended_order_quantity: number;
};

export type SummaryItem = {
  item_id: string;
  predicted_sales: number;
  trend: "up" | "down";
};

export type ExecutiveSummaryResponse = {
  total_predicted_units: number;
  winners: SummaryItem[];
  risk_count: number;
  category_distribution: Record<string, number>;
  update_date: string;
  this_month_label?: string;
  last_month_label?: string;
  monthly_category_comparison?: Array<{
    cat_id: string;
    this_month_units: number;
    last_month_units: number;
  }>;
  drifting_skus?: string[];
};


export type ColdStartResponse = {
  estimate: number;
  confidence_range: number[];
  similar_skus: Record<string, unknown>[];
  explanation: string;
  seasonal_index?: number;
  seasonal_index_source?: string;
  base_estimate?: number;
};

export type DriversResponse = {
  item_id?: string;
  cat_id?: string;
  store_id?: string;
  drivers: { feature: string; value: number }[];
};

export type AgentChatResponse = {
  agent: string;
  answer: string;
  resolved_intent?: string;
};

const API_BASE_URL = "http://127.0.0.1:8000";

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    headers: { "Content-Type": "application/json", ...(options?.headers ?? {}) },
    ...options,
  });

  if (!response.ok) {
    const detail = await response.text();
    throw new Error(`API ${response.status}: ${detail}`);
  }

  return (await response.json()) as T;
}

export type WhatIfScenario = {
  type: string;
  params: Record<string, number>;
};

export type WhatIfResponse = {
  item_id?: string;
  cat_id?: string;
  store_id: string;
  dates: string[];
  baseline: {
    predicted: number[];
  };
  scenario: {
    predicted: number[];
    upper_bound: number[];
    lower_bound: number[];
    externally_adjusted_days: number[];
  };
  difference: number[];
  total_demand_change_pct: number;
  total_baseline_units: number;
  total_scenario_units: number;
  scenarios_applied: string[];
  ai_explanation: string;
  recommendation: string;
  optimal_price?: number;
  elasticity_score?: number;
};

export const apiClient = {
  forecastOptions: (): Promise<ForecastOptionsResponse> =>
    request<ForecastOptionsResponse>("/forecast/options"),

  forecast: (itemId: string, storeId: string, horizon = 28): Promise<ForecastResponse> =>
    request<ForecastResponse>("/forecast", {
      method: "POST",
      body: JSON.stringify({ item_id: itemId, store_id: storeId, horizon }),
    }),

  whatIf: (itemId: string, storeId: string, horizon: number, scenarios: WhatIfScenario[]): Promise<WhatIfResponse> =>
    request<WhatIfResponse>("/what-if", {
      method: "POST",
      body: JSON.stringify({ item_id: itemId, store_id: storeId, horizon, scenarios }),
    }),

  whatIfCategory: (catId: string, storeId: string, horizon: number, scenarios: WhatIfScenario[]): Promise<WhatIfResponse> =>
    request<WhatIfResponse>("/what-if", {
      method: "POST",
      body: JSON.stringify({ cat_id: catId, store_id: storeId, horizon, scenarios }),
    }),

  inventoryAlerts: (): Promise<{ alerts: InventoryAlert[] }> => request<{ alerts: InventoryAlert[] }>("/inventory/alerts"),

  coldStart: (productAttributes: Record<string, unknown>, launchDate?: string): Promise<ColdStartResponse> =>
    request<ColdStartResponse>("/cold-start", {
      method: "POST",
      body: JSON.stringify({
        product_attributes: productAttributes,
        launch_date: launchDate,
        target_start_date: launchDate,
      }),
    }),


  drivers: (catId: string, storeId?: string): Promise<DriversResponse> =>
    request<DriversResponse>(`/drivers/category/${catId}${storeId ? `?store_id=${encodeURIComponent(storeId)}` : ""}`),

  agentChat: (
    question: string,
    itemId?: string,
    storeId?: string,
    history?: Array<{ role: "user" | "assistant"; content: string }>,
    activeIntent?: string,
  ): Promise<AgentChatResponse> =>
    request<AgentChatResponse>("/agent-chat", {
      method: "POST",
      body: JSON.stringify({
        question,
        item_id: itemId,
        store_id: storeId,
        history: (history ?? []).slice(-5),
        active_intent: activeIntent ?? "",
      }),
    }),

  executiveSummary: (): Promise<ExecutiveSummaryResponse> => request<ExecutiveSummaryResponse>("/dashboard/summary"),
};

