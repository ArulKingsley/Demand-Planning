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
};

export type InventoryAlert = {
  item_id: string;
  store_id: string;
  current_stock: number;
  expected_demand: number;
  risk_type: "stockout" | "overstock";
  severity: number;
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
};


export type ColdStartResponse = {
  estimate: number;
  confidence_range: number[];
  similar_skus: Record<string, unknown>[];
  explanation: string;
};

export type DriversResponse = {
  item_id: string;
  drivers: { feature: string; value: number }[];
};

export type AgentChatResponse = {
  agent: string;
  answer: string;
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

export const apiClient = {
  forecast: (itemId: string, storeId: string, horizon = 28): Promise<ForecastResponse> =>
    request<ForecastResponse>("/forecast", {
      method: "POST",
      body: JSON.stringify({ item_id: itemId, store_id: storeId, horizon }),
    }),

  inventoryAlerts: (): Promise<{ alerts: InventoryAlert[] }> => request<{ alerts: InventoryAlert[] }>("/inventory/alerts"),

  coldStart: (productAttributes: Record<string, unknown>, targetStartDate?: string): Promise<ColdStartResponse> =>
    request<ColdStartResponse>("/cold-start", {
      method: "POST",
      body: JSON.stringify({ product_attributes: productAttributes, target_start_date: targetStartDate }),
    }),


  drivers: (itemId: string): Promise<DriversResponse> => request<DriversResponse>(`/drivers/${itemId}`),

  agentChat: (
    question: string,
    itemId?: string,
    storeId?: string,
  ): Promise<AgentChatResponse> =>
    request<AgentChatResponse>("/agent-chat", {
      method: "POST",
      body: JSON.stringify({ question, item_id: itemId, store_id: storeId }),
    }),

  executiveSummary: (): Promise<ExecutiveSummaryResponse> => request<ExecutiveSummaryResponse>("/dashboard/summary"),
};

