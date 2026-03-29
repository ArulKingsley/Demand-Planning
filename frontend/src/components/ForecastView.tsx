import { useEffect, useMemo, useState } from "react";
import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { formatItemName, formatStoreName } from "../utils/formatters";
import { apiClient, ForecastOptionsItem, ForecastPoint } from "../api/client";

export function ForecastView(): JSX.Element {
  const [itemId, setItemId] = useState("FOODS_1_001");
  const [storeId, setStoreId] = useState("CA_1");
  const [data, setData] = useState<ForecastPoint[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [wrmsse, setWrmsse] = useState<number | null>(null);
  const [intervalSharpness, setIntervalSharpness] = useState<number | null>(null);
  const [options, setOptions] = useState<ForecastOptionsItem[]>([]);

  const chartData = useMemo(
    () =>
      data
        .map((row) => ({
          dateLabel: row.date.slice(5),
          predicted: Number(row.predicted),
          lower_bound: Number(row.lower_bound),
          upper_bound: Number(row.upper_bound),
        }))
        .filter(
          (row) =>
            Number.isFinite(row.predicted)
            && Number.isFinite(row.lower_bound)
            && Number.isFinite(row.upper_bound),
        ),
    [data],
  );

  const itemOptions = useMemo(
    () => options.map((o) => o.item_id),
    [options],
  );

  const storeOptions = useMemo(() => {
    const selected = options.find((o) => o.item_id === itemId);
    return selected?.stores ?? [];
  }, [options, itemId]);

  async function runForecast(): Promise<void> {
    setLoading(true);
    setError(null);
    try {
      const response = await apiClient.forecast(itemId, storeId, 28);
      setData(response.points);
      setWrmsse(response.wrmsse_score ?? null);
      setIntervalSharpness(response.calibration_coverage ?? null);
    } catch (err) {
      if (err instanceof Error && err.message.includes("404")) {
        setError("DATA NOT FOUND: We don't have enough history for this specific SKU + Store combo yet.");
      } else {
        setError(err instanceof Error ? err.message : "Network/Compilation Error");
      }
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    async function loadOptions(): Promise<void> {
      try {
        const response = await apiClient.forecastOptions();
        if (!response.items.length) return;
        setOptions(response.items);

        const initialItem = response.items.find((i) => i.item_id === itemId) ?? response.items[0];
        const initialStore = initialItem.stores.includes(storeId) ? storeId : initialItem.stores[0];

        if (initialItem.item_id !== itemId) {
          setItemId(initialItem.item_id);
        }
        if (initialStore && initialStore !== storeId) {
          setStoreId(initialStore);
        }
      } catch {
        // Keep legacy defaults if options endpoint is temporarily unavailable.
      }
    }

    void loadOptions();
  }, []);

  useEffect(() => {
    if (!storeOptions.length) return;
    if (!storeOptions.includes(storeId)) {
      setStoreId(storeOptions[0]);
    }
  }, [storeId, storeOptions]);

  useEffect(() => {
    void runForecast();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [itemId, storeId]);

  return (
    <div className="h-full flex flex-col gap-6">
      <div className="flex flex-col xl:flex-row gap-6 items-start xl:items-end justify-between border-b-4 border-black pb-6">
        <div className="space-y-2">
          <h2 className="text-4xl md:text-5xl font-black uppercase tracking-tight text-black leading-none">
            Demand forecast
          </h2>
          <p className="text-black/60 font-bold uppercase tracking-widest text-xs">
            Expected units with upper / lower band (next {28} days)
          </p>
          {(wrmsse !== null || intervalSharpness !== null) && (
            <div className="mt-4 flex flex-col sm:flex-row gap-3 max-w-xl w-full">
              {wrmsse !== null && (
                <div className="flex items-center gap-3 border-2 border-black p-2 bg-[#f1f5f9] flex-1 shadow-[2px_2px_0px_0px_rgba(0,0,0,1)]">
                  <span className="font-black text-[10px] uppercase whitespace-nowrap">Model error (proxy)</span>
                  <div className="h-4 flex-1 border-2 border-black bg-white relative overflow-hidden">
                    <div
                      className="absolute top-0 left-0 h-full border-r-2 border-black bg-green-600"
                      style={{ width: `${Math.min(100, (1 - Math.min(wrmsse, 0.99)) * 100)}%` }}
                    />
                  </div>
                  <span className="font-black text-sm">{wrmsse.toFixed(2)}</span>
                </div>
              )}
              {intervalSharpness !== null && (
                <div className="flex items-center gap-3 border-2 border-black p-2 bg-white flex-1 shadow-[2px_2px_0px_0px_rgba(0,0,0,1)]">
                  <span className="font-black text-[10px] uppercase whitespace-nowrap">Interval sharpness</span>
                  <div className="h-4 flex-1 border-2 border-black bg-[#f1f5f9] relative overflow-hidden">
                    <div
                      className="absolute top-0 left-0 h-full border-r-2 border-black bg-[#FFC900]"
                      style={{ width: `${Math.min(100, intervalSharpness * 100)}%` }}
                    />
                  </div>
                  <span className="font-black text-sm">{(intervalSharpness * 100).toFixed(0)}%</span>
                </div>
              )}
            </div>
          )}
        </div>

        <div className="flex flex-wrap gap-4 w-full xl:w-auto items-end">
          <label className="flex flex-col gap-1 flex-1 xl:w-64">
            <span className="text-[10px] font-black uppercase tracking-widest text-black/60">Item</span>
            <select
              aria-label="Item selector"
              value={itemId}
              onChange={(e) => setItemId(e.target.value)}
              className="brutalist-input w-full appearance-none cursor-pointer bg-white bg-[url('data:image/svg+xml;charset=US-ASCII,%3Csvg%20width%3D%2224%22%20height%3D%2224%22%20viewBox%3D%220%200%2024%2024%22%20fill%3D%22none%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Cpath%20d%3D%22M7%2010l5%205%205-5%22%20stroke%3D%22%23000%22%20stroke-width%3D%223%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%2F%3E%3C%2Fsvg%3E')] bg-no-repeat bg-[position:calc(100%-12px)_center]"
            >
              {itemOptions.length === 0 ? (
                <option value={itemId}>{formatItemName(itemId)}</option>
              ) : (
                itemOptions.map((item) => (
                  <option key={item} value={item}>{formatItemName(item)}</option>
                ))
              )}
            </select>
          </label>

          <label className="flex flex-col gap-1 flex-1 xl:w-48">
            <span className="text-[10px] font-black uppercase tracking-widest text-black/60">Store</span>
            <select
              aria-label="Store selector"
              value={storeId}
              onChange={(e) => setStoreId(e.target.value)}
              className="brutalist-input w-full appearance-none cursor-pointer bg-white bg-[url('data:image/svg+xml;charset=US-ASCII,%3Csvg%20width%3D%2224%22%20height%3D%2224%22%20viewBox%3D%220%200%2024%2024%22%20fill%3D%22none%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Cpath%20d%3D%22M7%2010l5%205%205-5%22%20stroke%3D%22%23000%22%20stroke-width%3D%223%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%2F%3E%3C%2Fsvg%3E')] bg-no-repeat bg-[position:calc(100%-12px)_center]"
            >
              {storeOptions.length === 0 ? (
                <option value={storeId}>{formatStoreName(storeId)}</option>
              ) : (
                storeOptions.map((store) => (
                  <option key={store} value={store}>{formatStoreName(store)}</option>
                ))
              )}
            </select>
          </label>


          <button
            onClick={runForecast}
            disabled={loading}
            className="bg-[#FFC900] brutalist-button whitespace-nowrap !px-8 text-black"
          >
            {loading ? "CONFIGURING..." : "RUN INFERENCE"}
          </button>
        </div>
      </div>

      {error && (
        <div className="bg-red-500 border-4 border-black text-white p-4 font-bold uppercase flex items-center gap-4">
          <span className="text-2xl">X</span>
          <span>{error}</span>
        </div>
      )}

      {/* Brutalist Chart Container */}
      <div className="flex-1 min-h-[350px] w-full relative">
        {loading && data.length === 0 && (
          <div className="absolute inset-0 flex items-center justify-center flex-col gap-4 z-10 bg-white/80 backdrop-blur-sm border-4 border-black border-dashed">
            <div className="text-4xl font-black animate-pulse">COMPILING MODEL...</div>
            <p className="font-bold text-black/50 uppercase tracking-wide text-xs">First load may take longer while data and models initialize</p>
          </div>
        )}

        {!loading && chartData.length === 0 && !error && (
          <div className="absolute inset-0 flex items-center justify-center font-bold text-black/40 uppercase tracking-widest border-4 border-black border-dashed bg-white">
            No forecast points returned for this selection.
          </div>
        )}

        <div className="h-[380px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={chartData} margin={{ top: 20, right: 10, left: -20, bottom: 0 }}>
              <CartesianGrid strokeDasharray="0" stroke="#000" vertical={false} strokeWidth={1} />
              <XAxis dataKey="dateLabel" stroke="#000" tick={{ fill: "#000", fontWeight: 800 }} axisLine={{ strokeWidth: 4 }} tickLine={{ strokeWidth: 2 }} dy={10} />
              <YAxis stroke="#000" tick={{ fill: "#000", fontWeight: 800 }} axisLine={{ strokeWidth: 4 }} tickLine={{ strokeWidth: 2 }} dx={-10} />
              <Tooltip
                contentStyle={{ backgroundColor: "#FFC900", border: "4px solid #000", borderRadius: "0", color: "#000", fontWeight: "900", boxShadow: "4px 4px 0px 0px rgba(0,0,0,1)" }}
                itemStyle={{ color: "#000", fontWeight: "800" }}
              />
              <Area type="step" name="Upper Limit" dataKey="upper_bound" stroke="#000" strokeWidth={3} fill="#f1f5f9" />
              <Area type="step" name="Safe Stock" dataKey="lower_bound" stroke="#000" strokeWidth={3} fill="#FFC900" fillOpacity={0.8} />
              <Area type="step" name="Estimated Baseline" dataKey="predicted" stroke="#000" strokeWidth={5} fill="#fff" activeDot={{ r: 8, fill: "#FFC900", stroke: "#000", strokeWidth: 4 }} />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}


