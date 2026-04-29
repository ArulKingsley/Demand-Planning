import { useEffect, useMemo, useState } from "react";
import { CartesianGrid, Line, LineChart, ReferenceArea, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { formatItemName, formatStoreName } from "../utils/formatters";
import { apiClient, ForecastOptionsItem, ForecastPoint } from "../api/client";

function formatDayMonth(dateIso: string): string {
  const dt = new Date(`${dateIso}T00:00:00`);
  return dt.toLocaleDateString("en-GB", { day: "2-digit", month: "short" });
}

export function ForecastView(): JSX.Element {
  const [itemId, setItemId] = useState("FOODS_1_001");
  const [storeId, setStoreId] = useState("CA_1");
  const [data, setData] = useState<ForecastPoint[]>([]);
  const [actualHistory, setActualHistory] = useState<number[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [trendVsLastPeriodPct, setTrendVsLastPeriodPct] = useState<number | "insufficient_history" | null>(null);
  const [seasonalityContext, setSeasonalityContext] = useState<string>("");
  const [options, setOptions] = useState<ForecastOptionsItem[]>([]);

  const hasActualHistory = useMemo(
    () => actualHistory.length === data.length && actualHistory.length > 0,
    [actualHistory, data.length],
  );

  const chartData = useMemo(
    () =>
      data
        .map((row, idx) => ({
          date: row.date,
          predicted: Number(row.predicted),
          lower_bound: Number(row.lower_bound),
          upper_bound: Number(row.upper_bound),
          actual_last_28: hasActualHistory ? Number(actualHistory[idx]) : null,
          isWeekend: [0, 6].includes(new Date(`${row.date}T00:00:00`).getDay()),
        }))
        .filter(
          (row) =>
            Number.isFinite(row.predicted)
            && Number.isFinite(row.lower_bound)
            && Number.isFinite(row.upper_bound),
        ),
    [actualHistory, data, hasActualHistory],
  );

  const weekendRanges = useMemo(() => {
    const ranges: Array<{ x1: string; x2: string }> = [];
    let currentStart: string | null = null;

    for (let i = 0; i < chartData.length; i += 1) {
      const row = chartData[i];
      if (row.isWeekend && currentStart === null) {
        currentStart = row.date;
      }

      const next = chartData[i + 1];
      if (currentStart !== null && (!next || !next.isWeekend)) {
        ranges.push({ x1: currentStart, x2: row.date });
        currentStart = null;
      }
    }

    return ranges;
  }, [chartData]);

  const summaryStats = useMemo(() => {
    if (chartData.length === 0) {
      return null;
    }

    const forecastValues = chartData.map((row) => row.predicted);
    const totalForecast = forecastValues.reduce((sum, v) => sum + v, 0);
    const dailyAverage = totalForecast / forecastValues.length;
    const peak = chartData.reduce((best, row) => (row.predicted > best.predicted ? row : best), chartData[0]);

    let trendText = "— No history";
    let trendClass = "text-gray-500";
    if (trendVsLastPeriodPct === "insufficient_history") {
      trendText = "— Low history";
    } else if (hasActualHistory && typeof trendVsLastPeriodPct === "number" && Number.isFinite(trendVsLastPeriodPct)) {
      const rounded = Math.round(Math.abs(trendVsLastPeriodPct));
      if (trendVsLastPeriodPct >= 0) {
        trendText = `▲ +${rounded}%`;
        trendClass = "text-green-700";
      } else {
        trendText = `▼ -${rounded}%`;
        trendClass = "text-red-700";
      }
    }

    return {
      totalForecast,
      dailyAverage,
      peakDate: peak.date,
      peakValue: peak.predicted,
      trendText,
      trendClass,
    };
  }, [chartData, hasActualHistory, trendVsLastPeriodPct]);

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

      const actualSeries = (response.last_28_actual ?? [])
        .map((v) => Number(v))
        .filter((v) => Number.isFinite(v));
      setActualHistory(actualSeries.length === response.points.length ? actualSeries : []);

      if (
        response.trend_vs_last_period_pct === "insufficient_history"
        || (typeof response.trend_vs_last_period_pct === "number" && Number.isFinite(response.trend_vs_last_period_pct))
      ) {
        setTrendVsLastPeriodPct(response.trend_vs_last_period_pct);
      } else {
        setTrendVsLastPeriodPct(null);
      }
      setSeasonalityContext(response.seasonality_context ?? "");
    } catch (err) {
      setData([]);
      setActualHistory([]);
      setTrendVsLastPeriodPct(null);
      setSeasonalityContext("");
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
          <p className="text-[11px] font-bold tracking-wide text-black/50 mt-2">
            Model: LightGBM + Prophet ensemble · Trained on M5 Walmart dataset · 28-day horizon
          </p>
          <p className="text-[11px] font-bold tracking-wide text-black/50">
            Solid line = expected demand · Dashed lines = 95% confidence interval
          </p>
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

      {summaryStats && (
        <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3">
          <div className="border-4 border-black bg-[#FFC900] p-4 shadow-[3px_3px_0px_0px_rgba(0,0,0,1)]">
            <p className="text-[10px] font-black uppercase tracking-widest text-black/70">Total Forecast</p>
            <p className="text-2xl font-black text-black leading-tight mt-2">
              {Math.round(summaryStats.totalForecast).toLocaleString()} units
            </p>
          </div>
          <div className="border-4 border-black bg-white p-4 shadow-[3px_3px_0px_0px_rgba(0,0,0,1)]">
            <p className="text-[10px] font-black uppercase tracking-widest text-black/70">Daily Average</p>
            <p className="text-2xl font-black text-black leading-tight mt-2">
              {Math.round(summaryStats.dailyAverage).toLocaleString()} units/day
            </p>
          </div>
          <div className="border-4 border-black bg-white p-4 shadow-[3px_3px_0px_0px_rgba(0,0,0,1)]">
            <p className="text-[10px] font-black uppercase tracking-widest text-black/70">Peak Day</p>
            <p className="text-2xl font-black text-black leading-tight mt-2">
              {formatDayMonth(summaryStats.peakDate)} — {Math.round(summaryStats.peakValue).toLocaleString()} units
            </p>
          </div>
          <div className="border-4 border-black bg-[#f8fafc] p-4 shadow-[3px_3px_0px_0px_rgba(0,0,0,1)]">
            <p className="text-[10px] font-black uppercase tracking-widest text-black/70 flex items-center gap-1">
              <span>Trend vs Last Period</span>
              <span className="group relative inline-flex cursor-help">
                <span
                  className="inline-flex h-4 w-4 items-center justify-center rounded-full border border-black/30 text-[9px] font-black text-black/60"
                  aria-label="Trend vs Last Period info"
                >
                  i
                </span>
                <span
                  role="tooltip"
                  className="pointer-events-none absolute left-1/2 top-full z-20 mt-1 w-72 -translate-x-1/2 border-2 border-black bg-white px-2 py-1 text-[10px] font-bold normal-case tracking-normal text-black/80 opacity-0 shadow-[2px_2px_0px_0px_rgba(0,0,0,1)] transition-opacity duration-150 group-hover:opacity-100"
                >
                  Compares total forecast demand against actual sales in the previous 28 days. Shown only when sufficient sales history exists.
                </span>
              </span>
            </p>
            <p className={`text-2xl font-black leading-tight mt-2 ${summaryStats.trendClass}`}>
              {summaryStats.trendText}
            </p>
          </div>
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

        <div className="mb-2 flex flex-wrap items-center gap-4 text-[11px] font-black uppercase tracking-wide text-black/70">
          <span className="inline-flex items-center gap-2">
            <span className="h-0.5 w-6 bg-black" />
            Forecast
          </span>
          <span className="inline-flex items-center gap-2">
            <span className="h-0 w-6 border-t-[3px] border-dashed border-black" />
            Upper/Lower Band
          </span>
          {hasActualHistory && (
            <span className="inline-flex items-center gap-2">
              <span className="h-0 w-6 border-t-[3px] border-dashed border-[#6b7280]" />
              Last 28 Days Actual
            </span>
          )}
          <span className="inline-flex items-center gap-2">
            <span className="h-3 w-5 border border-[#D4C770] bg-[#FEF9C3]/60" />
            Weekend
          </span>
        </div>

        <div className="h-[380px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={chartData} margin={{ top: 20, right: 16, left: 24, bottom: 0 }}>
              {weekendRanges.map((range) => (
                <ReferenceArea
                  key={`weekend-${range.x1}-${range.x2}`}
                  x1={range.x1}
                  x2={range.x2}
                  ifOverflow="extendDomain"
                  strokeOpacity={0}
                  fill="#FEF9C3"
                  fillOpacity={0.3}
                />
              ))}
              <CartesianGrid strokeDasharray="0" stroke="#000" vertical={false} strokeWidth={1} />
              <XAxis
                dataKey="date"
                tickFormatter={(value: string) => value.slice(5)}
                stroke="#000"
                tick={{ fill: "#000", fontWeight: 800 }}
                axisLine={{ strokeWidth: 4 }}
                tickLine={{ strokeWidth: 2 }}
                dy={10}
              />
              <YAxis
                stroke="#000"
                width={78}
                tick={{ fill: "#000", fontWeight: 800 }}
                axisLine={{ strokeWidth: 4 }}
                tickLine={{ strokeWidth: 2 }}
                tickFormatter={(value: number) => Math.round(Number(value)).toLocaleString()}
              />
              <Tooltip
                contentStyle={{ backgroundColor: "#FFC900", border: "4px solid #000", borderRadius: "0", color: "#000", fontWeight: "900", boxShadow: "4px 4px 0px 0px rgba(0,0,0,1)" }}
                itemStyle={{ color: "#000", fontWeight: "800" }}
                labelFormatter={(value: string | number) => formatDayMonth(String(value))}
              />
              {hasActualHistory && (
                <Line
                  type="monotone"
                  name="Last 28 Days Actual"
                  dataKey="actual_last_28"
                  stroke="#6b7280"
                  strokeWidth={3}
                  strokeDasharray="8 5"
                  dot={false}
                />
              )}
              <Line type="monotone" name="Upper Limit (dotted)" dataKey="upper_bound" stroke="#000" strokeWidth={3} strokeDasharray="6 6" dot={false} />
              <Line type="monotone" name="Lower Limit (dotted)" dataKey="lower_bound" stroke="#4b5563" strokeWidth={3} strokeDasharray="2 4" dot={false} />
              <Line type="monotone" name="Estimated Baseline" dataKey="predicted" stroke="#000" strokeWidth={5} dot={false} activeDot={{ r: 8, fill: "#FFC900", stroke: "#000", strokeWidth: 4 }} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {seasonalityContext && (
        <p className="text-sm font-bold text-black/65 border-t-2 border-black pt-3">
          {seasonalityContext}
        </p>
      )}
    </div>
  );
}


