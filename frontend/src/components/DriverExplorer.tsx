import { useEffect, useMemo, useState } from "react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { apiClient, ForecastOptionsItem } from "../api/client";
import { formatCatName, formatStoreName } from "../utils/formatters";

export function DriverExplorer(): JSX.Element {
  const [catId, setCatId] = useState("FOODS");
  const [storeId, setStoreId] = useState("CA_1");
  const [rows, setRows] = useState<{ feature: string; value: number; signedValue: number }[]>([]);
  const [options, setOptions] = useState<ForecastOptionsItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const categoryOptions = useMemo(() => {
    const categories = new Set<string>();
    for (const option of options) {
      const cat = option.item_id.split("_")[0];
      if (cat) categories.add(cat);
    }
    return [...categories].sort();
  }, [options]);

  const storeOptions = useMemo(() => {
    const stores = new Set<string>();
    for (const option of options) {
      for (const store of option.stores) {
        stores.add(store);
      }
    }
    return [...stores].sort();
  }, [options]);

  const chartRows = useMemo(() => [...rows].sort((a, b) => b.value - a.value), [rows]);

  async function loadDrivers(): Promise<void> {
    if (!catId) return;
    setLoading(true);
    setError(null);
    try {
      const response = await apiClient.drivers(catId, storeId);
      const cleaned = response.drivers
        .map((d) => ({
          feature: d.feature,
          signedValue: Number(d.value),
          value: Math.abs(Number(d.value)),
        }))
        .filter((d) => Number.isFinite(d.value) && d.value > 0);
      setRows(cleaned);
    } catch (err) {
      setRows([]);
      setError(err instanceof Error ? err.message : "Could not load drivers.");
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

        const categories = new Set<string>();
        const stores = new Set<string>();
        for (const item of response.items) {
          categories.add(item.item_id.split("_")[0]);
          for (const store of item.stores) stores.add(store);
        }

        const firstCategory = [...categories].sort()[0];
        const firstStore = [...stores].sort()[0];

        if (firstCategory && !categories.has(catId)) {
          setCatId(firstCategory);
        }
        if (firstStore && !stores.has(storeId)) {
          setStoreId(firstStore);
        }
      } catch {
        // Keep static fallback value if options endpoint unavailable.
      }
    }

    void loadOptions();
  }, [catId, storeId]);

  useEffect(() => {
    if (!storeOptions.length) return;
    if (!storeOptions.includes(storeId)) {
      setStoreId(storeOptions[0]);
    }
  }, [storeId, storeOptions]);

  useEffect(() => {
    if (!categoryOptions.length) return;
    if (!categoryOptions.includes(catId)) {
      setCatId(categoryOptions[0]);
    }
  }, [catId, categoryOptions]);

  useEffect(() => {
    void loadDrivers();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [catId, storeId]);

  return (
    <div className="h-full flex flex-col gap-6">
      <div className="flex flex-col md:flex-row gap-4 justify-between items-start md:items-end border-b-4 border-black pb-6">
        <div className="space-y-2">
          <h2 className="text-4xl md:text-5xl font-black uppercase tracking-tight text-black leading-none">
            Demand drivers
          </h2>
          <p className="text-black/60 font-bold uppercase tracking-widest text-xs">What moves this category (aggregated SHAP by cat_id)</p>
        </div>

        <div className="flex gap-4 w-full md:w-auto">
          <label className="flex flex-col gap-1">
            <span className="text-[10px] font-black uppercase tracking-widest text-black/60">Category</span>
            <select
              value={catId}
              onChange={(e) => setCatId(e.target.value)}
              className="brutalist-input flex-1 xl:w-56 appearance-none cursor-pointer bg-white bg-[url('data:image/svg+xml;charset=US-ASCII,%3Csvg%20width%3D%2224%22%20height%3D%2224%22%20viewBox%3D%220%200%2024%2024%22%20fill%3D%22none%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Cpath%20d%3D%22M7%2010l5%205%205-5%22%20stroke%3D%22%23000%22%20stroke-width%3D%223%22%20stroke-linecap%3D%22round%22%2F%3E%3C%2Fsvg%3E')] bg-no-repeat bg-[position:calc(100%-12px)_center]"
            >
              {categoryOptions.length === 0 ? (
                <option value={catId}>{formatCatName(catId)}</option>
              ) : (
                categoryOptions.map((cat) => (
                  <option key={cat} value={cat}>{formatCatName(cat)}</option>
                ))
              )}
            </select>
          </label>
          <label className="flex flex-col gap-1">
            <span className="text-[10px] font-black uppercase tracking-widest text-black/60">Store</span>
            <select
              value={storeId}
              onChange={(e) => setStoreId(e.target.value)}
              className="brutalist-input flex-1 xl:w-56 appearance-none cursor-pointer bg-white bg-[url('data:image/svg+xml;charset=US-ASCII,%3Csvg%20width%3D%2224%22%20height%3D%2224%22%20viewBox%3D%220%200%2024%2024%22%20fill%3D%22none%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Cpath%20d%3D%22M7%2010l5%205%205-5%22%20stroke%3D%22%23000%22%20stroke-width%3D%223%22%20stroke-linecap%3D%22round%22%2F%3E%3C%2Fsvg%3E')] bg-no-repeat bg-[position:calc(100%-12px)_center]"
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
            onClick={loadDrivers}
            disabled={loading}
            className="bg-black text-white brutalist-button whitespace-nowrap hover:bg-white hover:text-black hover:shadow-[4px_4px_0px_0px_rgba(0,0,0,1)]"
          >
            {loading ? "ANALYZING..." : "INSPECT"}
          </button>
        </div>
      </div>

      {error && (
        <div className="bg-red-500 border-4 border-black text-white p-4 font-bold flex flex-wrap items-center gap-4">
          <span>{error}</span>
          <button type="button" onClick={() => void loadDrivers()} className="bg-white text-black px-4 py-2 border-2 border-black font-black uppercase text-sm">
            Retry
          </button>
        </div>
      )}

      <div className="w-full h-[460px] border-4 border-black bg-white shadow-[8px_8px_0px_0px_rgba(0,0,0,1)] p-6 relative">
        {rows.length === 0 && !loading && !error && (
          <div className="h-full flex flex-col items-center justify-center gap-4 font-bold text-black/50 text-center px-4">
            <p className="uppercase tracking-widest text-sm">No driver scores for this category/store. Try another selection or Retry.</p>
          </div>
        )}

        {loading && rows.length === 0 ? (
          <div className="h-full flex items-center justify-center font-black text-2xl animate-pulse">
            Loading drivers…
          </div>
        ) : rows.length > 0 ? (
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartRows} layout="vertical" margin={{ left: 40, right: 20 }}>
              <CartesianGrid strokeDasharray="0" stroke="#000" horizontal={false} strokeWidth={2} />
              <XAxis type="number" stroke="#000" tick={{ fill: '#000', fontWeight: 800 }} axisLine={{ strokeWidth: 4 }} tickLine={{ strokeWidth: 4 }} />
              <YAxis dataKey="feature" type="category" width={180} stroke="#000" tick={{ fill: '#000', fontWeight: 900, fontSize: 14 }} axisLine={{ strokeWidth: 4 }} tickLine={{ strokeWidth: 4 }} />
              <Tooltip
                cursor={{ fill: '#FFC900', opacity: 0.3 }}
                contentStyle={{ backgroundColor: '#fff', border: '4px solid #000', borderRadius: '0', color: '#000', boxShadow: '4px 4px 0px 0px rgba(0,0,0,1)', fontWeight: 900 }}
                formatter={(value: number, _name: string, payload: { payload?: { signedValue?: number } }) => {
                  const signed = payload?.payload?.signedValue;
                  return [Number.isFinite(signed) ? signed?.toFixed(4) : value, 'SHAP impact'];
                }}
              />
              <Bar dataKey="value" fill="#000" barSize={32} stroke="#000" />
            </BarChart>
          </ResponsiveContainer>
        ) : null}
      </div>
    </div>
  );
}

