import { useEffect, useMemo, useState } from "react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { apiClient } from "../api/client";

export function DriverExplorer(): JSX.Element {
  const [itemId, setItemId] = useState("FOODS_1_001");
  const [rows, setRows] = useState<{ feature: string; value: number }[]>([]);
  const [loading, setLoading] = useState(false);

  const chartRows = useMemo(() => [...rows].sort((a, b) => b.value - a.value), [rows]);

  async function loadDrivers(): Promise<void> {
    if (!itemId) return;
    setLoading(true);
    try {
      const response = await apiClient.drivers(itemId);
      setRows(response.drivers);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void loadDrivers();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <div className="h-full flex flex-col gap-6">
      <div className="flex flex-col md:flex-row gap-4 justify-between items-start md:items-end border-b-4 border-black pb-6">
        <div className="space-y-2">
          <h2 className="text-4xl md:text-5xl font-black uppercase tracking-tight text-black leading-none">
            Driver Heatmap
          </h2>
          <p className="text-black/60 font-bold uppercase tracking-widest text-xs">SHAP Values & Feature Importance Gain</p>
        </div>

        <div className="flex gap-4 w-full md:w-auto">
          <select
            value={itemId}
            onChange={(e) => setItemId(e.target.value)}
            className="brutalist-input flex-1 xl:w-64 appearance-none cursor-pointer bg-white bg-[url('data:image/svg+xml;charset=US-ASCII,%3Csvg%20width%3D%2224%22%20height%3D%2224%22%20viewBox%3D%220%200%2024%2024%22%20fill%3D%22none%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Cpath%20d%3D%22M7%2010l5%205%205-5%22%20stroke%3D%22%23000%22%20stroke-width%3D%223%22%20stroke-linecap%3D%22round%22%2F%3E%3C%2Fsvg%3E')] bg-no-repeat bg-[position:calc(100%-12px)_center]"
          >
            <option value="FOODS_1_001">FOODS_1_001 (Main)</option>
            <option value="FOODS_1_002">FOODS_1_002</option>
            <option value="FOODS_1_003">FOODS_1_003</option>
            <option value="HOBBIES_1_001">HOBBIES_1_001</option>
            <option value="HOUSEHOLD_1_001">HOUSEHOLD_1_001</option>
            <option value="FOODS_2_001">FOODS_2_001</option>
            <option value="HOUSEHOLD_2_001">HOUSEHOLD_2_001</option>
          </select>
          <button
            onClick={loadDrivers}
            disabled={loading}
            className="bg-black text-white brutalist-button whitespace-nowrap hover:bg-white hover:text-black hover:shadow-[4px_4px_0px_0px_rgba(0,0,0,1)]"
          >
            {loading ? "ANALYZING..." : "INSPECT"}
          </button>
        </div>
      </div>

      <div className="flex-1 min-h-[400px] w-full border-4 border-black bg-white shadow-[8px_8px_0px_0px_rgba(0,0,0,1)] p-6 relative">
        {rows.length === 0 && !loading && (
          <div className="h-full flex items-center justify-center font-black text-black/40 uppercase tracking-widest">
            NO DATA LOADED
          </div>
        )}

        {loading && rows.length === 0 ? (
          <div className="h-full flex items-center justify-center font-black text-2xl animate-pulse">
            EXTRACTING SHAP VALUES...
          </div>
        ) : (
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartRows} layout="vertical" margin={{ left: 40, right: 20 }}>
              <CartesianGrid strokeDasharray="0" stroke="#000" horizontal={false} strokeWidth={2} />
              <XAxis type="number" stroke="#000" tick={{ fill: '#000', fontWeight: 800 }} axisLine={{ strokeWidth: 4 }} tickLine={{ strokeWidth: 4 }} />
              <YAxis dataKey="feature" type="category" width={180} stroke="#000" tick={{ fill: '#000', fontWeight: 900, fontSize: 14 }} axisLine={{ strokeWidth: 4 }} tickLine={{ strokeWidth: 4 }} />
              <Tooltip
                cursor={{ fill: '#FFC900', opacity: 0.3 }}
                contentStyle={{ backgroundColor: '#fff', border: '4px solid #000', borderRadius: '0', color: '#000', boxShadow: '4px 4px 0px 0px rgba(0,0,0,1)', fontWeight: 900 }}
              />
              <Bar dataKey="value" fill="#000" barSize={32} stroke="#000" />
            </BarChart>
          </ResponsiveContainer>
        )}
      </div>
    </div>
  );
}
