import { useEffect, useMemo, useState } from "react";
import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { apiClient, ForecastPoint } from "../api/client";

export function ForecastView(): JSX.Element {
  const [itemId, setItemId] = useState("FOODS_1_001");
  const [storeId, setStoreId] = useState("CA_1");
  const [data, setData] = useState<ForecastPoint[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const chartData = useMemo(
    () => data.map((row) => ({ ...row, dateLabel: row.date.slice(5), actual: undefined })),
    [data],
  );

  async function runForecast(): Promise<void> {
    setLoading(true);
    setError(null);
    try {
      const response = await apiClient.forecast(itemId, storeId, 28);
      setData(response.points);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Network/Compilation Error");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void runForecast();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <div className="h-full flex flex-col gap-6">
      <div className="flex flex-col xl:flex-row gap-6 items-start xl:items-end justify-between border-b-4 border-black pb-6">
        <div className="space-y-2">
          <h2 className="text-4xl md:text-5xl font-black uppercase tracking-tight text-black leading-none">
            Forecast Engine
          </h2>
          <p className="text-black/60 font-bold uppercase tracking-widest text-xs">
            Algorithmic Prediction Matrix // LGbm
          </p>
        </div>

        <div className="flex flex-wrap gap-4 w-full xl:w-auto">
          <select
            value={itemId}
            onChange={(e) => setItemId(e.target.value)}
            className="brutalist-input flex-1 xl:w-64 appearance-none cursor-pointer bg-white bg-[url('data:image/svg+xml;charset=US-ASCII,%3Csvg%20width%3D%2224%22%20height%3D%2224%22%20viewBox%3D%220%200%2024%2024%22%20fill%3D%22none%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Cpath%20d%3D%22M7%2010l5%205%205-5%22%20stroke%3D%22%23000%22%20stroke-width%3D%223%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%2F%3E%3C%2Fsvg%3E')] bg-no-repeat bg-[position:calc(100%-12px)_center]"
          >
            <option value="FOODS_1_001">FOODS_1_001 (Main)</option>
            <option value="FOODS_1_002">FOODS_1_002</option>
            <option value="FOODS_1_003">FOODS_1_003</option>
            <option value="HOBBIES_1_001">HOBBIES_1_001</option>
            <option value="HOUSEHOLD_1_001">HOUSEHOLD_1_001</option>
            <option value="FOODS_2_001">FOODS_2_001</option>
            <option value="HOUSEHOLD_2_001">HOUSEHOLD_2_001</option>
          </select>

          <select
            value={storeId}
            onChange={(e) => setStoreId(e.target.value)}
            className="brutalist-input flex-1 xl:w-48 appearance-none cursor-pointer bg-white bg-[url('data:image/svg+xml;charset=US-ASCII,%3Csvg%20width%3D%2224%22%20height%3D%2224%22%20viewBox%3D%220%200%2024%2024%22%20fill%3D%22none%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Cpath%20d%3D%22M7%2010l5%205%205-5%22%20stroke%3D%22%23000%22%20stroke-width%3D%223%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%2F%3E%3C%2Fsvg%3E')] bg-no-repeat bg-[position:calc(100%-12px)_center]"
          >
            <option value="CA_1">CA_1</option>
            <option value="CA_2">CA_2</option>
            <option value="CA_3">CA_3</option>
            <option value="TX_1">TX_1</option>
            <option value="TX_2">TX_2</option>
            <option value="TX_3">TX_3</option>
            <option value="WI_1">WI_1</option>
            <option value="WI_2">WI_2</option>
            <option value="WI_3">WI_3</option>
          </select>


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
            <p className="font-bold text-black/50 uppercase tracing-wide text-xs">This takes ~60s on first boot to compile 57,000,000 records</p>
          </div>
        )}

        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={chartData} margin={{ top: 20, right: 10, left: -20, bottom: 0 }}>
            <CartesianGrid strokeDasharray="0" stroke="#000" vertical={false} strokeWidth={1} />
            <XAxis dataKey="dateLabel" stroke="#000" tick={{ fill: '#000', fontWeight: 800 }} axisLine={{ strokeWidth: 4 }} tickLine={{ strokeWidth: 2 }} dy={10} />
            <YAxis stroke="#000" tick={{ fill: '#000', fontWeight: 800 }} axisLine={{ strokeWidth: 4 }} tickLine={{ strokeWidth: 2 }} dx={-10} />
            <Tooltip
              contentStyle={{ backgroundColor: '#FFC900', border: '4px solid #000', borderRadius: '0', color: '#000', fontWeight: '900', boxShadow: '4px 4px 0px 0px rgba(0,0,0,1)' }}
              itemStyle={{ color: '#000', fontWeight: '800' }}
            />
            <Area type="step" name="Upper Limit" dataKey="upper_bound" stroke="#000" strokeWidth={3} fill="#f1f5f9" />
            <Area type="step" name="Safe Stock" dataKey="lower_bound" stroke="#000" strokeWidth={3} fill="#FFC900" fillOpacity={0.8} />
            <Area type="step" name="Estimated Baseline" dataKey="predicted" stroke="#000" strokeWidth={5} fill="#fff" activeDot={{ r: 8, fill: '#FFC900', stroke: '#000', strokeWidth: 4 }} />
          </AreaChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
