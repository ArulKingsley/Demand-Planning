import { useState } from "react";
import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { apiClient } from "../api/client";
import { formatCatName, formatDeptName, formatStoreName } from "../utils/formatters";

function detectLaunchSeason(dateValue: string): string {
  if (!dateValue) {
    return "Unknown";
  }

  const parsed = new Date(dateValue);
  if (Number.isNaN(parsed.getTime())) {
    return "Unknown";
  }

  const month = parsed.getMonth() + 1;
  if (month === 11 || month === 12) {
    return "Pre-Holiday Peak";
  }
  if (month === 1 || month === 2) {
    return "Post-Holiday Slowdown";
  }
  if (month >= 6 && month <= 8) {
    return "Summer Period";
  }
  if (month >= 3 && month <= 5) {
    return "Spring Ramp-Up";
  }
  return "Back-to-School and Autumn Demand";
}

export function ColdStartTab(): JSX.Element {
  const [catId, setCatId] = useState("FOODS");
  const [deptId, setDeptId] = useState("FOODS_1");
  const [storeId, setStoreId] = useState("CA_1");
  const [priceTier, setPriceTier] = useState("mid");
  const [launchDate, setLaunchDate] = useState(new Date().toISOString().split('T')[0]);
  const [result, setResult] = useState<{ estimate: number; confidence_range: number[]; explanation: string } | null>(null);
  const [loading, setLoading] = useState(false);
  const launchSeason = detectLaunchSeason(launchDate);
  const estimatePerDay = result?.estimate ?? 0;
  const estimatePerWeek = estimatePerDay * 7;
  const estimatePerMonth = estimatePerDay * 30;

  async function submit(): Promise<void> {
    setLoading(true);
    try {
      const derivedState = storeId.split("_")[0] || "CA";
      const response = await apiClient.coldStart(
        { cat_id: catId, dept_id: deptId, store_id: storeId, state_id: derivedState, price_tier: priceTier },
        launchDate
      );
      setResult(response);
    } finally {
      setLoading(false);
    }
  }


  const chartData = result
    ? [
      { name: "Lower 95%", probability: 0.05, value: result.confidence_range[0] },
      { name: "Expected", probability: 0.99, value: result.estimate },
      { name: "Upper 95%", probability: 0.05, value: result.confidence_range[1] },
    ]
    : [];

  return (
    <div className="h-full flex flex-col gap-6">
      <div className="border-b-4 border-black pb-6">
        <h2 className="text-4xl md:text-5xl font-black uppercase tracking-tight text-black leading-none mb-2">
          Bayesian Setup
        </h2>
        <p className="text-black/60 font-bold uppercase tracking-widest text-xs">Simulate Demand Distributions for 0-History Products</p>
      </div>

      <div className="grid grid-cols-2 lg:grid-cols-5 gap-4 bg-white border-4 border-black shadow-[8px_8px_0px_0px_rgba(0,0,0,1)] p-6">
        <select value={catId} onChange={(e) => setCatId(e.target.value)} className="brutalist-input appearance-none cursor-pointer bg-white bg-[url('data:image/svg+xml;charset=US-ASCII,%3Csvg%20width%3D%2224%22%20height%3D%2224%22%20viewBox%3D%220%200%2024%2024%22%20fill%3D%22none%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Cpath%20d%3D%22M7%2010l5%205%205-5%22%20stroke%3D%22%23000%22%20stroke-width%3D%223%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%2F%3E%3C%2Fsvg%3E')] bg-no-repeat bg-[position:calc(100%-12px)_center]">
          <option value="FOODS">{formatCatName("FOODS")}</option>
          <option value="HOBBIES">{formatCatName("HOBBIES")}</option>
          <option value="HOUSEHOLD">{formatCatName("HOUSEHOLD")}</option>
        </select>
        <select value={deptId} onChange={(e) => setDeptId(e.target.value)} className="brutalist-input appearance-none cursor-pointer bg-white bg-[url('data:image/svg+xml;charset=US-ASCII,%3Csvg%20width%3D%2224%22%20height%3D%2224%22%20viewBox%3D%220%200%2024%2024%22%20fill%3D%22none%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Cpath%20d%3D%22M7%2010l5%205%205-5%22%20stroke%3D%22%23000%22%20stroke-width%3D%223%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%2F%3E%3C%2Fsvg%3E')] bg-no-repeat bg-[position:calc(100%-12px)_center]">
          <option value="FOODS_1">{formatDeptName("FOODS_1")}</option>
          <option value="FOODS_2">{formatDeptName("FOODS_2")}</option>
          <option value="FOODS_3">{formatDeptName("FOODS_3")}</option>
          <option value="HOBBIES_1">{formatDeptName("HOBBIES_1")}</option>
          <option value="HOUSEHOLD_1">{formatDeptName("HOUSEHOLD_1")}</option>
        </select>
        <select value={storeId} onChange={(e) => setStoreId(e.target.value)} className="brutalist-input appearance-none cursor-pointer bg-white bg-[url('data:image/svg+xml;charset=US-ASCII,%3Csvg%20width%3D%2224%22%20height%3D%2224%22%20viewBox%3D%220%200%2024%2024%22%20fill%3D%22none%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Cpath%20d%3D%22M7%2010l5%205%205-5%22%20stroke%3D%22%23000%22%20stroke-width%3D%223%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%2F%3E%3C%2Fsvg%3E')] bg-no-repeat bg-[position:calc(100%-12px)_center]">
          <option value="CA_1">{formatStoreName("CA_1")}</option>
          <option value="CA_2">{formatStoreName("CA_2")}</option>
          <option value="TX_1">{formatStoreName("TX_1")}</option>
          <option value="WI_1">{formatStoreName("WI_1")}</option>
        </select>
        <select value={priceTier} onChange={(e) => setPriceTier(e.target.value)} className="brutalist-input appearance-none cursor-pointer bg-white bg-[url('data:image/svg+xml;charset=US-ASCII,%3Csvg%20width%3D%2224%22%20height%3D%2224%22%20viewBox%3D%220%200%2024%2024%22%20fill%3D%22none%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Cpath%20d%3D%22M7%2010l5%205%205-5%22%20stroke%3D%22%23000%22%20stroke-width%3D%223%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%2F%3E%3C%2Fsvg%3E')] bg-no-repeat bg-[position:calc(100%-12px)_center]">
          <option value="low">Budget Tier</option>
          <option value="mid">Standard Tier</option>
          <option value="high">Premium Tier</option>
          <option value="premium">Luxury Tier</option>
        </select>
        <input
          type="date"
          value={launchDate}
          onChange={(e) => setLaunchDate(e.target.value)}
          className="brutalist-input uppercase font-black"
          title="Target Launch Date"
        />
      </div>
      <div className="-mt-2">
        <span className="inline-block border-2 border-black bg-[#FFC900] text-black px-3 py-1 text-[11px] font-black uppercase tracking-widest">
          Launch Season: {launchSeason}
        </span>
      </div>


      <button onClick={submit} disabled={loading} className="w-full sm:w-auto self-start bg-black text-[#FFC900] brutalist-button hover:bg-[#FFC900] hover:text-black hover:shadow-[4px_4px_0px_0px_rgba(0,0,0,1)] !text-lg !py-4 !px-12">
        {loading ? "CALCULATING PRIOR..." : "GENERATE SPATIAL SIMULATION"}
      </button>

      {result && (
        <div className="flex-1 grid lg:grid-cols-2 gap-8 mt-4">

          {/* Chart Card */}
          <div className="bg-white border-4 border-black shadow-[8px_8px_0px_0px_rgba(0,0,0,1)] p-6 flex flex-col">
            <h3 className="text-black font-black uppercase tracking-widest mb-6 flex items-center gap-3">
              <span className="w-4 h-4 bg-black"></span>
              Conjugate Normal Probability
            </h3>
            <div className="flex-1 min-h-[220px]">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={chartData} margin={{ left: -20, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="0" stroke="#000" vertical={false} strokeWidth={2} />
                  <XAxis dataKey="name" stroke="#000" tick={{ fill: '#000', fontWeight: 800 }} axisLine={{ strokeWidth: 4 }} tickLine={{ strokeWidth: 4 }} />
                  <YAxis stroke="#000" tick={{ fill: '#000', fontWeight: 800 }} axisLine={{ strokeWidth: 4 }} tickLine={{ strokeWidth: 4 }} />
                  <Tooltip contentStyle={{ backgroundColor: '#FFC900', border: '4px solid #000', borderRadius: '0', color: '#000', fontWeight: 900, boxShadow: '4px 4px 0px 0px rgba(0,0,0,1)' }} />
                  <Area type="step" dataKey="probability" stroke="#000" strokeWidth={5} fill="#FFC900" activeDot={{ r: 8, fill: '#000' }} />
                </AreaChart>
              </ResponsiveContainer>
            </div>
            <div className="flex justify-between items-center px-6 py-4 bg-[#FFC900] border-4 border-black mt-6">
              <span className="text-black font-bold uppercase tracking-widest">Mean Estimation</span>
              <span className="text-black font-black text-2xl">{result.estimate.toFixed(2)} units</span>
            </div>
            <div className="border-4 border-black mt-4 bg-white p-4">
              <p className="text-black font-black uppercase tracking-widest text-xs mb-3">Ordering Horizon View</p>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-black">
                <div className="border-2 border-black px-3 py-2 bg-[#f8fafc]">
                  <p className="text-[10px] font-bold uppercase tracking-widest text-black/70">Per Day</p>
                  <p className="text-lg font-black">{estimatePerDay.toFixed(2)} units</p>
                </div>
                <div className="border-2 border-black px-3 py-2 bg-[#f8fafc]">
                  <p className="text-[10px] font-bold uppercase tracking-widest text-black/70">Per Week</p>
                  <p className="text-lg font-black">{estimatePerWeek.toFixed(1)} units</p>
                </div>
                <div className="border-2 border-black px-3 py-2 bg-[#f8fafc]">
                  <p className="text-[10px] font-bold uppercase tracking-widest text-black/70">Per Month</p>
                  <p className="text-lg font-black">{estimatePerMonth.toFixed(1)} units</p>
                </div>
              </div>
            </div>
          </div>

          {/* AI Explanation Card */}
          <div className="bg-black border-4 border-[#FFC900] shadow-[8px_8px_0px_0px_#FFC900] p-8 text-white flex flex-col">
            <h3 className="text-[#FFC900] font-black tracking-widest uppercase mb-6 flex items-center gap-4 text-2xl">
              <span className="bg-[#FFC900] text-black px-2 py-1">AI</span>
              Strategy Briefing
            </h3>
            <div className="text-white font-bold leading-relaxed overflow-y-auto h-full pr-4 text-lg">
              {result.explanation.split('\n').map((line, i) => (
                <p key={i} className="mb-4">{line}</p>
              ))}
            </div>
          </div>

        </div>
      )}
    </div>
  );
}
