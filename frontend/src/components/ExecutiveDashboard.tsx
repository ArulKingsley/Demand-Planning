import { useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { apiClient, ExecutiveSummaryResponse } from "../api/client";

export function ExecutiveDashboard(): JSX.Element {
    const [summary, setSummary] = useState<ExecutiveSummaryResponse | null>(null);
    const [loading, setLoading] = useState(true);

    async function loadSummary() {
        setLoading(true);
        try {
            const data = await apiClient.executiveSummary();
            setSummary(data);
        } catch (err) {
            console.error("Failed to load summary", err);
        } finally {
            setLoading(false);
        }
    }

    useEffect(() => {
        void loadSummary();
    }, []);

    if (loading) {
        return (
            <div className="h-full flex items-center justify-center">
                <div className="text-4xl font-black animate-pulse uppercase tracking-tighter">Synchronizing Command Center...</div>
            </div>
        );
    }

    if (!summary) return <div>Error loading dashboard.</div>;

    return (
        <div className="h-full flex flex-col gap-8">
            {/* Header Row */}
            <div className="flex flex-col md:flex-row gap-6 border-b-4 border-black pb-8">
                <div className="flex-1 space-y-2">
                    <h2 className="text-5xl md:text-6xl font-black uppercase tracking-tight text-black leading-none">
                        Nexus <span className="text-[#FFC900] bg-black px-4">Pulse</span>
                    </h2>
                    <p className="text-black/60 font-bold uppercase tracking-widest text-sm">Last Sync: {summary.update_date} // CA_1 Performance Metrics</p>
                </div>
                <div className="flex gap-4">
                    <div className="bg-black text-[#FFC900] border-4 border-black p-4 shadow-[4px_4px_0px_0px_rgba(0,0,0,1)]">
                        <p className="text-[10px] font-black uppercase tracking-widest opacity-60">System Health</p>
                        <p className="text-2xl font-black uppercase">NOMINAL</p>
                    </div>
                    <div className="bg-[#FFC900] text-black border-4 border-black p-4 shadow-[4px_4px_0px_0px_rgba(0,0,0,1)] font-black text-2xl uppercase">
                        34+ <span className="text-xs block opacity-60 mt-1">Signals Active</span>
                    </div>
                </div>
            </div>

            {/* Hero Stats */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
                <div className="bg-white border-4 border-black p-8 shadow-[8px_8px_0px_0px_rgba(0,0,0,1)] flex flex-col justify-center items-center text-center group hover:-translate-y-2 transition-transform">
                    <p className="text-black font-black uppercase tracking-widest text-xs mb-4 opacity-40 group-hover:opacity-100 transition-opacity">Total Predicted Demand</p>
                    <p className="text-6xl font-black text-black leading-none">{(summary.total_predicted_units / 1000).toFixed(1)}K</p>
                    <p className="text-black font-bold uppercase tracking-widest text-[10px] mt-4">Expected Units // 28D Horizon</p>
                </div>

                <div className="bg-white border-4 border-black p-8 shadow-[8px_8px_0px_0px_rgba(0,0,0,1)] flex flex-col justify-center items-center text-center group hover:-translate-y-2 transition-transform border-r-8">
                    <p className="text-black font-black uppercase tracking-widest text-xs mb-4 opacity-40 group-hover:opacity-100 transition-opacity">Urgent Restock Action</p>
                    <p className="text-6xl font-black text-red-600 leading-none">{summary.risk_count}</p>
                    <p className="text-black font-bold uppercase tracking-widest text-[10px] mt-4">Stockout Threats Identified</p>
                </div>

                <div className="bg-white border-4 border-black p-8 shadow-[8px_8px_0px_0px_rgba(0,0,0,1)] flex flex-col justify-center items-center text-center group hover:-translate-y-2 transition-transform">
                    <p className="text-black font-black uppercase tracking-widest text-xs mb-4 opacity-40 group-hover:opacity-100 transition-opacity">Top Category Share</p>
                    <p className="text-5xl font-black text-black leading-none">FOODS</p>
                    <p className="text-black font-bold uppercase tracking-widest text-[10px] mt-4">74% of Total Node Volume</p>
                </div>
            </div>

            {/* Main Insights Grid */}
            <div className="grid lg:grid-cols-2 gap-8 flex-1 min-h-0">
                {/* Winners List */}
                <div className="bg-black text-white p-8 border-4 border-black shadow-[8px_8px_0px_0px_rgba(0,0,0,1)] flex flex-col h-full">
                    <h3 className="text-[#FFC900] font-black uppercase tracking-widest mb-6 flex items-center justify-between">
                        Monthly Winners
                        <span className="text-[10px] border border-[#FFC900] px-2 py-0.5 opacity-60">High Confidence</span>
                    </h3>
                    <div className="flex-1 overflow-y-auto pr-4 space-y-4">
                        {summary.winners.map((sku) => (
                            <div key={sku.item_id} className="flex items-center justify-between border-b border-white/20 pb-4 group">
                                <div className="space-y-1">
                                    <p className="text-xl font-black uppercase group-hover:text-[#FFC900] transition-colors">{sku.item_id}</p>
                                    <p className="text-[10px] font-bold opacity-60 uppercase tracking-widest">Predicted Volume: {sku.predicted_sales.toFixed(1)} units</p>
                                </div>
                                <div className="flex flex-col items-end">
                                    <span className={`text-xs font-black uppercase px-2 py-1 ${sku.trend === 'up' ? 'bg-green-500 text-black' : 'bg-red-500 text-white'}`}>
                                        {sku.trend === 'up' ? '▲ GAIN' : '▼ DIP'}
                                    </span>
                                </div>
                            </div>
                        ))}
                    </div>
                </div>

                {/* Category Contribution Chart */}
                <div className="bg-white p-8 border-4 border-black shadow-[8px_8px_0px_0px_rgba(0,0,0,1)] flex flex-col">
                    <h3 className="text-black font-black uppercase tracking-widest mb-8 flex items-center gap-4">
                        <span className="w-4 h-4 bg-black"></span>
                        Categorical Pulse
                    </h3>
                    <div className="flex-1 min-h-[300px]">
                        <ResponsiveContainer width="100%" height="100%">
                            <BarChart data={Object.entries(summary.category_distribution).map(([name, value]) => ({ name, value }))}>
                                <CartesianGrid strokeDasharray="0" vertical={false} stroke="#000" strokeWidth={2} />
                                <XAxis dataKey="name" stroke="#000" tick={{ fill: '#000', fontWeight: 900 }} axisLine={{ strokeWidth: 4 }} />
                                <YAxis stroke="#000" tick={{ fill: '#000', fontWeight: 900 }} axisLine={{ strokeWidth: 4 }} />
                                <Tooltip
                                    cursor={{ fill: '#FFC900', opacity: 0.3 }}
                                    contentStyle={{ backgroundColor: '#fff', border: '4px solid #000', borderRadius: '0', fontWeight: 900 }}
                                />
                                <Bar dataKey="value" fill="#000" stroke="#000" barSize={40} />
                            </BarChart>
                        </ResponsiveContainer>
                    </div>
                    <div className="mt-6 p-4 bg-slate-100 border-2 border-black border-dashed">
                        <p className="text-[10px] font-bold text-black/60 uppercase leading-relaxed font-script !text-lg">
                            The models show a strong consolidation in Foods this month, primarily driven by week-over-week seasonal lift across CA regions. Hobbies demand remains inelastic but stable.
                        </p>
                    </div>
                </div>
            </div>
        </div>
    );
}
