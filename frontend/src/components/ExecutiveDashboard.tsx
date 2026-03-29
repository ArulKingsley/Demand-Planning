import { useCallback, useEffect, useMemo, useState } from "react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { apiClient, ExecutiveSummaryResponse } from "../api/client";
import { formatCatName, formatItemName } from "../utils/formatters";

export function ExecutiveDashboard(): JSX.Element {
    const [summary, setSummary] = useState<ExecutiveSummaryResponse | null>(null);
    const [loading, setLoading] = useState(true);
    const [error, setError] = useState<string | null>(null);

    const loadSummary = useCallback(async () => {
        setLoading(true);
        setError(null);
        try {
            const data = await apiClient.executiveSummary();
            setSummary(data);
        } catch (err) {
            setSummary(null);
            setError(err instanceof Error ? err.message : "Could not load overview. Is the API running on port 8000?");
        } finally {
            setLoading(false);
        }
    }, []);

    useEffect(() => {
        void loadSummary();
    }, [loadSummary]);

    const topCategory = useMemo(() => {
        if (!summary?.category_distribution) return { id: "—", pct: 0 };
        const entries = Object.entries(summary.category_distribution);
        if (entries.length === 0) return { id: "—", pct: 0 };
        entries.sort((a, b) => b[1] - a[1]);
        return { id: formatCatName(entries[0][0]), pct: Math.round(entries[0][1] * 100) };
    }, [summary]);

    const monthComparisonData = useMemo(() => {
        const provided = summary?.monthly_category_comparison ?? [];
        if (provided.length > 0) {
            return provided.map((row) => ({
                name: formatCatName(row.cat_id),
                thisMonth: Number(row.this_month_units) || 0,
                lastMonth: Number(row.last_month_units) || 0,
            }));
        }

        // Fallback to category share if older backend response shape is returned.
        return Object.entries(summary?.category_distribution ?? {}).map(([name, value]) => ({
            name: formatCatName(name),
            thisMonth: value,
            lastMonth: value,
        }));
    }, [summary]);

    const categoryNarrative = useMemo(() => {
        if (!monthComparisonData.length) return "";
        const ranked = monthComparisonData
            .map((r) => ({
                name: r.name,
                delta: r.thisMonth - r.lastMonth,
            }))
            .sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta));
        const lead = ranked[0];
        const direction = lead.delta >= 0 ? "up" : "down";
        return `${lead.name} moved the most month-on-month (${direction} ${Math.abs(lead.delta).toFixed(0)} units).`;
    }, [monthComparisonData]);

    if (loading) {
        return (
            <div className="h-full flex items-center justify-center">
                <div className="text-4xl font-black animate-pulse uppercase tracking-tighter">Loading overview…</div>
            </div>
        );
    }

    if (error) {
        return (
            <div className="h-full flex flex-col items-center justify-center gap-6 p-8">
                <div className="border-4 border-black bg-red-500 text-white p-6 max-w-lg text-center font-bold">
                    {error}
                </div>
                <button
                    type="button"
                    onClick={() => void loadSummary()}
                    className="brutalist-button bg-[#FFC900] border-4 border-black px-8 py-3"
                >
                    Retry
                </button>
            </div>
        );
    }

    if (!summary) return <div className="p-8 font-bold">No data.</div>;

    const driftList = summary.drifting_skus ?? [];
    const hasDrift = driftList.length > 0;

    return (
        <div className="h-full flex flex-col gap-8">
            {hasDrift && (
                <div className="border-4 border-black bg-red-500 text-white p-4 shadow-[8px_8px_0px_0px_rgba(0,0,0,1)] flex items-center gap-6 animate-pulse">
                    <div className="text-4xl font-black">!</div>
                    <div>
                        <p className="font-black uppercase tracking-widest text-sm">Demand pattern shift</p>
                        <p className="font-bold text-xs mt-1">SKUs with unusual recent vs prior demand: {driftList.join(", ")}</p>
                    </div>
                </div>
            )}

            {/* Header Row */}
            <div className="flex flex-col md:flex-row gap-6 border-b-4 border-black pb-8">
                <div className="flex-1 space-y-2">
                    <h2 className="text-5xl md:text-6xl font-black uppercase tracking-tight text-black leading-none">
                        Demand <span className="text-[#FFC900] bg-black px-4">IQ</span>
                    </h2>
                    <p className="text-black/60 font-bold uppercase tracking-widest text-sm">
                        Last data: {summary.update_date} · Store CA_1
                    </p>
                </div>
                <div className="flex gap-4">
                    <div className="bg-black text-[#FFC900] border-4 border-black p-4 shadow-[4px_4px_0px_0px_rgba(0,0,0,1)]">
                        <p className="text-[10px] font-black uppercase tracking-widest opacity-60">Status</p>
                        <p className="text-2xl font-black uppercase">{summary.risk_count > 5 ? "ATTENTION" : "OK"}</p>
                    </div>
                    <div className="bg-[#FFC900] text-black border-4 border-black p-4 shadow-[4px_4px_0px_0px_rgba(0,0,0,1)] font-black text-2xl uppercase">
                        {summary.risk_count}{" "}
                        <span className="text-xs block opacity-60 mt-1 normal-case font-bold">Stock risks (CA_1)</span>
                    </div>
                </div>
            </div>

            {/* Hero Stats */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
                <div className="bg-white border-4 border-black p-8 shadow-[8px_8px_0px_0px_rgba(0,0,0,1)] flex flex-col justify-center items-center text-center group hover:-translate-y-2 transition-transform">
                    <p className="text-black font-black uppercase tracking-widest text-xs mb-4 opacity-40 group-hover:opacity-100 transition-opacity">
                        Total predicted demand
                    </p>
                    <p className="text-6xl font-black text-black leading-none">{(summary.total_predicted_units / 1000).toFixed(1)}K</p>
                    <p className="text-black font-bold uppercase tracking-widest text-[10px] mt-4">Units (winner rollup · demo horizon)</p>
                </div>

                <div className="bg-white border-4 border-black p-8 shadow-[8px_8px_0px_0px_rgba(0,0,0,1)] flex flex-col justify-center items-center text-center group hover:-translate-y-2 transition-transform border-r-8">
                    <p className="text-black font-black uppercase tracking-widest text-xs mb-4 opacity-40 group-hover:opacity-100 transition-opacity">
                        Restock attention
                    </p>
                    <p className="text-6xl font-black text-red-600 leading-none">{summary.risk_count}</p>
                    <p className="text-black font-bold uppercase tracking-widest text-[10px] mt-4">SKUs below half of expected demand</p>
                </div>

                <div className="bg-white border-4 border-black p-8 shadow-[8px_8px_0px_0px_rgba(0,0,0,1)] flex flex-col justify-center items-center text-center group hover:-translate-y-2 transition-transform">
                    <p className="text-black font-black uppercase tracking-widest text-xs mb-4 opacity-40 group-hover:opacity-100 transition-opacity">
                        Top category (share)
                    </p>
                    <p className="text-5xl font-black text-black leading-none">{topCategory.id}</p>
                    <p className="text-black font-bold uppercase tracking-widest text-[10px] mt-4">{topCategory.pct}% of row volume in sample</p>
                </div>
            </div>

            {/* Main Insights Grid */}
            <div className="grid lg:grid-cols-2 gap-8 flex-1 min-h-0">
                {/* Winners List */}
                <div className="bg-black text-white p-8 border-4 border-black shadow-[8px_8px_0px_0px_rgba(0,0,0,1)] flex flex-col h-full">
                    <h3 className="text-[#FFC900] font-black uppercase tracking-widest mb-6 flex items-center justify-between">
                        Top movers
                        <span className="text-[10px] border border-[#FFC900] px-2 py-0.5 opacity-60">By recent demand</span>
                    </h3>
                    <div className="flex-1 overflow-y-auto pr-4 space-y-4">
                        {summary.winners.map((sku) => (
                            <div key={sku.item_id} className="flex items-center justify-between border-b border-white/20 pb-4 group">
                                <div className="space-y-1">
                                    <p className="text-xl font-black uppercase group-hover:text-[#FFC900] transition-colors">{formatItemName(sku.item_id)}</p>
                                    <p className="text-[10px] font-bold opacity-60 uppercase tracking-widest">
                                        Predicted volume: {sku.predicted_sales.toFixed(1)} units
                                    </p>
                                </div>
                                <div className="flex flex-col items-end">
                                    <span
                                        className={`text-xs font-black uppercase px-2 py-1 ${
                                            sku.trend === "up" ? "bg-green-500 text-black" : "bg-red-500 text-white"
                                        }`}
                                    >
                                        {sku.trend === "up" ? "▲ UP" : "▼ DOWN"}
                                    </span>
                                </div>
                            </div>
                        ))}
                    </div>
                </div>

                {/* Category Contribution Chart */}
                <div className="bg-white p-8 border-4 border-black shadow-[8px_8px_0px_0px_rgba(0,0,0,1)] flex flex-col">
                    <h3 className="text-black font-black uppercase tracking-widest mb-8 flex items-center gap-4">
                        <span className="w-4 h-4 bg-black" />
                        Month-on-month sales
                    </h3>
                    <div className="flex-1 min-h-[300px]">
                        <ResponsiveContainer width="100%" height="100%">
                            <BarChart data={monthComparisonData}>
                                <CartesianGrid strokeDasharray="0" vertical={false} stroke="#000" strokeWidth={2} />
                                <XAxis dataKey="name" stroke="#000" tick={{ fill: "#000", fontWeight: 900 }} axisLine={{ strokeWidth: 4 }} />
                                <YAxis stroke="#000" tick={{ fill: "#000", fontWeight: 900 }} axisLine={{ strokeWidth: 4 }} />
                                <Tooltip
                                    cursor={{ fill: "#FFC900", opacity: 0.3 }}
                                    contentStyle={{ backgroundColor: "#fff", border: "4px solid #000", borderRadius: "0", fontWeight: 900 }}
                                />
                                <Bar
                                    dataKey="lastMonth"
                                    name={summary.last_month_label || "Last month"}
                                    fill="#94a3b8"
                                    stroke="#000"
                                    barSize={24}
                                />
                                <Bar
                                    dataKey="thisMonth"
                                    name={summary.this_month_label || "This month"}
                                    fill="#000"
                                    stroke="#000"
                                    barSize={24}
                                />
                            </BarChart>
                        </ResponsiveContainer>
                    </div>
                    <div className="mt-6 p-4 bg-slate-100 border-2 border-black border-dashed">
                        <p className="text-[10px] font-bold text-black/80 uppercase leading-relaxed">{categoryNarrative}</p>
                    </div>
                </div>
            </div>
        </div>
    );
}
