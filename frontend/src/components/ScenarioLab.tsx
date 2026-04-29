import { useEffect, useMemo, useState } from "react";
import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { apiClient, ForecastOptionsItem, WhatIfResponse, WhatIfScenario } from "../api/client";
import { formatCatName, formatStoreName } from "../utils/formatters";

export function ScenarioLab(): JSX.Element {
    const [catId, setCatId] = useState("FOODS");
    const [storeId, setStoreId] = useState("CA_1");
    const [priceChange, setPriceChange] = useState<number>(0);
    const [hasPromo, setHasPromo] = useState(false);
    const [hasWeather, setHasWeather] = useState(false);

    const [data, setData] = useState<WhatIfResponse | null>(null);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState<string | null>(null);
    const [options, setOptions] = useState<ForecastOptionsItem[]>([]);

    const categoryOptions = ["FOODS", "HOBBIES", "HOUSEHOLD"] as const;

    const storeOptions = useMemo(() => {
        const stores = new Set<string>();
        options.forEach((o) => o.stores.forEach((s) => stores.add(s)));
        const sorted = Array.from(stores).sort();
        return sorted.length ? sorted : ["CA_1"];
    }, [options]);

    useEffect(() => {
        async function loadOptions(): Promise<void> {
            try {
                const response = await apiClient.forecastOptions();
                if (!response.items.length) return;
                setOptions(response.items);

                const stores = new Set<string>();
                response.items.forEach((item) => item.stores.forEach((store) => stores.add(store)));
                const initialStore = stores.has(storeId) ? storeId : Array.from(stores).sort()[0];
                if (initialStore && initialStore !== storeId) {
                    setStoreId(initialStore);
                }
            } catch {
                // Keep fallback defaults if options endpoint is unavailable.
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

    async function runSimulation(): Promise<void> {
        setLoading(true);
        setError(null);
        try {
            const scenarios: WhatIfScenario[] = [];
            if (priceChange !== 0) {
                scenarios.push({ type: "price_change", params: { change_pct: priceChange } });
            }
            if (hasPromo) {
                scenarios.push({ type: "promotion", params: {} });
            }
            if (hasWeather) {
                scenarios.push({ type: "extreme_weather", params: {} });
            }

            const response = await apiClient.whatIfCategory(catId, storeId, 28, scenarios);
            setData(response);
        } catch (err) {
            setError(err instanceof Error ? err.message : "Network/Compilation Error");
        } finally {
            setLoading(false);
        }
    }

    const chartData = data ? data.dates.map((d, i) => ({
        dateLabel: d.slice(5),
        baseline: data.baseline.predicted[i],
        scenario: data.scenario.predicted[i],
    })) : [];

    return (
        <div className="h-full flex flex-col gap-6">
            <div className="flex flex-col xl:flex-row gap-6 items-start xl:items-end justify-between border-b-4 border-black pb-6">
                <div className="space-y-2">
                    <h2 className="text-4xl md:text-5xl font-black uppercase tracking-tight text-black leading-none">
                        What-if scenarios
                    </h2>
                    <p className="text-black/60 font-bold uppercase tracking-widest text-xs">
                        Change price, promo, or weather — compare to baseline demand
                    </p>
                </div>

                <div className="flex flex-wrap gap-4 w-full xl:w-auto items-end">
                    <label className="flex flex-col gap-1 flex-1 xl:w-64">
                        <span className="text-[10px] font-black uppercase tracking-widest text-black/60">Category</span>
                        <select
                            value={catId}
                            onChange={(e) => setCatId(e.target.value)}
                            className="brutalist-input w-full appearance-none cursor-pointer bg-white"
                        >
                            {categoryOptions.map((cat) => (
                                <option key={cat} value={cat}>{formatCatName(cat)}</option>
                            ))}
                        </select>
                    </label>

                    <label className="flex flex-col gap-1 flex-1 xl:w-48">
                        <span className="text-[10px] font-black uppercase tracking-widest text-black/60">Store</span>
                        <select
                            value={storeId}
                            onChange={(e) => setStoreId(e.target.value)}
                            className="brutalist-input w-full appearance-none cursor-pointer bg-white"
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
                        onClick={runSimulation}
                        disabled={loading}
                        className="bg-[#00E5FF] brutalist-button whitespace-nowrap !px-8 text-black"
                    >
                        {loading ? "SIMULATING..." : "RUN SCENARIO"}
                    </button>
                </div>
            </div>

            <div className="flex flex-col lg:flex-row gap-6">
                {/* Controls Sidebar */}
                <div className="w-full lg:w-80 flex flex-col gap-4">
                    <div className="border-4 border-black p-4 bg-white">
                        <h3 className="font-black uppercase text-xl mb-4 border-b-2 border-black pb-2">Variables</h3>

                        <div className="space-y-4">
                            <div>
                                <label className="block font-bold text-sm uppercase mb-1">Price Adjustment (%)</label>
                                <div className="flex items-center gap-2">
                                    <input
                                        type="range"
                                        min="-50"
                                        max="50"
                                        step="5"
                                        value={priceChange}
                                        onChange={(e) => setPriceChange(parseInt(e.target.value, 10))}
                                        className="w-full form-range accent-black"
                                    />
                                    <span className="font-black w-12 text-right">{priceChange > 0 ? `+${priceChange}` : priceChange}%</span>
                                </div>
                            </div>

                            <label className="flex items-center gap-3 cursor-pointer border-2 border-black p-2 hover:bg-[#FFC900] transition-colors">
                                <input
                                    type="checkbox"
                                    checked={hasPromo}
                                    onChange={(e) => setHasPromo(e.target.checked)}
                                    className="w-5 h-5 accent-black border-2 border-black"
                                />
                                <span className="font-bold uppercase text-sm">Aggressive Promo Campaign</span>
                            </label>

                            <label className="flex items-center gap-3 cursor-pointer border-2 border-black p-2 hover:bg-blue-400 transition-colors">
                                <input
                                    type="checkbox"
                                    checked={hasWeather}
                                    onChange={(e) => setHasWeather(e.target.checked)}
                                    className="w-5 h-5 accent-black border-2 border-black"
                                />
                                <span className="font-bold uppercase text-sm">Extreme Weather Event</span>
                            </label>
                        </div>
                    </div>

                    {/* Intelligent Insights (Elasticity) */}
                    {data && (
                        <div className="border-4 border-black p-4 bg-[#FFC900]">
                            <h3 className="font-black uppercase text-xl mb-4 border-b-2 border-black pb-2">AI Intelligence</h3>
                            <div className="space-y-4">
                                {data.elasticity_score !== undefined && (
                                    <div>
                                        <p className="text-sm font-bold uppercase tracking-wide opacity-70">Calculated Elasticity</p>
                                        <p className="text-4xl font-black">{data.elasticity_score.toFixed(2)}</p>
                                    </div>
                                )}
                                {data.optimal_price !== undefined && (
                                    <div>
                                        <p className="text-sm font-bold uppercase tracking-wide opacity-70">Revenue-Maximizing Price</p>
                                        <p className="text-4xl font-black">${data.optimal_price.toFixed(2)}</p>
                                    </div>
                                )}
                                <div>
                                    <p className="text-sm font-bold uppercase tracking-wide opacity-70">Recommendation</p>
                                    <p className="text-2xl font-black uppercase text-black">{data.recommendation.replace('_', ' ')}</p>
                                </div>
                                <div className="pt-2 border-t-2 border-black/20">
                                    <p className="text-xs font-bold leading-relaxed">{data.ai_explanation}</p>
                                </div>
                                <p className="text-[11px] leading-relaxed font-bold text-black/70 border-t border-black/20 pt-2">
                                    Price elasticity estimated from historical M5 price-quantity relationships. Interaction effects between scenarios are not modelled in this version.
                                </p>
                            </div>
                        </div>
                    )}
                </div>

                {/* Main Chart Area */}
                <div className="flex-1 flex flex-col gap-4">
                    {error && (
                        <div className="bg-red-500 border-4 border-black text-white p-4 font-bold uppercase flex items-center gap-4">
                            <span className="text-2xl">X</span>
                            <span>{error}</span>
                        </div>
                    )}

                    <div className="flex gap-4">
                        <div className="flex-1 border-4 border-black p-4 bg-white shadow-[4px_4px_0px_0px_rgba(0,0,0,1)]">
                            <p className="text-xs font-bold uppercase tracking-widest text-black/50">Baseline Impact</p>
                            <p className="text-3xl font-black">{data ? data.total_baseline_units.toFixed(0) : "---"}</p>
                        </div>
                        <div className={`flex-1 border-4 border-black p-4 shadow-[4px_4px_0px_0px_rgba(0,0,0,1)] ${data && data.total_demand_change_pct > 0 ? 'bg-[#00E5FF]' : data && data.total_demand_change_pct < 0 ? 'bg-red-400' : 'bg-white'}`}>
                            <p className="text-xs font-bold uppercase tracking-widest text-black/50">Scenario Impact</p>
                            <div className="flex items-baseline gap-2">
                                <p className="text-3xl font-black">{data ? data.total_scenario_units.toFixed(0) : "---"}</p>
                                {data && (
                                    <p className="text-lg font-bold">
                                        ({data.total_demand_change_pct > 0 ? '+' : ''}{data.total_demand_change_pct.toFixed(1)}%)
                                    </p>
                                )}
                            </div>
                        </div>
                    </div>

                    <div className="flex-1 min-h-[400px] border-4 border-black bg-white shadow-[6px_6px_0px_0px_rgba(0,0,0,1)] p-4">
                        {chartData.length === 0 ? (
                            <div className="w-full h-full flex items-center justify-center font-bold text-black/40 uppercase tracking-widest">
                                Variables set. Awaiting simulation.
                            </div>
                        ) : (
                            <ResponsiveContainer width="100%" height="100%">
                                <AreaChart data={chartData} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                                    <CartesianGrid strokeDasharray="0" stroke="#ccc" vertical={false} strokeWidth={1} />
                                    <XAxis dataKey="dateLabel" stroke="#000" tick={{ fill: '#000', fontWeight: 800 }} axisLine={{ strokeWidth: 3 }} tickLine={{ strokeWidth: 2 }} dy={10} />
                                    <YAxis stroke="#000" tick={{ fill: '#000', fontWeight: 800 }} axisLine={{ strokeWidth: 3 }} tickLine={{ strokeWidth: 2 }} dx={-10} />
                                    <Tooltip
                                        contentStyle={{ backgroundColor: '#fff', border: '4px solid #000', borderRadius: '0', color: '#000', fontWeight: '900', boxShadow: '4px 4px 0px 0px rgba(0,0,0,1)' }}
                                        itemStyle={{ color: '#000', fontWeight: '800' }}
                                    />
                                    <Area type="monotone" name="Baseline" dataKey="baseline" stroke="#000" strokeWidth={3} strokeDasharray="4 4" fill="transparent" />
                                    <Area type="step" name="Scenario" dataKey="scenario" stroke="#000" strokeWidth={4} fill="#00E5FF" fillOpacity={0.5} activeDot={{ r: 8, fill: '#000', stroke: '#00E5FF', strokeWidth: 4 }} />
                                </AreaChart>
                            </ResponsiveContainer>
                        )}
                    </div>
                </div>
            </div>
        </div>
    );
}
