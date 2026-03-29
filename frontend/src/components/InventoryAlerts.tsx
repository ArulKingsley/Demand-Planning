import { useEffect, useMemo, useState } from "react";
import { apiClient, InventoryAlert } from "../api/client";
import { formatItemName, formatStoreName } from "../utils/formatters";

export function InventoryAlerts(): JSX.Element {
  const [alerts, setAlerts] = useState<InventoryAlert[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function loadAlerts(): Promise<void> {
    setLoading(true);
    setError(null);
    try {
      const response = await apiClient.inventoryAlerts();
      setAlerts(response.alerts);
    } catch (err) {
      setAlerts([]);
      setError(err instanceof Error ? err.message : "Could not load alerts.");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void loadAlerts();
  }, []);

  const sorted = useMemo(
    () => [...alerts].sort((a, b) => b.severity - a.severity),
    [alerts],
  );

  return (
    <div className="h-full flex flex-col gap-6">
      <div className="flex flex-col md:flex-row gap-4 justify-between items-start md:items-end border-b-4 border-black pb-6">
        <div className="space-y-2">
          <h2 className="text-4xl md:text-5xl font-black uppercase tracking-tight text-black leading-none">
            Inventory alerts
          </h2>
          <p className="text-black/60 font-bold uppercase tracking-widest text-xs">Stock vs expected demand · reorder hints</p>
        </div>
        <button
          onClick={loadAlerts}
          disabled={loading}
          className="bg-black text-[#FFC900] brutalist-button hover:bg-[#FFC900] hover:text-black"
        >
          {loading ? "SCANNING..." : "REFRESH RADAR"}
        </button>
      </div>

      {error && (
        <div className="bg-red-500 border-4 border-black text-white p-4 font-bold flex flex-wrap items-center gap-4">
          <span>{error}</span>
          <button type="button" onClick={() => void loadAlerts()} className="bg-white text-black px-4 py-2 border-2 border-black font-black uppercase text-sm">
            Retry
          </button>
        </div>
      )}

      <div className="flex-1 w-full overflow-hidden p-2">
        <div className="w-full h-full overflow-y-auto border-4 border-black bg-white shadow-[8px_8px_0px_0px_rgba(0,0,0,1)]">
          <table className="w-full text-left border-collapse">
            <thead className="sticky top-0 bg-[#FFC900] border-b-4 border-black z-10 text-black font-black uppercase text-sm">
              <tr>
                <th className="p-4 border-r-4 border-black whitespace-nowrap">Item Code</th>
                <th className="p-4 border-r-4 border-black whitespace-nowrap">Facility</th>
                <th className="p-4 text-right border-r-4 border-black whitespace-nowrap">Actual</th>
                <th className="p-4 text-right border-r-4 border-black whitespace-nowrap">Safety Stock</th>
                <th className="p-4 text-right border-r-4 border-black whitespace-nowrap">ROP</th>
                <th className="p-4 text-right border-r-4 border-black whitespace-nowrap">Suggest Qty</th>
                <th className="p-4 text-center border-r-4 border-black whitespace-nowrap">Type</th>
                <th className="p-4 text-center whitespace-nowrap">Threat Level</th>
              </tr>
            </thead>
            <tbody className="divide-y-4 divide-black font-bold text-black bg-white">
              {sorted.length === 0 && !loading && !error && (
                <tr>
                  <td colSpan={8} className="text-center p-12 text-black/50 uppercase tracking-widest font-black">
                    No stock risks in this sample — run Refresh or change data.
                  </td>
                </tr>
              )}
              {sorted.map((row) => {
                const isCritical = row.severity > 0.8;
                return (
                  <tr key={`${row.item_id}-${row.store_id}`} className="hover:bg-gray-100 transition-colors">
                    <td className="p-4 border-r-4 border-black whitespace-nowrap">{formatItemName(row.item_id)}</td>
                    <td className="p-4 text-black/60 border-r-4 border-black">{formatStoreName(row.store_id)}</td>
                    <td className="p-4 text-right font-black border-r-4 border-black">{row.current_stock.toFixed(1)}</td>
                    <td className="p-4 text-right text-gray-500 border-r-4 border-black">{row.safety_stock?.toFixed(1) || "-"}</td>
                    <td className="p-4 text-right font-bold text-blue-600 border-r-4 border-black">{row.reorder_point?.toFixed(1) || "-"}</td>
                    <td className="p-4 text-right font-black text-green-600 border-r-4 border-black">{row.recommended_order_quantity > 0 ? `+${row.recommended_order_quantity}` : "-"}</td>
                    <td className="p-4 text-center border-r-4 border-black">
                      <span className={`px-4 py-1 text-xs font-black uppercase border-2 border-black inline-block ${row.risk_type === 'stockout' ? 'bg-red-500 text-white shadow-[2px_2px_0px_0px_rgba(0,0,0,1)]' :
                          row.risk_type === 'overstock' ? 'bg-orange-400 text-black shadow-[2px_2px_0px_0px_rgba(0,0,0,1)]' :
                            'bg-green-400 text-black shadow-[2px_2px_0px_0px_rgba(0,0,0,1)]'
                        }`}>
                        {row.risk_type}
                      </span>
                    </td>
                    <td className="p-4">
                      <div className="flex items-center justify-center gap-4">
                        <div className="w-full max-w-[100px] h-3 border-2 border-black bg-white hidden sm:block relative overflow-hidden">
                          <div className={`absolute top-0 left-0 h-full border-r-2 border-black ${isCritical ? 'bg-red-500' : 'bg-[#FFC900]'}`} style={{ width: `${row.severity * 100}%` }} />
                        </div>
                        <span className={`font-black text-lg ${isCritical ? 'text-red-500' : 'text-black'}`}>
                          {(row.severity * 100).toFixed(0)}%
                        </span>
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
