import { useState, useMemo } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { ForecastView } from "./components/ForecastView";
import { InventoryAlerts } from "./components/InventoryAlerts";
import { DriverExplorer } from "./components/DriverExplorer";
import { ColdStartTab } from "./components/ColdStartTab";
import { AIChatPanel } from "./components/AIChatPanel";
import { CustomCursor } from "./components/CustomCursor";
import { ExecutiveDashboard } from "./components/ExecutiveDashboard";

type TabKey = "dashboard" | "forecast" | "inventory" | "drivers" | "coldstart" | "chat";

const TABS: { key: TabKey; label: string }[] = [
  { key: "dashboard", label: "COMMAND CENTER" },
  { key: "forecast", label: "FORECAST" },
  { key: "inventory", label: "ALERTS" },
  { key: "drivers", label: "DRIVERS" },
  { key: "coldstart", label: "COLD START" },
  { key: "chat", label: "COPILOT" },
];

export default function App(): JSX.Element {
  const [activeTab, setActiveTab] = useState<TabKey>("dashboard");

  const Content = useMemo(() => {
    switch (activeTab) {
      case "dashboard": return <ExecutiveDashboard />;
      case "forecast": return <ForecastView />;
      case "inventory": return <InventoryAlerts />;
      case "drivers": return <DriverExplorer />;
      case "coldstart": return <ColdStartTab />;
      case "chat": return <AIChatPanel />;
    }
  }, [activeTab]);


  return (
    <>
      <CustomCursor />
      <div className="bg-noise" />

      <div className="min-h-screen relative flex flex-col pt-6 px-6 pb-0 overflow-y-auto w-full">

        {/* Top Navbar */}
        <header className="relative z-20 flex flex-wrap justify-between items-center gap-6 mb-12">
          {/* Logo */}
          <div className="flex items-center gap-4 border-4 border-black px-4 py-2 bg-white rounded-full shadow-[4px_4px_0px_0px_rgba(0,0,0,1)]">
            <svg viewBox="0 0 100 100" className="w-8 h-8 fill-black">
              <path d="M20,20 L40,50 L20,80 L35,80 L50,58 L65,80 L80,80 L60,50 L80,20 L65,20 L50,42 L35,20 Z" />
            </svg>
            <span className="font-black text-2xl uppercase tracking-tighter">NEXUS</span>
          </div>

          {/* Pill Navigation */}
          <nav className="flex flex-wrap gap-3">
            {TABS.map((tab) => {
              const isActive = activeTab === tab.key;
              return (
                <button
                  key={tab.key}
                  onClick={() => setActiveTab(tab.key)}
                  className={`brutalist-button text-base px-8 py-3 ${isActive ? "bg-black text-[#FFC900] shadow-none translate-y-1 translate-x-1" : "bg-white border-4 shadow-[4px_4px_0px_0px_rgba(0,0,0,1)] hover:translate-y-0.5 hover:translate-x-0.5 hover:shadow-[2px_2px_0px_0px_rgba(0,0,0,1)]"}`}
                >
                  {tab.label}
                </button>
              );
            })}
          </nav>
        </header>

        {/* Background Giant Text - Fixed layout to prevent collision */}
        <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-full text-center z-0 pointer-events-none opacity-20">
          <h1 className="text-[12rem] xl:text-[20rem] font-black text-black leading-none tracking-tighter mix-blend-overlay">
            DEMAND
          </h1>
          <h1 className="text-[10rem] xl:text-[16rem] font-script text-black leading-none" style={{ marginTop: "-8rem" }}>
            nexus
          </h1>
        </div>

        {/* Floating Brutalist Main Panel */}
        <div className="flex-1 relative z-10 flex items-center justify-center pb-12 w-full max-w-7xl mx-auto">
          <motion.main
            initial={{ opacity: 0, y: 50 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5, ease: "easeOut" }}
            className="w-full h-[75vh] min-h-[600px] brutalist-card bg-white overflow-hidden flex flex-col relative"
          >
            {/* Corner tech details */}
            <div className="absolute top-0 left-0 w-8 h-8 border-b-4 border-r-4 border-black z-20 bg-[#FFC900]" />
            <div className="absolute bottom-0 right-0 w-8 h-8 border-t-4 border-l-4 border-black z-20 bg-[#FFC900]" />

            <AnimatePresence mode="wait">
              <motion.div
                key={activeTab}
                initial={{ opacity: 0, x: -20 }}
                animate={{ opacity: 1, x: 0 }}
                exit={{ opacity: 0, x: 20 }}
                transition={{ duration: 0.2 }}
                className="w-full h-full p-8 md:p-12 overflow-y-auto"
              >
                {Content}
              </motion.div>
            </AnimatePresence>
          </motion.main>
        </div>
      </div>
    </>
  );
}
