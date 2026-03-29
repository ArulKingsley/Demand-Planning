import { useState } from "react";
import { apiClient } from "../api/client";

export function AIChatPanel(): JSX.Element {
  const [messages, setMessages] = useState<Array<{ role: "user" | "assistant"; content: string }>>([
    { role: "assistant", content: "Hi - I'm your demand planning assistant. Ask me anything about your sales forecast, stock risks, or product performance." }
  ]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [activeIntent, setActiveIntent] = useState<string>("");

  async function sendMessage(e: React.FormEvent) {
    e.preventDefault();
    if (!input.trim() || loading) return;

    const userMsg = input.trim();
    setMessages(prev => [...prev, { role: "user", content: userMsg }]);
    setInput("");
    setLoading(true);

    try {
      const history = messages.slice(-5);
      const resp = await apiClient.agentChat(userMsg, undefined, undefined, history, activeIntent);
      if (resp.resolved_intent) {
        setActiveIntent(resp.resolved_intent);
      }
      setMessages(prev => [...prev, { role: "assistant", content: resp.answer }]);
    } catch (err) {
      setMessages(prev => [...prev, {
        role: "assistant",
        content: "ERROR: NEURAL OVERLOAD." + (err instanceof Error ? err.message : String(err))
      }]);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="h-full flex flex-col gap-6">
      <div className="border-b-4 border-black pb-6">
        <h2 className="text-4xl md:text-5xl font-black uppercase tracking-tight text-black leading-none mb-2">
          AI Copilot
        </h2>
        <p className="text-black/60 font-bold uppercase tracking-widest text-xs">Autonomous Zero-Shot Reasoning Agent</p>
      </div>

      <div className="flex-1 flex flex-col border-4 border-black bg-[#f8fafc] shadow-[8px_8px_0px_0px_rgba(0,0,0,1)] overflow-hidden">
        <div className="flex-1 overflow-y-auto p-6 space-y-6">
          {messages.map((m, i) => (
            <div key={i} className={`flex ${m.role === 'user' ? 'justify-end' : 'justify-start'}`}>
              <div className={`max-w-[85%] border-4 border-black p-4 font-bold text-lg leading-relaxed shadow-[4px_4px_0px_0px_rgba(0,0,0,1)] ${m.role === 'user'
                ? 'bg-[#FFC900] text-black'
                : 'bg-white text-black'
                }`}>
                {m.content.split('\n').map((line, j) => (
                  <span key={j}>{line}<br /></span>
                ))}
              </div>
            </div>
          ))}
          {loading && (
            <div className="flex justify-start">
              <div className="bg-white border-4 border-black p-4 text-black shadow-[4px_4px_0px_0px_rgba(0,0,0,1)] flex items-center gap-3">
                <div className="w-4 h-4 rounded-full bg-black animate-ping" />
                <span className="font-black uppercase tracking-widest text-sm">PROCESSING...</span>
              </div>
            </div>
          )}
        </div>

        <div className="p-6 border-t-4 border-black bg-white">
          <form onSubmit={sendMessage} className="relative flex items-center gap-4">
            <input
              value={input}
              onChange={e => setInput(e.target.value)}
              placeholder="Give directive..."
              className="brutalist-input flex-1 !text-xl"
              disabled={loading}
            />
            <button
              type="submit"
              disabled={!input.trim() || loading}
              className="bg-black text-[#FFC900] brutalist-button !px-8 hover:bg-[#FFC900] hover:text-black hover:shadow-[4px_4px_0px_0px_rgba(0,0,0,1)]"
            >
              EXECUTE
            </button>
          </form>
        </div>
      </div>
    </div>
  );
}
