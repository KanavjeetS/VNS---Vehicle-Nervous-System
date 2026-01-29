"use client";
import React, { useState, useEffect } from 'react';
import DigitalTwinCanvas from '@/components/DigitalTwinCanvas';
import { useVehicleStore } from '@/store/useVehicleStore';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts';
import { AlertCircle, CheckCircle, Activity, MessageSquare } from 'lucide-react';

// Mock Data for Charts
const data = [
  { name: '10:00', rul: 100, temp: 85 },
  { name: '10:05', rul: 99, temp: 87 },
  { name: '10:10', rul: 98, temp: 88 },
  { name: '10:15', rul: 98, temp: 92 },
  { name: '10:20', rul: 97, temp: 90 },
];

export default function Home() {
  const { engineRUL, brakesHealth, batteryVoltage, tirePressure, engineTemp } = useVehicleStore();
  const [messages, setMessages] = useState<{ role: 'user' | 'bot', content: string }[]>([
    { role: 'bot', content: "Hello! I am your AI Mechanic. Ask me about your car's health." }
  ]);
  const [input, setInput] = useState("");

  const sendMessage = async () => {
    if (!input) return;
    const userMsg = input;
    setMessages(prev => [...prev, { role: 'user', content: userMsg }]);
    setInput("");

    // Simulate AI Response (In real implementation, call /api/diagnostic)
    setTimeout(() => {
      let response = "I'm analyzing the sensor data...";
      if (userMsg.toLowerCase().includes("engine")) {
        response = `The engine is operating at ${engineTemp}°C. Predicted RUL is ${engineRUL} cycles. No immediate maintenance required.`;
      } else if (userMsg.toLowerCase().includes("tire")) {
        response = `Tire pressures are ${tirePressure.join(', ')} PSI. Front Left seems slightly low.`;
      } else {
        response = "All systems appear nominal based on current telemetry.";
      }
      setMessages(prev => [...prev, { role: 'bot', content: response }]);
    }, 1000);
  };

  return (
    <main className="flex min-h-screen flex-col bg-slate-900 text-white p-6 gap-6">

      {/* Header */}
      <header className="flex justify-between items-center border-b border-slate-700 pb-4">
        <h1 className="text-3xl font-bold bg-gradient-to-r from-blue-400 to-purple-500 bg-clip-text text-transparent">
          Kanav Jeet Singh
        </h1>
        <div className="flex gap-4">
          <div className={`flex items-center gap-2 px-3 py-1 rounded-full ${engineRUL > 50 ? 'bg-green-900/50 text-green-400' : 'bg-red-900/50 text-red-400'}`}>
            {engineRUL > 50 ? <CheckCircle size={16} /> : <AlertCircle size={16} />}
            <span className="text-sm font-medium">System Status: {engineRUL > 50 ? "Healthy" : "Attention"}</span>
          </div>
        </div>
      </header>

      {/* Main Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 h-full flex-grow">

        {/* Left Column: 3D Twin (Takes up 2/3 space) */}
        <div className="lg:col-span-2 flex flex-col gap-6">
          <div className="flex-grow bg-slate-800 rounded-xl overflow-hidden border border-slate-700 shadow-2xl relative min-h-[500px]">
            <DigitalTwinCanvas />

            {/* Overlay Metrics */}
            <div className="absolute bottom-4 left-4 bg-black/60 backdrop-blur-md p-4 rounded-lg border border-slate-600 space-y-2">
              <div className="flex justify-between w-48 text-sm">
                <span className="text-gray-400">Engine RUL</span>
                <span className="font-mono text-blue-400">{engineRUL} cycles</span>
              </div>
              <div className="flex justify-between w-48 text-sm">
                <span className="text-gray-400">Brake Wear</span>
                <span className="font-mono text-purple-400">{(brakesHealth * 100).toFixed(1)}%</span>
              </div>
              <div className="flex justify-between w-48 text-sm">
                <span className="text-gray-400">Battery</span>
                <span className="font-mono text-green-400">{batteryVoltage}V</span>
              </div>
            </div>
          </div>

          {/* Real-time Charts */}
          <div className="grid grid-cols-2 gap-4 h-48">
            <div className="bg-slate-800 p-4 rounded-xl border border-slate-700">
              <h3 className="text-sm font-semibold text-gray-400 mb-2">Engine Temp History</h3>
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={data}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#333" />
                  <XAxis dataKey="name" stroke="#666" fontSize={10} />
                  <YAxis stroke="#666" fontSize={10} />
                  <Tooltip contentStyle={{ backgroundColor: '#1f2937', border: 'none' }} />
                  <Line type="monotone" dataKey="temp" stroke="#8884d8" strokeWidth={2} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
            <div className="bg-slate-800 p-4 rounded-xl border border-slate-700">
              <h3 className="text-sm font-semibold text-gray-400 mb-2">RUL Degradation</h3>
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={data}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#333" />
                  <XAxis dataKey="name" stroke="#666" fontSize={10} />
                  <YAxis stroke="#666" fontSize={10} />
                  <Tooltip contentStyle={{ backgroundColor: '#1f2937', border: 'none' }} />
                  <Line type="monotone" dataKey="rul" stroke="#82ca9d" strokeWidth={2} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>

        {/* Right Column: AI Mechanic & Stats */}
        <div className="flex flex-col gap-6">

          {/* Mechanic AI Chat */}
          <div className="bg-slate-800 rounded-xl border border-slate-700 flex flex-col h-[500px]">
            <div className="p-4 border-b border-slate-700 bg-slate-900/50 rounded-t-xl flex items-center gap-2">
              <MessageSquare size={18} className="text-blue-400" />
              <h2 className="font-bold">Mechanic AI</h2>
            </div>

            <div className="flex-grow p-4 overflow-y-auto space-y-4">
              {messages.map((m, i) => (
                <div key={i} className={`flex ${m.role === 'user' ? 'justify-end' : 'justify-start'}`}>
                  <div className={`max-w-[80%] p-3 rounded-lg text-sm ${m.role === 'user' ? 'bg-blue-600 text-white' : 'bg-slate-700 text-gray-200'}`}>
                    {m.content}
                  </div>
                </div>
              ))}
            </div>

            <div className="p-4 border-t border-slate-700">
              <div className="flex gap-2">
                <input
                  type="text"
                  className="flex-grow bg-slate-900 border border-slate-600 rounded px-3 py-2 text-sm focus:outline-none focus:border-blue-500"
                  placeholder="Ask about diagnostics..."
                  value={input}
                  onChange={(e) => setInput(e.target.value)}
                  onKeyDown={(e) => e.key === 'Enter' && sendMessage()}
                />
                <button
                  onClick={sendMessage}
                  className="bg-blue-600 hover:bg-blue-500 px-4 py-2 rounded text-sm font-bold transition-colors"
                >
                  Send
                </button>
              </div>
            </div>
          </div>

          {/* Subsystem Health Cards */}
          <div className="grid grid-cols-1 gap-4">
            <div className="bg-slate-800 p-4 rounded-xl border border-slate-700 flex justify-between items-center">
              <div className="flex items-center gap-3">
                <div className="w-10 h-10 rounded-full bg-blue-900/50 flex items-center justify-center text-blue-400">
                  <Activity size={20} />
                </div>
                <div>
                  <h4 className="font-bold text-sm">Engine</h4>
                  <p className="text-xs text-green-400">Optimal (92%)</p>
                </div>
              </div>
              <span className="text-2xl font-mono">92</span>
            </div>

            <div className="bg-slate-800 p-4 rounded-xl border border-slate-700 flex justify-between items-center">
              <div className="flex items-center gap-3">
                <div className="w-10 h-10 rounded-full bg-purple-900/50 flex items-center justify-center text-purple-400">
                  <Activity size={20} />
                </div>
                <div>
                  <h4 className="font-bold text-sm">Brakes</h4>
                  <p className="text-xs text-yellow-400">Check Pads (45%)</p>
                </div>
              </div>
              <span className="text-2xl font-mono">45</span>
            </div>
          </div>

        </div>

      </div>
    </main>
  );
}
