import { useState, useEffect, useRef, useCallback } from 'react';

/**
 * PitWall AI — Main Dashboard Application
 *
 * Real-time race strategy intelligence dashboard that connects to the
 * FastAPI backend via WebSocket and displays:
 * - Energy State (SOC gauge with animated depletion/charging)
 * - Overtake Probability (radial gauge)
 * - HMM Belief State (bar chart of opponent state inference)
 * - AI Recommendation Feed (scrolling action log)
 * - Race Timeline (lap-by-lap dots with action indicators)
 * - AI vs Driver Scoreboard
 * - Mode Toggle (F1 / Fleet)
 */

// Types matching backend WebSocket payload
interface LapUpdate {
  type: string;
  lap: number;
  total_laps: number;
  ego_soc: number;
  opponent_soc: number;
  action: string;
  action_emoji: string;
  ai_recommendation: string;
  gap: number;
  overtake_probability: number;
  overtake_occurred: boolean;
  got_overtaken: boolean;
  ego_derated: boolean;
  ego_lap_time: number;
  opponent_lap_time: number;
  belief_state: {
    p_high: number;
    p_medium: number;
    p_low_harvest: number;
    p_low_derate: number;
    most_likely: string;
    confidence: number;
    counter_harvest_trap_risk: number;
  };
  reward: number;
  opponent_true_state: string;
  ego_position: number;
  tyre_condition: number;
  can_override: boolean;
  mode: string;
}

function App() {
  const [connected, setConnected] = useState(false);
  const [mode, setMode] = useState<'f1' | 'fleet'>('f1');
  const [raceRunning, setRaceRunning] = useState(false);
  const [currentLap, setCurrentLap] = useState<LapUpdate | null>(null);
  const [lapHistory, setLapHistory] = useState<LapUpdate[]>([]);
  const [aiScore, setAiScore] = useState(0);
  const [driverScore, setDriverScore] = useState(0);
  const wsRef = useRef<WebSocket | null>(null);

  // WebSocket connection
  useEffect(() => {
    const ws = new WebSocket('ws://localhost:8000/ws/dashboard');

    ws.onopen = () => {
      setConnected(true);
    };

    ws.onmessage = (event) => {
      const data = JSON.parse(event.data);

      if (data.type === 'lap_update') {
        setCurrentLap(data);
        setLapHistory((prev) => [...prev, data]);
        setRaceRunning(true);

        // Score: AI gets point if its action would have been better
        if (data.reward > 0) setAiScore((s) => s + 1);
      } else if (data.type === 'race_complete') {
        setRaceRunning(false);
      } else if (data.type === 'mode_change') {
        setMode(data.mode);
      }
    };

    ws.onclose = () => setConnected(false);
    wsRef.current = ws;
    return () => ws.close();
  }, []);

  const startRace = useCallback(() => {
    fetch('http://localhost:8000/api/v1/race/start?laps=30&speed=2', { method: 'POST' });
    setLapHistory([]);
    setAiScore(0);
    setDriverScore(0);
  }, []);

  const stopRace = useCallback(() => {
    fetch('http://localhost:8000/api/v1/race/stop', { method: 'POST' });
  }, []);

  const toggleMode = useCallback(() => {
    const newMode = mode === 'f1' ? 'fleet' : 'f1';
    fetch(`http://localhost:8000/api/v1/mode/${newMode}`, { method: 'POST' });
    setMode(newMode);
  }, [mode]);

  const actionColor: Record<string, string> = {
    DEPLOY: 'text-green-400',
    HARVEST: 'text-red-400',
    HOLD: 'text-yellow-400',
    OVERRIDE: 'text-white',
  };

  const socColor = (soc: number) =>
    soc > 60 ? 'bg-green-500' : soc > 30 ? 'bg-yellow-500' : 'bg-red-500';

  return (
    <div className="min-h-screen bg-gray-950 text-white font-sans">
      {/* Header */}
      <header className="border-b border-gray-800 px-6 py-3 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 bg-red-600 rounded-lg flex items-center justify-center font-bold text-sm">
            PW
          </div>
          <div>
            <h1 className="text-lg font-bold tracking-tight">PitWall AI</h1>
            <p className="text-xs text-gray-400">
              {mode === 'f1' ? 'F1 Energy Strategy Engine' : 'Fleet Energy Dispatch'}
            </p>
          </div>
        </div>

        <div className="flex items-center gap-4">
          {/* Mode Toggle */}
          <button
            onClick={toggleMode}
            className="px-3 py-1.5 rounded-md text-xs font-medium border border-gray-700 hover:border-gray-500 transition-colors"
          >
            {mode === 'f1' ? '⚡ F1 Mode' : '🔋 Fleet Mode'}
          </button>

          {/* Race Controls */}
          {!raceRunning ? (
            <button
              onClick={startRace}
              className="px-4 py-1.5 bg-green-600 hover:bg-green-500 rounded-md text-xs font-bold"
            >
              START RACE
            </button>
          ) : (
            <button
              onClick={stopRace}
              className="px-4 py-1.5 bg-red-600 hover:bg-red-500 rounded-md text-xs font-bold"
            >
              STOP
            </button>
          )}

          {/* Connection Status */}
          <div className="flex items-center gap-2">
            <div className={`w-2 h-2 rounded-full ${connected ? 'bg-green-500' : 'bg-red-500'}`} />
            <span className="text-xs text-gray-400">{connected ? 'Live' : 'Offline'}</span>
          </div>

          {/* Lap Counter */}
          {currentLap && (
            <div className="bg-gray-800 px-3 py-1 rounded text-sm font-mono">
              LAP {currentLap.lap}/{currentLap.total_laps}
            </div>
          )}
        </div>
      </header>

      {/* Main Grid */}
      <main className="p-4 grid grid-cols-12 gap-4">
        {/* LEFT COLUMN: Energy + Overtake */}
        <div className="col-span-3 space-y-4">
          {/* Energy Gauge */}
          <div className="bg-gray-900 rounded-lg border border-gray-800 p-4">
            <h3 className="text-xs text-gray-400 uppercase tracking-wide mb-3">
              {mode === 'f1' ? 'Battery SOC' : 'Fleet Energy Level'}
            </h3>
            <div className="text-center mb-3">
              <span className={`text-4xl font-bold font-mono ${
                currentLap ? (currentLap.ego_soc > 60 ? 'text-green-400' :
                currentLap.ego_soc > 30 ? 'text-yellow-400' : 'text-red-400') : 'text-gray-500'
              }`}>
                {currentLap ? `${currentLap.ego_soc.toFixed(0)}%` : '--'}
              </span>
            </div>
            {/* SOC Bar */}
            <div className="w-full bg-gray-800 rounded-full h-4 overflow-hidden">
              <div
                className={`h-full rounded-full transition-all duration-700 ${
                  currentLap ? socColor(currentLap.ego_soc) : 'bg-gray-700'
                }`}
                style={{ width: `${currentLap?.ego_soc ?? 0}%` }}
              />
            </div>
            {/* Opponent SOC */}
            <div className="mt-3 flex justify-between text-xs text-gray-500">
              <span>Opponent: {currentLap?.opponent_soc.toFixed(0) ?? '--'}%</span>
              <span>{currentLap?.ego_derated ? '⚠️ DERATED' : ''}</span>
            </div>
          </div>

          {/* Overtake Probability */}
          <div className="bg-gray-900 rounded-lg border border-gray-800 p-4 text-center">
            <h3 className="text-xs text-gray-400 uppercase tracking-wide mb-2">
              {mode === 'f1' ? 'Overtake Probability' : 'Dispatch Opportunity'}
            </h3>
            <div className={`text-5xl font-bold font-mono ${
              currentLap ? (currentLap.overtake_probability > 65 ? 'text-green-400' :
              currentLap.overtake_probability > 35 ? 'text-yellow-400' : 'text-red-400') : 'text-gray-600'
            }`}>
              {currentLap ? `${currentLap.overtake_probability.toFixed(0)}%` : '--'}
            </div>
            <div className="mt-2 text-sm font-medium">
              {currentLap && currentLap.overtake_probability > 65 && (
                <span className="text-green-400 animate-pulse">ATTACK NOW</span>
              )}
              {currentLap && currentLap.overtake_probability <= 65 && currentLap.overtake_probability > 35 && (
                <span className="text-yellow-400">PREPARE</span>
              )}
              {currentLap && currentLap.overtake_probability <= 35 && (
                <span className="text-gray-500">HOLD</span>
              )}
            </div>
            {currentLap?.can_override && (
              <div className="mt-2 px-2 py-1 bg-blue-500/20 border border-blue-500/40 rounded text-xs text-blue-300">
                🚀 Override Mode Available
              </div>
            )}
          </div>

          {/* Gap Display */}
          <div className="bg-gray-900 rounded-lg border border-gray-800 p-4">
            <h3 className="text-xs text-gray-400 uppercase tracking-wide mb-2">Gap to Leader</h3>
            <div className="text-2xl font-bold font-mono text-center">
              {currentLap ? `${currentLap.gap > 0 ? '+' : ''}${currentLap.gap.toFixed(2)}s` : '--'}
            </div>
            <div className="text-center text-xs text-gray-500 mt-1">
              Position: P{currentLap?.ego_position ?? '-'}
            </div>
          </div>
        </div>

        {/* CENTER COLUMN: Action + HMM + Timeline */}
        <div className="col-span-6 space-y-4">
          {/* Current Action (BIG) */}
          <div className="bg-gray-900 rounded-lg border border-gray-800 p-6 text-center">
            <h3 className="text-xs text-gray-400 uppercase tracking-wide mb-2">AI Recommendation</h3>
            <div className={`text-5xl font-black ${
              currentLap ? actionColor[currentLap.action] ?? 'text-white' : 'text-gray-600'
            }`}>
              {currentLap?.action_emoji ?? '⏸️'} {currentLap?.action ?? 'WAITING'}
            </div>
            {currentLap?.action === 'OVERRIDE' && (
              <div className="mt-2 text-sm text-blue-300 animate-pulse font-bold">
                350kW BOOST ACTIVE — MAXIMUM POWER
              </div>
            )}
          </div>

          {/* HMM Belief State */}
          <div className="bg-gray-900 rounded-lg border border-gray-800 p-4">
            <h3 className="text-xs text-gray-400 uppercase tracking-wide mb-3">
              Opponent State Inference (HMM)
            </h3>
            <div className="space-y-2">
              {[
                { key: 'p_high', label: 'HIGH (80-100%)', color: 'bg-green-500' },
                { key: 'p_medium', label: 'MEDIUM (40-80%)', color: 'bg-blue-500' },
                { key: 'p_low_harvest', label: 'LOW HARVEST', color: 'bg-yellow-500' },
                { key: 'p_low_derate', label: 'LOW DERATE', color: 'bg-red-500' },
              ].map(({ key, label, color }) => {
                const val = currentLap?.belief_state?.[key as keyof typeof currentLap.belief_state] as number ?? 0;
                return (
                  <div key={key} className="flex items-center gap-3">
                    <span className="text-xs w-28 text-gray-400">{label}</span>
                    <div className="flex-1 bg-gray-800 rounded-full h-3 overflow-hidden">
                      <div
                        className={`h-full rounded-full transition-all duration-500 ${color}`}
                        style={{ width: `${val * 100}%` }}
                      />
                    </div>
                    <span className="text-xs font-mono w-10 text-right">
                      {(val * 100).toFixed(0)}%
                    </span>
                  </div>
                );
              })}
            </div>
            {/* Counter-Harvest Trap Warning */}
            {currentLap?.belief_state?.counter_harvest_trap_risk > 0.3 && (
              <div className="mt-3 px-3 py-2 bg-orange-500/20 border border-orange-500/40 rounded text-xs text-orange-300">
                ⚠️ Counter-Harvest Trap Detected — Opponent may be faking low energy!
              </div>
            )}
          </div>

          {/* Race Timeline */}
          <div className="bg-gray-900 rounded-lg border border-gray-800 p-4">
            <h3 className="text-xs text-gray-400 uppercase tracking-wide mb-3">Race Timeline</h3>
            <div className="flex gap-1 overflow-x-auto pb-2">
              {lapHistory.map((lap, i) => (
                <div key={i} className="flex flex-col items-center min-w-[24px]">
                  <div className={`w-5 h-5 rounded-full border-2 flex items-center justify-center text-[8px] ${
                    lap.overtake_occurred ? 'border-green-400 bg-green-400/20' :
                    lap.ego_derated ? 'border-red-400 bg-red-400/20' :
                    'border-gray-600 bg-gray-800'
                  }`}>
                    {lap.action_emoji}
                  </div>
                  <span className="text-[9px] text-gray-600 mt-0.5">{lap.lap}</span>
                </div>
              ))}
            </div>
          </div>
        </div>

        {/* RIGHT COLUMN: Feed + Score + Info */}
        <div className="col-span-3 space-y-4">
          {/* AI vs Driver Score */}
          <div className="bg-gray-900 rounded-lg border border-gray-800 p-4">
            <h3 className="text-xs text-gray-400 uppercase tracking-wide mb-2">AI vs Driver</h3>
            <div className="flex justify-between items-center">
              <div className="text-center">
                <div className="text-2xl font-bold text-green-400">{aiScore}</div>
                <div className="text-xs text-gray-500">AI Correct</div>
              </div>
              <div className="text-gray-600 text-lg">vs</div>
              <div className="text-center">
                <div className="text-2xl font-bold text-blue-400">{driverScore}</div>
                <div className="text-xs text-gray-500">Driver Wins</div>
              </div>
            </div>
          </div>

          {/* Recommendation Feed */}
          <div className="bg-gray-900 rounded-lg border border-gray-800 p-4 max-h-80 overflow-y-auto">
            <h3 className="text-xs text-gray-400 uppercase tracking-wide mb-3">Action Log</h3>
            <div className="space-y-2">
              {[...lapHistory].reverse().slice(0, 12).map((lap, i) => (
                <div
                  key={i}
                  className={`flex items-center justify-between px-2 py-1.5 rounded text-xs ${
                    lap.overtake_occurred ? 'bg-green-500/10 border border-green-500/30' :
                    lap.ego_derated ? 'bg-red-500/10 border border-red-500/30' :
                    'bg-gray-800/50'
                  }`}
                >
                  <div className="flex items-center gap-2">
                    <span className="text-gray-500">L{lap.lap}</span>
                    <span className={actionColor[lap.action] ?? ''}>
                      {lap.action_emoji} {lap.action}
                    </span>
                  </div>
                  <span className="font-mono text-gray-400">
                    {lap.ego_soc.toFixed(0)}%
                  </span>
                </div>
              ))}
              {lapHistory.length === 0 && (
                <p className="text-gray-600 text-center py-4">
                  Start a race to see AI decisions
                </p>
              )}
            </div>
          </div>

          {/* Tyre + Extra Info */}
          <div className="bg-gray-900 rounded-lg border border-gray-800 p-4">
            <h3 className="text-xs text-gray-400 uppercase tracking-wide mb-2">
              {mode === 'f1' ? 'Tyre Condition' : 'Vehicle Health'}
            </h3>
            <div className="flex items-center gap-2">
              <div className="flex-1 bg-gray-800 rounded-full h-2">
                <div
                  className="h-full rounded-full bg-purple-500 transition-all"
                  style={{ width: `${currentLap?.tyre_condition ?? 100}%` }}
                />
              </div>
              <span className="text-xs font-mono">{currentLap?.tyre_condition.toFixed(0) ?? '--'}%</span>
            </div>
            <div className="mt-3 text-xs text-gray-500">
              <p>Reward this lap: <span className="text-white font-mono">{currentLap?.reward.toFixed(1) ?? '--'}</span></p>
              <p>Opponent: <span className="text-white">{currentLap?.opponent_true_state ?? '--'}</span></p>
            </div>
          </div>
        </div>
      </main>

      {/* Footer */}
      <footer className="border-t border-gray-800 px-6 py-2 flex items-center justify-between text-xs text-gray-500">
        <span>PitWall AI — TrackShift Innovation Challenge 2026</span>
        <span>Mphasis × TGR Haas F1 × Plaksha University</span>
      </footer>
    </div>
  );
}

export default App;
