"""
PitWall AI — FastAPI Backend

Real-time server that orchestrates:
- Race simulation (HMM + DQN integrated)
- WebSocket streaming to React dashboard
- WebSocket streaming to ESP32 hardware controller
- Race replay at configurable speed
- Human vs AI decision comparison
"""

import asyncio
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger

from .services.race_simulator import RaceEnvironment, RaceConfig, EnergyAction
from .services.dqn_agent import RaceState
from .services.hmm_engine import ERSState


# ============ STATE ============

race_env: Optional[RaceEnvironment] = None
dashboard_clients: list[WebSocket] = []
hardware_clients: list[WebSocket] = []
race_task: Optional[asyncio.Task] = None
race_running: bool = False
race_speed: float = 1.0  # 1x = real-time (~3s/lap), 5x = fast
mode: str = "f1"  # "f1" or "fleet"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup/shutdown."""
    global race_env
    logger.info("Starting PitWall AI server...")
    race_env = RaceEnvironment(config=RaceConfig(total_laps=30), seed=42)
    race_env.reset()
    logger.info("Race environment initialized (30 laps, seed=42)")
    yield
    logger.info("Shutting down PitWall AI")


app = FastAPI(
    title="PitWall AI",
    version="0.1.0",
    description="Real-Time Energy & Overtake Intelligence Engine — TrackShift 2026",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============ REST ENDPOINTS ============


@app.get("/")
async def root():
    """Health check and system status."""
    return {
        "service": "PitWall AI",
        "version": "0.1.0",
        "status": "running",
        "mode": mode,
        "race_running": race_running,
        "race_speed": race_speed,
        "connected_dashboards": len(dashboard_clients),
        "connected_hardware": len(hardware_clients),
        "current_lap": race_env.ego.lap_number if race_env else 0,
    }


@app.post("/api/v1/race/start")
async def start_race(laps: int = 30, speed: float = 1.0, seed: int = 42):
    """Start a new race simulation that streams results in real-time."""
    global race_env, race_task, race_running, race_speed

    if race_running:
        return JSONResponse(status_code=409, content={"error": "Race already running. Stop first."})

    race_speed = speed
    race_env = RaceEnvironment(config=RaceConfig(total_laps=laps), seed=seed)
    race_env.reset(seed=seed)

    # Start the race loop in background
    race_running = True
    race_task = asyncio.create_task(_race_loop())

    return {"status": "started", "laps": laps, "speed": speed, "seed": seed}


@app.post("/api/v1/race/stop")
async def stop_race():
    """Stop the current race simulation."""
    global race_running, race_task

    race_running = False
    if race_task:
        race_task.cancel()
        race_task = None

    return {"status": "stopped", "laps_completed": race_env.ego.lap_number if race_env else 0}


@app.post("/api/v1/race/reset")
async def reset_race(seed: int = 42):
    """Reset race to initial state without starting."""
    global race_env, race_running
    race_running = False
    race_env = RaceEnvironment(config=RaceConfig(total_laps=30), seed=seed)
    race_env.reset(seed=seed)
    return {"status": "reset", "seed": seed}


@app.post("/api/v1/action/{action}")
async def manual_action(action: str):
    """Submit a manual human action (from button press or UI)."""
    action_map = {
        "DEPLOY": EnergyAction.DEPLOY,
        "HARVEST": EnergyAction.HARVEST,
        "HOLD": EnergyAction.HOLD,
        "OVERRIDE": EnergyAction.OVERRIDE,
    }

    if action.upper() not in action_map:
        return JSONResponse(status_code=400, content={"error": f"Invalid action: {action}"})

    # If race is running, the next lap will use this action
    # Otherwise just show what the AI would recommend
    if race_env:
        state = race_env._build_state()
        ai_action = race_env.agent.select_action(state)
        return {
            "human_action": action.upper(),
            "ai_recommendation": ai_action.label,
            "agree": action.upper() == ai_action.label,
        }

    return {"status": "no race active"}


@app.get("/api/v1/race/state")
async def get_race_state():
    """Get current race state snapshot."""
    if not race_env:
        return {"error": "No race initialized"}

    state = race_env._build_state()
    belief = race_env.hmm.belief

    return {
        "lap": race_env.ego.lap_number,
        "total_laps": race_env.config.total_laps,
        "ego_soc": round(race_env.ego.soc * 100, 1),
        "opponent_soc": round(race_env.opponent.soc * 100, 1),
        "gap": round(race_env.gap, 2),
        "ego_position": race_env.ego.position,
        "tyre_condition": round(race_env.ego.tyre_condition * 100, 1),
        "ego_derated": race_env.ego.is_derated,
        "can_override": race_env.gap < race_env.config.overtake_gap_threshold and race_env.gap > 0,
        "belief_state": belief.to_dict(),
        "overtake_probability": round(
            race_env.overtake_calc.calculate(
                max(0, race_env.gap), race_env.ego.soc,
                race_env.opponent.soc * 0.8, race_env.ego.tyre_condition,
                is_overtake_zone=False,
                can_override=race_env.gap < 1.0 and race_env.gap > 0,
            ) * 100, 1
        ),
        "race_running": race_running,
        "mode": mode,
    }


@app.get("/api/v1/race/history")
async def get_race_history():
    """Get full race history (all completed laps)."""
    if not race_env:
        return {"laps": []}
    return {"laps": race_env.to_replay_data()}


@app.get("/api/v1/race/summary")
async def get_race_summary():
    """Get race summary statistics."""
    if not race_env or not race_env.lap_results:
        return {"error": "No race data"}
    return race_env.get_summary()


@app.post("/api/v1/mode/{new_mode}")
async def set_mode(new_mode: str):
    """Switch between F1 and Fleet mode."""
    global mode
    if new_mode not in ("f1", "fleet"):
        return JSONResponse(status_code=400, content={"error": "Mode must be 'f1' or 'fleet'"})
    mode = new_mode
    await _broadcast_all({"type": "mode_change", "mode": mode})
    return {"mode": mode}


@app.get("/api/v1/overtake/probability")
async def get_overtake_probability(
    gap: float = 1.0,
    own_soc: float = 0.7,
    opp_soc: float = 0.5,
    tyre: float = 0.8,
    zone: bool = False,
    override: bool = False,
):
    """Calculate overtake probability for given parameters (interactive tool)."""
    if not race_env:
        return {"error": "No race initialized"}

    prob = race_env.overtake_calc.calculate(
        gap, own_soc, opp_soc, tyre, is_overtake_zone=zone, can_override=override
    )
    return {
        "probability": round(prob * 100, 1),
        "classification": race_env.overtake_calc.classify(prob),
        "inputs": {"gap": gap, "own_soc": own_soc, "opp_soc": opp_soc, "tyre": tyre, "zone": zone, "override": override},
    }


# ============ WEBSOCKET ENDPOINTS ============


@app.websocket("/ws/dashboard")
async def ws_dashboard(ws: WebSocket):
    """WebSocket for React dashboard — receives all race updates."""
    await ws.accept()
    dashboard_clients.append(ws)
    logger.info(f"Dashboard connected ({len(dashboard_clients)} total)")

    try:
        while True:
            data = await ws.receive_text()
            # Dashboard can send commands
            if data == "start":
                await start_race()
            elif data == "stop":
                await stop_race()
            elif data.startswith("speed:"):
                global race_speed
                race_speed = float(data.split(":")[1])
            elif data.startswith("mode:"):
                await set_mode(data.split(":")[1])
    except WebSocketDisconnect:
        dashboard_clients.remove(ws)
        logger.info(f"Dashboard disconnected ({len(dashboard_clients)} total)")


@app.websocket("/ws/hardware")
async def ws_hardware(ws: WebSocket):
    """WebSocket for ESP32 hardware controller."""
    await ws.accept()
    hardware_clients.append(ws)
    logger.info(f"Hardware controller connected ({len(hardware_clients)} total)")

    try:
        while True:
            data = await ws.receive_text()
            # Hardware sends button presses
            import json
            try:
                msg = json.loads(data)
                if msg.get("type") == "button_press":
                    action = msg.get("action", "HOLD")
                    logger.info(f"Hardware button: {action}")
                    # Forward to dashboard
                    await _broadcast_dashboards({
                        "type": "human_action",
                        "action": action,
                        "timestamp": msg.get("timestamp", 0),
                    })
            except json.JSONDecodeError:
                pass
    except WebSocketDisconnect:
        hardware_clients.remove(ws)
        logger.info(f"Hardware disconnected ({len(hardware_clients)} total)")


# ============ RACE LOOP ============


async def _race_loop():
    """Background task: runs the race simulation and streams results."""
    global race_running

    logger.info(f"Race started! {race_env.config.total_laps} laps at {race_speed}x speed")

    # Delay between laps (simulates real-time at race_speed multiplier)
    base_delay = 3.0  # seconds between laps at 1x

    while race_running and not race_env.is_done:
        # Simulate one lap
        result = race_env.step()

        # Build message for all clients
        lap_data = {
            "type": "lap_update",
            "lap": result.lap_number,
            "total_laps": race_env.config.total_laps,
            "ego_soc": round(result.ego_soc * 100, 1),
            "opponent_soc": round(result.opponent_soc * 100, 1),
            "action": result.ego_action.label,
            "action_emoji": result.ego_action.emoji,
            "ai_recommendation": result.ai_recommendation.label,
            "gap": round(result.gap, 2),
            "overtake_probability": round(result.overtake_probability * 100, 1),
            "overtake_occurred": result.overtake_occurred,
            "got_overtaken": result.got_overtaken,
            "ego_derated": result.ego_derated,
            "ego_lap_time": round(result.ego_lap_time, 3),
            "opponent_lap_time": round(result.opponent_lap_time, 3),
            "belief_state": result.belief_state,
            "reward": round(result.reward, 2),
            "opponent_true_state": result.opponent_true_state.label,
            "ego_position": race_env.ego.position,
            "tyre_condition": round(race_env.ego.tyre_condition * 100, 1),
            "can_override": race_env.gap < race_env.config.overtake_gap_threshold and race_env.gap > 0,
            "mode": mode,
        }

        # Hardware-specific message (simplified for ESP32)
        hw_data = {
            "soc": round(result.ego_soc * 100),
            "action": result.ego_action.label,
            "p_overtake": round(result.overtake_probability * 100),
            "gap": round(result.gap, 1),
            "alert": "OVERRIDE_AVAILABLE" if (race_env.gap < 1.0 and race_env.gap > 0) else "",
            "opponent_state": result.belief_state.get("most_likely", "MEDIUM"),
            "lap": result.lap_number,
            "can_override": race_env.gap < 1.0 and race_env.gap > 0,
        }

        # Broadcast to all clients
        await _broadcast_dashboards(lap_data)
        await _broadcast_hardware(hw_data)

        # Log
        logger.debug(
            f"Lap {result.lap_number}: {result.ego_action.label} | "
            f"SOC={result.ego_soc*100:.0f}% | Gap={result.gap:+.2f}s | "
            f"OvtProb={result.overtake_probability*100:.0f}%"
        )

        # Wait before next lap (adjusted by speed multiplier)
        await asyncio.sleep(base_delay / race_speed)

    # Race complete
    race_running = False
    summary = race_env.get_summary()
    finish_msg = {"type": "race_complete", "summary": summary}
    await _broadcast_all(finish_msg)
    logger.info(f"Race complete! Summary: {summary}")


# ============ BROADCAST HELPERS ============


async def _broadcast_dashboards(data: dict):
    """Send to all dashboard WebSocket clients."""
    dead = []
    for client in dashboard_clients:
        try:
            await client.send_json(data)
        except Exception:
            dead.append(client)
    for c in dead:
        dashboard_clients.remove(c)


async def _broadcast_hardware(data: dict):
    """Send to all hardware WebSocket clients."""
    dead = []
    for client in hardware_clients:
        try:
            await client.send_json(data)
        except Exception:
            dead.append(client)
    for c in dead:
        hardware_clients.remove(c)


async def _broadcast_all(data: dict):
    """Send to all connected clients."""
    await _broadcast_dashboards(data)
    await _broadcast_hardware(data)
