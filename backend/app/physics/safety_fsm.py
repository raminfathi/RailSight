"""
RailSight — Phase 3: 3-Level Railway Safety State Machine (CLEAR / WARNING / EMERGENCY_BRAKE).
Fuses:
  1. Confirmed in-gauge obstacles (ON_RAIL & FOULING_ZONE) with S_stop & TTC.
  2. Optional Virtual Hazard Target (for interactive braking physics demos on clear tracks).
  3. Confirmed Wayside Signals & Signs — enforcing SPAD protection on Main-Line Red Signals
     while explicitly ignoring neighboring-track (`NLine`) signals to prevent false braking!
  4. ETCS-style permitted speed supervision & overspeed alerting.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal, Optional

from ..perception.tracker import TrackedObject
from .braking import BrakingResult


SafetyLevel = Literal["CLEAR", "WARNING", "EMERGENCY_BRAKE"]
SEVERITY_RANK: dict[SafetyLevel, int] = {"CLEAR": 0, "WARNING": 1, "EMERGENCY_BRAKE": 2}


@dataclass
class VirtualHazard:
    """Simulated track obstacle for testing Emergency Braking & BEV Radar on clear footage."""
    active: bool = False
    label: str = "virtual_obstacle"
    zone: Literal["ON_RAIL", "FOULING_ZONE"] = "ON_RAIL"
    distance_m: float = 120.0
    lateral_m: float = 0.0

    def step(self, train_speed_mps: float, dt_sec: float) -> None:
        if not self.active:
            return
        self.distance_m = max(3.0, self.distance_m - train_speed_mps * dt_sec)


@dataclass
class SafetyAssessment:
    """Output of the Railway Safety FSM for the ETCS DMI & Black-Box logger."""
    level: SafetyLevel
    reason: str
    trigger_type: str                     # NONE | OBSTACLE | SIGNAL_SPAD | OVERSPEED | SIGN_HAZARD
    nearest_hazard_dist_m: Optional[float]
    nearest_hazard_zone: Optional[str]
    nearest_hazard_name: Optional[str]
    ttc_s: Optional[float]
    safety_margin_m: Optional[float]      # obstacle_dist - S_stop (negative => collision inevitable!)
    permitted_speed_kmh: float
    overspeed: bool
    active_main_signal: Optional[str]
    ignored_nline_signals: list[str] = field(default_factory=list)
    active_signs: list[str] = field(default_factory=list)


class SafetyFSM:
    """Stateful Railway Safety Supervisor with anti-chatter hysteresis."""

    def __init__(
        self,
        line_speed_limit_kmh: float = 80.0,
        hold_seconds: float = 1.2,
        emergency_margin_factor: float = 1.15,
        warning_margin_factor: float = 1.65,
    ) -> None:
        self.line_speed_limit_kmh = line_speed_limit_kmh
        self.permitted_speed_kmh = line_speed_limit_kmh
        self.hold_seconds = hold_seconds
        self.emergency_margin_factor = emergency_margin_factor
        self.warning_margin_factor = warning_margin_factor

        self._held_level: SafetyLevel = "CLEAR"
        self._held_reason: str = "Track & Signal Clear"
        self._held_trigger: str = "NONE"
        self._last_escalation_ts: float = 0.0

    def reset(self, line_speed_limit_kmh: Optional[float] = None) -> None:
        if line_speed_limit_kmh is not None:
            self.line_speed_limit_kmh = line_speed_limit_kmh
        self.permitted_speed_kmh = self.line_speed_limit_kmh
        self._held_level = "CLEAR"
        self._held_reason = "Track & Signal Clear"
        self._held_trigger = "NONE"
        self._last_escalation_ts = 0.0

    def evaluate(
        self,
        braking: BrakingResult,
        obstacles: list[TrackedObject],
        signals: list[TrackedObject],
        virtual_hazard: Optional[VirtualHazard] = None,
        now_s: Optional[float] = None,
    ) -> SafetyAssessment:
        ts = time.monotonic() if now_s is None else now_s

        level: SafetyLevel = "CLEAR"
        reason = "Track & Signal Clear"
        trigger_type = "NONE"

        def escalate(new_lvl: SafetyLevel, new_reason: str, new_trigger: str) -> None:
            nonlocal level, reason, trigger_type
            if SEVERITY_RANK[new_lvl] > SEVERITY_RANK[level]:
                level = new_lvl
                reason = new_reason
                trigger_type = new_trigger

        # 1. Inspect Confirmed Signals & Wayside Signs
        active_main_signal: Optional[str] = None
        ignored_nline: list[str] = []
        active_signs: list[str] = []

        for sig in signals:
            if not sig.confirmed:
                continue
            role = sig.role
            if role == "adjacent_signal":
                ignored_nline.append(sig.name)
                continue
            if role == "main_signal_stop":
                active_main_signal = sig.name
                if braking.speed_kmh > 3.0:
                    escalate("EMERGENCY_BRAKE", "MAIN-LINE RED SIGNAL — SPAD PREVENTION", "SIGNAL_SPAD")
                else:
                    escalate("WARNING", "STOPPED AT RED SIGNAL", "SIGNAL_SPAD")
            elif role == "mandatory_stop_sign":
                active_signs.append(sig.name)
                if braking.speed_kmh > 3.0:
                    escalate("EMERGENCY_BRAKE", "MANDATORY STOP SIGN DETECTED", "SIGNAL_SPAD")
            elif role == "main_signal_caution":
                active_main_signal = active_main_signal or sig.name
                self.permitted_speed_kmh = min(self.permitted_speed_kmh, 40.0)
                escalate("WARNING", f"CAUTION SIGNAL ({sig.name.upper()}) — REDUCE SPEED", "SIGNAL_CAUTION")
            elif role == "main_signal_proceed":
                active_main_signal = active_main_signal or sig.name
            elif role == "speed_restriction":
                active_signs.append(sig.name)
                self.permitted_speed_kmh = min(self.permitted_speed_kmh, 40.0)
            elif role == "speed_release":
                active_signs.append(sig.name)
                self.permitted_speed_kmh = self.line_speed_limit_kmh
            elif role == "hazard_alert_sign":
                active_signs.append(sig.name)
                escalate("WARNING", f"WAYSIDE ALERT: {sig.name.replace('_', ' ').upper()}", "SIGN_HAZARD")
            elif role in ("track_advisory_sign", "wayside_info"):
                active_signs.append(sig.name)

        # 2. ETCS Overspeed Supervision
        overspeed = braking.speed_kmh > (self.permitted_speed_kmh + 3.0)
        if braking.speed_kmh > (self.permitted_speed_kmh + 15.0):
            escalate(
                "EMERGENCY_BRAKE",
                f"SEVERE OVERSPEED ({braking.speed_kmh:.0f} > {self.permitted_speed_kmh:.0f} km/h)",
                "OVERSPEED",
            )
        elif overspeed:
            escalate(
                "WARNING",
                f"OVERSPEED ({braking.speed_kmh:.0f} > {self.permitted_speed_kmh:.0f} km/h)",
                "OVERSPEED",
            )

        # 3. Inspect Confirmed Track Obstacles + Optional Virtual Hazard
        candidate_hazards: list[tuple[float, str, str]] = []
        for obs in obstacles:
            if not obs.confirmed or obs.distance_m is None:
                continue
            if obs.zone in ("ON_RAIL", "FOULING_ZONE"):
                candidate_hazards.append((obs.distance_m, obs.zone, obs.name))

        if virtual_hazard is not None and virtual_hazard.active:
            candidate_hazards.append(
                (virtual_hazard.distance_m, virtual_hazard.zone, virtual_hazard.label)
            )

        nearest_dist: Optional[float] = None
        nearest_zone: Optional[str] = None
        nearest_name: Optional[str] = None
        ttc_s: Optional[float] = None
        margin_m: Optional[float] = None

        if candidate_hazards:
            # Prioritize ON_RAIL hazards first, then nearest distance
            candidate_hazards.sort(key=lambda item: (0 if item[1] == "ON_RAIL" else 1, item[0]))
            nearest_dist, nearest_zone, nearest_name = candidate_hazards[0]
            margin_m = round(nearest_dist - braking.stopping_distance_m, 1)
            if braking.speed_mps > 0.5:
                ttc_s = round(nearest_dist / braking.speed_mps, 1)

            s_stop = max(12.0, braking.stopping_distance_m)
            if nearest_zone == "ON_RAIL":
                if nearest_dist <= s_stop * self.emergency_margin_factor or (
                    ttc_s is not None and ttc_s <= 3.5
                ):
                    escalate(
                        "EMERGENCY_BRAKE",
                        f"OBSTACLE ON RAIL ({nearest_name.upper()} @ {nearest_dist:.0f}m, S_stop={braking.stopping_distance_m:.0f}m)",
                        "OBSTACLE",
                    )
                elif nearest_dist <= s_stop * self.warning_margin_factor:
                    escalate(
                        "WARNING",
                        f"TRACK OBSTACLE AHEAD ({nearest_name.upper()} @ {nearest_dist:.0f}m)",
                        "OBSTACLE",
                    )
            elif nearest_zone == "FOULING_ZONE":
                if nearest_dist <= s_stop * 1.25:
                    escalate(
                        "WARNING",
                        f"FOULING ZONE INTRUSION ({nearest_name.upper()} @ {nearest_dist:.0f}m)",
                        "OBSTACLE",
                    )

        # 4. Anti-chatter Hysteresis Hold
        if SEVERITY_RANK[level] >= SEVERITY_RANK[self._held_level] and level != "CLEAR":
            self._held_level = level
            self._held_reason = reason
            self._held_trigger = trigger_type
            self._last_escalation_ts = ts
        elif (ts - self._last_escalation_ts) < self.hold_seconds:
            level = self._held_level
            reason = self._held_reason
            trigger_type = self._held_trigger
        else:
            self._held_level = level
            self._held_reason = reason
            self._held_trigger = trigger_type

        return SafetyAssessment(
            level=level,
            reason=reason,
            trigger_type=trigger_type,
            nearest_hazard_dist_m=round(nearest_dist, 1) if nearest_dist is not None else None,
            nearest_hazard_zone=nearest_zone,
            nearest_hazard_name=nearest_name,
            ttc_s=ttc_s,
            safety_margin_m=margin_m,
            permitted_speed_kmh=round(self.permitted_speed_kmh, 1),
            overspeed=overspeed,
            active_main_signal=active_main_signal,
            ignored_nline_signals=ignored_nline,
            active_signs=active_signs,
        )