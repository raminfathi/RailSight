"""
RailSight — Phase 3: Railway Longitudinal Braking Physics Engine (UIC-Inspired).
Computes live stopping distance S_stop = S_reaction + S_buildup + S_braking accounting for:
  - Train speed (km/h)
  - Track gradient (permille ‰, positive = uphill, negative = downhill)
  - Braked Weight Percentage λ (UIC standard)
  - Wheel-rail adhesion coefficient μ (dynamically coupled to TRR 2026 Weather Lab!)
  - Pneumatic brake cylinder buildup time t_b
"""

from __future__ import annotations

from dataclasses import dataclass


G_ACCEL = 9.81


@dataclass
class TrainProfile:
    """Physical braking parameters for a railway vehicle class."""
    code: str
    label: str
    default_speed_kmh: float
    max_speed_kmh: float
    braked_weight_pct: float   # λ (%)
    reaction_time_s: float     # Driver/ADAS latency (s)
    buildup_time_s: float      # Pneumatic cylinder fill time (s)
    adhesion_util: float = 0.68  # Wheel Slide Protection (WSP) utilization factor


TRAIN_PROFILES: dict[str, TrainProfile] = {
    "URBAN_TRAM": TrainProfile(
        code="URBAN_TRAM",
        label="Urban Tram / Light Rail",
        default_speed_kmh=45.0,
        max_speed_kmh=80.0,
        braked_weight_pct=140.0,   # High-deceleration electro-magnetic + disc brake
        reaction_time_s=1.0,
        buildup_time_s=1.0,
        adhesion_util=0.78,
    ),
    "PASSENGER_EXPRESS": TrainProfile(
        code="PASSENGER_EXPRESS",
        label="Mainline Passenger (UIC)",
        default_speed_kmh=100.0,
        max_speed_kmh=160.0,
        braked_weight_pct=115.0,
        reaction_time_s=1.5,
        buildup_time_s=3.0,
        adhesion_util=0.68,
    ),
    "FREIGHT_HEAVY": TrainProfile(
        code="FREIGHT_HEAVY",
        label="Heavy Freight (UIC-G)",
        default_speed_kmh=65.0,
        max_speed_kmh=100.0,
        braked_weight_pct=70.0,
        reaction_time_s=1.8,
        buildup_time_s=6.0,        # Long pneumatic brake pipe propagation delay
        adhesion_util=0.60,
    ),
}


@dataclass
class BrakingParams:
    """Live runtime inputs to the braking physics calculator."""
    profile_code: str = "URBAN_TRAM"
    speed_kmh: float = 45.0
    gradient_permille: float = 0.0       # -30‰ (steep downhill) to +30‰ (steep uphill)
    braked_weight_pct: float = 140.0     # λ (%)
    adhesion_mu: float = 0.28            # Wheel-rail friction coefficient μ
    reaction_time_s: float = 1.0
    buildup_time_s: float = 1.0
    adhesion_util: float = 0.78

    @classmethod
    def from_profile(cls, profile_code: str) -> "BrakingParams":
        prof = TRAIN_PROFILES.get(profile_code, TRAIN_PROFILES["URBAN_TRAM"])
        return cls(
            profile_code=prof.code,
            speed_kmh=prof.default_speed_kmh,
            gradient_permille=0.0,
            braked_weight_pct=prof.braked_weight_pct,
            adhesion_mu=0.28,
            reaction_time_s=prof.reaction_time_s,
            buildup_time_s=prof.buildup_time_s,
            adhesion_util=prof.adhesion_util,
        )


@dataclass
class BrakingResult:
    """Breakdown of live train stopping physics."""
    speed_kmh: float
    speed_mps: float
    nominal_decel_mps2: float
    adhesion_limit_mps2: float
    grade_effect_mps2: float
    effective_decel_mps2: float
    adhesion_limited: bool
    reaction_distance_m: float
    buildup_distance_m: float
    braking_distance_m: float
    stopping_distance_m: float
    stopping_time_s: float
    adhesion_mu: float
    gradient_permille: float


def compute_braking_physics(params: BrakingParams) -> BrakingResult:
    """Compute UIC-inspired longitudinal train stopping distance and deceleration."""
    speed_kmh = max(0.0, float(params.speed_kmh))
    v = speed_kmh / 3.6

    # Nominal deceleration from braked weight percentage λ (approx 0.0085 * λ m/s²)
    a_nom = max(0.15, 0.0085 * float(params.braked_weight_pct))

    # Adhesion-limited maximum rail deceleration (wheel slide limit)
    mu = max(0.04, min(0.40, float(params.adhesion_mu)))
    a_adh = mu * G_ACCEL * params.adhesion_util
    adhesion_limited = a_adh < a_nom
    a_brake = min(a_nom, a_adh)

    # Track gradient contribution: positive permille (uphill) aids braking
    a_grade = G_ACCEL * (float(params.gradient_permille) / 1000.0)
    a_eff = max(0.12, a_brake + a_grade)

    if v <= 0.05:
        return BrakingResult(
            speed_kmh=0.0,
            speed_mps=0.0,
            nominal_decel_mps2=round(a_nom, 3),
            adhesion_limit_mps2=round(a_adh, 3),
            grade_effect_mps2=round(a_grade, 3),
            effective_decel_mps2=round(a_eff, 3),
            adhesion_limited=adhesion_limited,
            reaction_distance_m=0.0,
            buildup_distance_m=0.0,
            braking_distance_m=0.0,
            stopping_distance_m=0.0,
            stopping_time_s=0.0,
            adhesion_mu=round(mu, 3),
            gradient_permille=round(float(params.gradient_permille), 1),
        )

    s_react = v * max(0.0, params.reaction_time_s)
    s_buildup = v * (max(0.0, params.buildup_time_s) * 0.5)
    s_brake = (v * v) / (2.0 * a_eff)
    s_total = s_react + s_buildup + s_brake
    t_total = params.reaction_time_s + 0.5 * params.buildup_time_s + (v / a_eff)

    return BrakingResult(
        speed_kmh=round(speed_kmh, 1),
        speed_mps=round(v, 2),
        nominal_decel_mps2=round(a_nom, 3),
        adhesion_limit_mps2=round(a_adh, 3),
        grade_effect_mps2=round(a_grade, 3),
        effective_decel_mps2=round(a_eff, 3),
        adhesion_limited=adhesion_limited,
        reaction_distance_m=round(s_react, 1),
        buildup_distance_m=round(s_buildup, 1),
        braking_distance_m=round(s_brake, 1),
        stopping_distance_m=round(s_total, 1),
        stopping_time_s=round(t_total, 1),
        adhesion_mu=round(mu, 3),
        gradient_permille=round(float(params.gradient_permille), 1),
    )