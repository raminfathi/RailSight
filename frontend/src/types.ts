export type SafetyLevel = "CLEAR" | "WARNING" | "EMERGENCY_BRAKE";
export type ZoneType = "ON_RAIL" | "FOULING_ZONE" | "OUTSIDE";

export interface BrakingTelemetry {
  speed_kmh: number;
  speed_mps: number;
  nominal_decel_mps2: number;
  adhesion_limit_mps2: number;
  grade_effect_mps2: number;
  effective_decel_mps2: number;
  adhesion_limited: boolean;
  reaction_distance_m: number;
  buildup_distance_m: number;
  braking_distance_m: number;
  stopping_distance_m: number;
  stopping_time_s: number;
  adhesion_mu: number;
  gradient_permille: number;
}

export interface SafetyTelemetry {
  level: SafetyLevel;
  reason: string;
  trigger_type: string;
  nearest_hazard_dist_m: number | null;
  nearest_hazard_zone: string | null;
  nearest_hazard_name: string | null;
  ttc_s: number | null;
  safety_margin_m: number | null;
  permitted_speed_kmh: number;
  overspeed: boolean;
  active_main_signal: string | null;
  ignored_nline_signals: string[];
  active_signs: string[];
}

export interface TrackTelemetry {
  valid: boolean;
  max_visible_distance_m: number;
  rail_conf: number;
  beside_rail_conf: number;
  baseline_rail_conf: number;
  confidence_drop_pct: number;
  track_lock_pct: number;
  bev_centerline_m: [number, number][];
}

export interface ObstacleTelemetry {
  track_id: number;
  name: string;
  zone: ZoneType;
  confidence: number;
  distance_m: number | null;
  lateral_m: number | null;
  uncertainty_m: number | null;
}

export interface SignalTelemetry {
  track_id: number;
  name: string;
  role: string;
  confidence: number;
}

export interface VirtualHazardTelemetry {
  active: boolean;
  label: string;
  zone: "ON_RAIL" | "FOULING_ZONE";
  distance_m: number;
  lateral_m: number;
}

export interface WeatherTelemetry {
  fog: number;
  rain: number;
  snow: number;
  dust: number;
  vibration: number;
  low_light: number;
  couple_adhesion: boolean;
  severity_pct: number;
  split_preview: boolean;
}

export interface PerfTelemetry {
  video_fps: number;
  ai_hz: number;
  seg_ms: number;
  sig_ms: number;
}

export interface TelemetryPacket {
  frame_index: number;
  total_frames: number;
  current_time_s: number;
  duration_s: number;
  video_progress_pct: number;
  video_name: string | null;
  paused: boolean;
  fov_deg: number;
  show_outside: boolean;
  auto_brake_sim: boolean;
  braking: BrakingTelemetry;
  train_profile: string;
  braked_weight_pct: number;
  safety: SafetyTelemetry;
  track: TrackTelemetry;
  obstacles: ObstacleTelemetry[];
  signals: SignalTelemetry[];
  virtual_hazard: VirtualHazardTelemetry;
  weather: WeatherTelemetry;
  perf: PerfTelemetry;
}

export interface RobustnessPoint {
  severity: number;
  railConfPct: number;
}

export interface IncidentRecord {
  id: number;
  timestamp_utc: string;
  frame_index: number;
  severity: SafetyLevel;
  trigger_type: string;
  reason: string;
  speed_kmh: number;
  permitted_speed_kmh: number;
  stopping_distance_m: number;
  hazard_distance_m: number | null;
  ttc_s: number | null;
  adhesion_mu: number;
  weather_severity_pct: number;
  snapshot_file: string | null;
}

export interface VideoItem {
  filename: string;
  label: string;
  duration_s: number;
  fps: number;
  width: number;
  height: number;
  total_frames: number;
  thumb_url: string;
}