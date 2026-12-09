@tool
extends Node3D
class_name KrystalAetherArchipelagoPreset
# GODOT 4 // 100% ORIGINAL TRADEMARK-SOVEREIGN SCENARIO PRESET:
# "KRYSTAL: SÚOSTROVIE OHMOVEJ KORUNY (Koruna Šiestich Zón)"
# =====================================================================================
# Unites the verified tabletop UX patterns (`2x3` 6-zone distances, Mulligan, Free Step,
# Reversible Undo `Delta S = 0`) with suspended magnetospheric islands, Parabolic Ohm-Rails
# `y(z) = 148.0 - 0.0382 * z^2`, 4 Parallel Reality Horizons (`REALITY_R0..R3`), and
# Pre-Rendered Non-Linear DLC Traversal Corridors for machine-hour efficiency.

const VITAL_MAX_HP: int = 6
const UMA_LIMIT: float = 0.78
const OHM_RAIL_PARABOLA_H0: float = 148.0
const OHM_RAIL_PARABOLA_ALPHA: float = 0.0382

const ARCHIPELAGO_PALETTE := {
	"sunlit_alabaster_stone": "#f8f1df",
	"harmonic_conductor_brass": "#c89b3c",
	"stratosphere_cobalt": "#1d4ed8",
	"homotopic_rift_cyan": "#00e5ff",
	"amber_catalyst_resin": "#d97706"
}

const RESONANCE_DISCIPLINES := {
	"crystal": {
		"discipline_title": "Kryo-Lomová Rezonancia (Severný Prstenec Hvezdárne)",
		"corridor_speed": 18.5,
		"tactical_rule": "Spomalený cieľ na visutej zóne -> Ukotvenie kryštálovou mrežou (Root)"
	},
	"druid": {
		"discipline_title": "Bioluminiscenčná Sova & Svorka (Východné Visuté Átrium)",
		"corridor_speed": 16.8,
		"tactical_rule": "Prehliadnutie 2 vrchných kariet + koordinovaný útok svorky (5x škálovanie)"
	},
	"toxic": {
		"discipline_title": "Izotopový Oblúk Odporu (Južná Parná Zlievareň)",
		"corridor_speed": 19.4,
		"tactical_rule": "Umlčanie cieľa + Ohmov výboj I <= 8.0 A stabilizovaný Jantárovým Katalyzátorom"
	}
}

func sample_ohm_rail_parabola(z_dist: float, float_phase: float) -> Vector3:
	var y_rail: float = OHM_RAIL_PARABOLA_H0 - OHM_RAIL_PARABOLA_ALPHA * (z_dist * z_dist)
	return Vector3(0.0, y_rail + sin(float_phase) * 1.25, z_dist)

func switch_parallel_reality_horizon(reality_id: String, vital_hp: int = VITAL_MAX_HP, uma_now: float = 0.35) -> Dictionary:
	if vital_hp != VITAL_MAX_HP or uma_now >= UMA_LIMIT:
		return {"switched": false, "fallback": "STATE_B_FLAT_SVG_WIREFRAME", "delta_s": 0, "vital_max_hp": VITAL_MAX_HP}
	return {
		"switched": true,
		"world_ip": "KRYSTAL_SUOSTROVIE_OHMOVEJ_KORUNY",
		"active_reality": reality_id,
		"vulkan_pass": "VK_KHR_dynamic_rendering (Pre-Rendered DLC Corridor + Boundary Delta)",
		"narrator_channel": "KR-DUB-LLM-1.0 (Oscilografický Kronikár)",
		"vital_max_hp": VITAL_MAX_HP
	}
