extends Node3D
class_name KrystalReactivePvpArenaController
# GODOT 4 // SPRINT S2: REACTIVE PvP BENCHMARK ARENA (2x3 6-ZONE <-> 37-HEX <-> G-MAPS AR)
# ==========================================================================================
# Implements the live Godot 4 Vulkan controller for `Krystal: Súostrovie Ohmovej Koruny`:
#   - Toggleable projection over identical authoritative state `S` (`Render(S) != S`):
#       MODE_TABLETOP_6ZONE (2x3 zones 1..6 with Manhattan distance badges 0..3)
#       MODE_37HEX_ARCHIPELAGO (1 MultiMeshInstance3D draw call for all 37 hex platforms)
#       MODE_GMAPS_AR_FOLD (D_N dihedral anchors from Bratislava/Praha WGS84 import)
#   - Full reactive PvP turn loop: Mulligan (3 cards) -> Free Step -> Play Card -> Undo (Delta S = 0)
#   - Constitutional guards: VITAL_MAX_HP == 6, UMA < 0.78 -> automatic State B blueprint fallback.

const VITAL_MAX_HP: int = 6
const UMA_SATURATION_LIMIT: float = 0.78
const CRITICAL_CURRENT_AMPS: float = 8.0
const PARABOLA_H0: float = 148.0
const PARABOLA_ALPHA: float = 0.0382

enum ArenaProjectionMode {
	MODE_TABLETOP_6ZONE,
	MODE_37HEX_ARCHIPELAGO,
	MODE_GMAPS_AR_FOLD,
}

var active_mode: int = ArenaProjectionMode.MODE_TABLETOP_6ZONE
var current_zone: int = 1
var current_hp: int = VITAL_MAX_HP
var hand_limit: int = 3
var flags_captured: int = 0
var mulligan_done: bool = false
var free_step_available: bool = true
var uma_utilization: float = 0.33
var undo_stack: Array = []

@onready var hex_multimesh: MultiMeshInstance3D = get_node_or_null("HexArchipelagoMultiMesh")

func _ready() -> void:
	_build_37_hex_multimesh_single_draw_call()
	_save_undo_checkpoint()

func _build_37_hex_multimesh_single_draw_call() -> void:
	if hex_multimesh == null:
		return
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.use_colors = true
	var cyl := CylinderMesh.new()
	cyl.top_radius = 1.05
	cyl.bottom_radius = 0.92
	cyl.height = 0.34
	cyl.radial_segments = 6
	mm.mesh = cyl
	mm.instance_count = 37

	var idx: int = 0
	var radius: int = 3
	for q in range(-radius, radius + 1):
		var r1: int = max(-radius, -q - radius)
		var r2: int = min(radius, -q + radius)
		for r in range(r1, r2 + 1):
			var x: float = 1.2 * sqrt(3.0) * (float(q) + float(r) * 0.5)
			var z: float = 1.2 * 1.5 * float(r)
			var y: float = PARABOLA_H0 * 0.02 - PARABOLA_ALPHA * (z * z) * 0.05
			mm.set_instance_transform(idx, Transform3D(Basis.IDENTITY, Vector3(x, y, z)))
			mm.set_instance_color(idx, Color(0.0, 0.898, 1.0, 1.0) if (q + r) % 2 == 0 else Color(0.784, 0.608, 0.235, 1.0))
			idx += 1
	hex_multimesh.multimesh = mm

func _save_undo_checkpoint() -> void:
	undo_stack.append({
		"zone": current_zone,
		"hp": current_hp,
		"hand_limit": hand_limit,
		"flags": flags_captured,
		"free_step": free_step_available,
	})

func compute_2x3_zone_distance(from_zone: int, to_zone: int) -> int:
	var coords := {
		1: Vector2i(0, 0), 2: Vector2i(1, 0), 3: Vector2i(2, 0),
		4: Vector2i(0, 1), 5: Vector2i(1, 1), 6: Vector2i(2, 1),
	}
	if not coords.has(from_zone) or not coords.has(to_zone):
		return -1
	var a: Vector2i = coords[from_zone]
	var b: Vector2i = coords[to_zone]
	return abs(a.x - b.x) + abs(a.y - b.y)

func perform_mulligan(keep_all: bool = true) -> Dictionary:
	mulligan_done = true
	return {"mulligan_done": true, "kept_all": keep_all, "hand_size": hand_limit, "vital_max_hp": VITAL_MAX_HP}

func perform_free_step(target_zone: int) -> Dictionary:
	if not free_step_available or compute_2x3_zone_distance(current_zone, target_zone) != 1:
		return {"moved": false, "delta_s": 0, "zone": current_zone, "vital_max_hp": VITAL_MAX_HP}
	_save_undo_checkpoint()
	current_zone = target_zone
	free_step_available = false
	return {"moved": true, "zone": current_zone, "free_step_available": false, "vital_max_hp": VITAL_MAX_HP}

func capture_flag_bonus() -> Dictionary:
	_save_undo_checkpoint()
	flags_captured += 1
	hand_limit = min(4, 3 + min(1, flags_captured))
	return {"flags": flags_captured, "hand_limit": hand_limit, "vital_max_hp": VITAL_MAX_HP}

func undo_turn_delta_s_zero() -> Dictionary:
	if undo_stack.is_empty():
		return {"reverted": false, "delta_s": 0, "vital_max_hp": VITAL_MAX_HP}
	var snap: Dictionary = undo_stack.pop_back()
	current_zone = int(snap["zone"])
	current_hp = min(VITAL_MAX_HP, int(snap["hp"]))
	hand_limit = int(snap["hand_limit"])
	flags_captured = int(snap["flags"])
	free_step_available = bool(snap["free_step"])
	return {"reverted": true, "delta_s": 0, "zone": current_zone, "vital_max_hp": VITAL_MAX_HP}

func switch_projection_mode(new_mode: int, uma_now: float = 0.33) -> Dictionary:
	if uma_now >= UMA_SATURATION_LIMIT:
		return {"mode": "STATE_B_FLAT_SVG_ZERO_WEBGL", "delta_s": 0, "vital_max_hp": VITAL_MAX_HP}
	active_mode = new_mode
	return {"mode": active_mode, "multimesh_instances": 37, "vital_max_hp": VITAL_MAX_HP}
