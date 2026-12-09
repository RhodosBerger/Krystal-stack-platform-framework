extends Node3D
class_name KrystalMortarHexBenchmarkTemplate
# KRYSTAL STACK × GODOT 4 // BENCHMARK GAME TEMPLATE (HEX STEPS + MORTAR AIM + LLM LORE-QUEST)
# ================================================================================================
# Reusable Godot 4 game-benchmark template demonstrating:
#   1. Mathematical Axial `(q, r)` 37-Hex Arena (`MultiMeshInstance3D` single draw call).
#   2. Engaging Stepwise Hex Movement Planner (click-to-advance geodesic path + Undo Delta S = 0).
#   3. High-Arc Mortar Targeting System:
#        sin(2 * theta) = (g * R) / v^2  with  theta_high >= 45 deg
#      computing 3D parabolic arc samples, apex height, flight time, and concentric reticle rings.
#   4. Live Hub Bridge (`/api/showcase/mortar_hex_benchmark`) for LLM Lore-Quest snippets.
#
# Constitutional Invariants:
#   - VITAL_MAX_HP == 6
#   - UMA_SATURATION_LIMIT == 0.78 -> State B fallback when exceeded.

const VITAL_MAX_HP: int = 6
const UMA_SATURATION_LIMIT: float = 0.78
const HEX_RADIUS: int = 3
const HEX_SPACING_M: float = 2.4
const GRAVITY_MPS2: float = 9.80665

signal step_moved(q: int, r: int, remaining_steps: int)
signal mortar_locked(target_q: int, target_r: int, elevation_deg: float, flight_time_s: float)
signal lore_quest_synced(quest_slug: String, weight_fingerprint: String)
signal architecture_diff_emitted(op_name: String, delta_s: int, hex_count: int)
signal contract_vetoed(code: String)

@export var max_steps_per_turn: int = 4
@export var mortar_muzzle_velocity_mps: float = 16.0
@export var hub_endpoint_url: String = "http://127.0.0.1:8080/api/showcase/mortar_hex_benchmark"
@export var enemy_strategy_url: String = "http://127.0.0.1:8080/api/showcase/enemy_strategy"
@export var synthesis_diff_url: String = "http://127.0.0.1:8080/api/showcase/synthesis_diff"
@export_range(0, 4) var glsl_vulkan_style_preset: int = 0

var player_hex: Vector2i = Vector2i(-2, 1)
var target_hex: Vector2i = Vector2i(2, -1)
var current_hp: int = VITAL_MAX_HP
var uma_utilization: float = 0.34
var remaining_steps: int = 4
var undo_history: Array[Dictionary] = []

@onready var hex_board: MultiMeshInstance3D = get_node_or_null("HexBoardMultiMesh")
@onready var mortar_arc_mesh: MeshInstance3D = get_node_or_null("MortarTrajectoryArc3D")
@onready var mortar_reticle: Node3D = get_node_or_null("MortarReticleDecal3D")
@onready var http_req: HTTPRequest = get_node_or_null("HubBenchmarkRequest")


func _ready() -> void:
	_build_37_hex_board()
	_save_undo_snapshot()
	_refresh_mortar_arc_3d()


func is_valid_hex(q: int, r: int) -> bool:
	var s: int = -q - r
	return max(abs(q), max(abs(r), abs(s))) <= HEX_RADIUS


func hex_distance(a: Vector2i, b: Vector2i) -> int:
	var dq: int = a.x - b.x
	var dr: int = a.y - b.y
	return (abs(dq) + abs(dq + dr) + abs(dr)) / 2


func axial_to_world(q: int, r: int, y: float = 0.0) -> Vector3:
	var x: float = HEX_SPACING_M * sqrt(3.0) * (float(q) + float(r) * 0.5)
	var z: float = HEX_SPACING_M * 1.5 * float(r)
	return Vector3(x, y, z)


func _build_37_hex_board() -> void:
	if hex_board == null:
		return
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.use_colors = true
	var hex_cyl := CylinderMesh.new()
	hex_cyl.top_radius = HEX_SPACING_M * 0.92
	hex_cyl.bottom_radius = HEX_SPACING_M * 0.80
	hex_cyl.height = 0.42
	hex_cyl.radial_segments = 6
	mm.mesh = hex_cyl
	mm.instance_count = 37

	var idx: int = 0
	for q in range(-HEX_RADIUS, HEX_RADIUS + 1):
		var r1: int = max(-HEX_RADIUS, -q - HEX_RADIUS)
		var r2: int = min(HEX_RADIUS, -q + HEX_RADIUS)
		for r in range(r1, r2 + 1):
			var pos: Vector3 = axial_to_world(q, r, 0.0)
			mm.set_instance_transform(idx, Transform3D(Basis.IDENTITY, pos))
			var col := Color(0.176, 0.827, 0.945, 1.0) if Vector2i(q, r) == target_hex else Color(0.11, 0.145, 0.22, 1.0)
			mm.set_instance_color(idx, col)
			idx += 1
	hex_board.multimesh = mm


func _save_undo_snapshot() -> void:
	undo_history.append({
		"player_hex": player_hex,
		"target_hex": target_hex,
		"hp": current_hp,
		"remaining_steps": remaining_steps,
	})


func plan_stepwise_path(from_h: Vector2i, to_h: Vector2i) -> Array[Vector2i]:
	var path: Array[Vector2i] = [from_h]
	if not is_valid_hex(from_h.x, from_h.y) or not is_valid_hex(to_h.x, to_h.y):
		return path
	var dirs: Array[Vector2i] = [
		Vector2i(1, 0), Vector2i(1, -1), Vector2i(0, -1),
		Vector2i(-1, 0), Vector2i(-1, 1), Vector2i(0, 1),
	]
	var curr: Vector2i = from_h
	while curr != to_h and path.size() < 16:
		var best: Vector2i = curr
		var best_d: int = 999999
		for d in dirs:
			var cand: Vector2i = curr + d
			if is_valid_hex(cand.x, cand.y):
				var dist: int = hex_distance(cand, to_h)
				if dist < best_d:
					best_d = dist
					best = cand
		if best == curr:
			break
		curr = best
		path.append(curr)
	return path


func step_move_to_hex(next_q: int, next_r: int) -> Dictionary:
	if current_hp != VITAL_MAX_HP or uma_utilization >= UMA_SATURATION_LIMIT:
		emit_signal("contract_vetoed", "ERR_STEP_INVARIANT")
		return {"moved": false, "delta_s": 0}
	var dest := Vector2i(next_q, next_r)
	if not is_valid_hex(dest.x, dest.y) or hex_distance(player_hex, dest) != 1 or remaining_steps <= 0:
		return {"moved": false, "delta_s": 0}
	_save_undo_snapshot()
	player_hex = dest
	remaining_steps -= 1
	_refresh_mortar_arc_3d()
	emit_signal("step_moved", player_hex.x, player_hex.y, remaining_steps)
	return {"moved": true, "q": player_hex.x, "r": player_hex.y, "remaining_steps": remaining_steps}


func solve_high_arc_mortar(from_pos: Vector3, to_pos: Vector3) -> Dictionary:
	var horiz: Vector2 = Vector2(to_pos.x - from_pos.x, to_pos.z - from_pos.z)
	var range_m: float = max(0.5, horiz.length())
	var v2: float = mortar_muzzle_velocity_mps * mortar_muzzle_velocity_mps
	var sin_2theta: float = (GRAVITY_MPS2 * range_m) / v2
	if sin_2theta > 1.0:
		return {"in_range": false, "range_m": range_m}
	var two_theta: float = asin(sin_2theta)
	var theta_high: float = (PI - two_theta) * 0.5
	var flight_t: float = (2.0 * mortar_muzzle_velocity_mps * sin(theta_high)) / GRAVITY_MPS2
	var apex_h: float = pow(mortar_muzzle_velocity_mps * sin(theta_high), 2.0) / (2.0 * GRAVITY_MPS2)
	return {
		"in_range": true,
		"range_m": range_m,
		"elevation_rad": theta_high,
		"elevation_deg": rad_to_deg(theta_high),
		"flight_time_s": flight_t,
		"apex_height_m": apex_h,
	}


func _refresh_mortar_arc_3d() -> void:
	var from_w: Vector3 = axial_to_world(player_hex.x, player_hex.y, 0.3)
	var to_w: Vector3 = axial_to_world(target_hex.x, target_hex.y, 0.3)
	if mortar_reticle != null:
		mortar_reticle.position = to_w
	var sol: Dictionary = solve_high_arc_mortar(from_w, to_w)
	if not bool(sol.get("in_range", false)):
		return
	emit_signal("mortar_locked", target_hex.x, target_hex.y, float(sol["elevation_deg"]), float(sol["flight_time_s"]))

	if mortar_arc_mesh == null:
		return
	var im := ImmediateMesh.new()
	im.surface_begin(Mesh.PRIMITIVE_LINE_STRIP)
	var total_t: float = float(sol["flight_time_s"])
	var theta: float = float(sol["elevation_rad"])
	var dir_xz: Vector3 = (to_w - from_w)
	dir_xz.y = 0.0
	dir_xz = dir_xz.normalized() if dir_xz.length() > 0.001 else Vector3.RIGHT
	var vx: float = mortar_muzzle_velocity_mps * cos(theta)
	var vy: float = mortar_muzzle_velocity_mps * sin(theta)
	for i in range(25):
		var t: float = total_t * (float(i) / 24.0)
		var pt: Vector3 = from_w + dir_xz * (vx * t)
		pt.y += vy * t - 0.5 * GRAVITY_MPS2 * t * t
		im.surface_add_vertex(pt)
	im.surface_end()
	mortar_arc_mesh.mesh = im


func undo_last_step_delta_s_zero() -> Dictionary:
	if undo_history.is_empty():
		return {"reverted": false, "delta_s": 0}
	var snap: Dictionary = undo_history.pop_back()
	player_hex = snap["player_hex"]
	target_hex = snap["target_hex"]
	current_hp = VITAL_MAX_HP
	remaining_steps = int(snap["remaining_steps"])
	_refresh_mortar_arc_3d()
	return {"reverted": true, "delta_s": 0, "vital_max_hp": VITAL_MAX_HP}


func poll_hub_benchmark_payload() -> void:
	if http_req == null:
		return
	var url: String = "%s?oq=%d&or=%d&tq=%d&tr=%d" % [
		hub_endpoint_url, player_hex.x, player_hex.y, target_hex.x, target_hex.y
	]
	http_req.request(url)


func poll_synchronized_enemy_strategy(enemy_q: int = 2, enemy_r: int = 0, difficulty: String = "tactical_fair") -> void:
	if uma_utilization >= UMA_SATURATION_LIMIT:
		emit_signal("contract_vetoed", "ERR_ENEMY_UMA_VETO")
		emit_signal("architecture_diff_emitted", "VETO_DELTA_S_ZERO", 0, 37)
		return
	emit_signal("architecture_diff_emitted", "ENEMY_STRATEGY_SYNC", 1, 37)
	if http_req == null:
		return
	var url: String = "%s?pq=%d&pr=%d&eq=%d&er=%d&difficulty=%s" % [
		enemy_strategy_url, player_hex.x, player_hex.y, enemy_q, enemy_r, difficulty
	]
	http_req.request(url)
