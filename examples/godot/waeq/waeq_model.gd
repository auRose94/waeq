class_name WaeqModel
extends RefCounted
## A .waeq archive on a RenderingDevice, generating tokens: waeq.shader as a Godot script.
##
## The same SPIR-V the Vulkan host of waeq runs (shader/glsl) does all the work: the page
## equations that make the archive's weights, and a Llama-family decoder layer, an RMSNorm,
## rotary attention with grouped queries and a gated MLP, which is what Llama, Mistral and Qwen2
## are. Nothing else is needed, no GDExtension, and it runs wherever Godot exports to.
##
## Three lists of dispatches are made once at load: one for a chunk of a prompt, one that also
## scores it, and one for a token. A token is its list run over again: the last kernel of the
## list advances the position and puts the token it chose where the first kernel reads.
##
## Under "weights" every page equation is evaluated at load and a token reads float16. Under
## "equations" each layer's tensors are evaluated into scratch by every token before it uses them:
## a slower token, for a device that holds little more than the archive.
##
## A dispatch in Godot is not ordered after the one before it unless a barrier is put between
## them: ten of them in one list, each doubling what the one before wrote, end at twice the
## start. So every dispatch here that reads what came before waits behind a barrier, except
## decodes that write buffers of their own and read the archive alone, which are left to run
## alongside each other.

const ROWS := 16
const GENERATED := "res://waeq/generated"
const DEFAULT_POSITIONS := 4096
const RESIDENCIES := ["weights", "equations"]
const LAYER_PARTS := [
	["norm1", "input_layernorm.weight"],
	["q", "self_attn.q_proj.weight"],
	["q_bias", "self_attn.q_proj.bias"],
	["k", "self_attn.k_proj.weight"],
	["k_bias", "self_attn.k_proj.bias"],
	["v", "self_attn.v_proj.weight"],
	["v_bias", "self_attn.v_proj.bias"],
	["o", "self_attn.o_proj.weight"],
	["norm2", "post_attention_layernorm.weight"],
	["gate", "mlp.gate_proj.weight"],
	["up", "mlp.up_proj.weight"],
	["down", "mlp.down_proj.weight"],
]


class Step:
	## One dispatch of a list, with everything it is bound with.
	var pipeline: RID
	var uniforms: RID
	var push: PackedByteArray
	var x := 1
	var y := 1
	var z := 1
	var ordered := true  ## it waits behind a barrier for all recorded before it


var device: RenderingDevice
var residency := "weights"
var max_positions := 0
var held_bytes := 0  ## the float16 the device holds apart from the archive
var steps_a_token := 0
var shape: Dictionary = {}
var tokenizer: WaeqTokenizer

var _manifest: Dictionary = {}
var _entries: Dictionary = {}  ## an entry's name -> the entry
var _members: Dictionary = {}  ## a tensor of a trajectory's name -> [its entry, which basis]
var _payload_bytes := PackedByteArray()
var _shaders: Dictionary = {}  ## a shader's name -> its RID
var _pipelines: Dictionary = {}
var _dummy: RID
var _payload: RID
var _weights: Dictionary = {}  ## a model tensor's name -> the RID its float16 are read from
var _axis: Dictionary = {}  ## a width in bits -> the RID of the levels' places on u
var _owned: Array[RID] = []  ## every buffer to free on close
var _sets: Array[RID] = []  ## every uniform set, freed before the buffers it binds
var _scratch_steps: Dictionary = {}  ## a layer -> the decodes a token evaluates first
var _params: RID
var _tokens: RID
var _x: RID
var _normed: RID
var _q: RID
var _qrot: RID
var _attn: RID
var _k: RID
var _v: RID
var _gate: RID
var _up: RID
var _scores: RID
var _logits: RID
var _cache_k: Array[RID] = []
var _cache_v: Array[RID] = []
var _rope: RID
var _prefill: Array[Step] = []
var _score: Array[Step] = []
var _decode: Array[Step] = []
var _sampling := ""


static func open(path: String, device: RenderingDevice, residency := "weights", max_positions := 0) -> WaeqModel:
	## An archive on a device. `max_positions` is how many the key and value caches hold: the
	## model's own `max_position_embeddings` and at most 4096 unless given.
	var model := WaeqModel.new()
	model.device = device
	model.residency = residency
	model._read(path)
	model.max_positions = maxi(
		1,
		max_positions
		if max_positions > 0
		else mini(int(model.shape.get("max_position_embeddings", DEFAULT_POSITIONS)), DEFAULT_POSITIONS)
	)
	model._build()
	return model


func close() -> void:
	## In the order Godot keeps them in: a uniform set goes when a buffer it binds is freed or
	## when its shader is, and freeing what is already gone is an error.
	for rid in _sets:
		device.free_rid(rid)
	_sets.clear()
	for pipeline in _pipelines.values():
		device.free_rid(pipeline)
	_pipelines.clear()
	for shader in _shaders.values():
		device.free_rid(shader)
	_shaders.clear()
	for rid in _owned:
		device.free_rid(rid)
	_owned.clear()


## The prompt's logits, a row a token: `count` floats for each of its tokens, read back flat.
func logits(prompt: PackedInt32Array) -> PackedFloat32Array:
	var out := PackedFloat32Array()
	var at := 0
	while at < prompt.size():
		var rows := mini(ROWS, prompt.size() - at)
		_reset()
		_place(at, prompt.slice(at, at + rows))
		_run(_score)
		var bytes := device.buffer_get_data(_logits, 0, 4 * rows * int(shape["vocab"]))
		out.append_array(bytes.to_float32_array())
		at += rows
	return out


## The last token of `prompt` is the next a step reads: the ones before go in first.
func begin(prompt: PackedInt32Array) -> void:
	_reset()
	_make_decode(_temperature, _top_k, _seed)
	var at := 0
	while at < prompt.size() - 1:
		var rows := mini(ROWS, prompt.size() - 1 - at)
		_place(at, prompt.slice(at, at + rows))
		_run(_prefill)
		at += rows
	_place(prompt.size() - 1, prompt.slice(prompt.size() - 1, prompt.size()))


## One token: a step over the prompt's last token. Call `begin` first.
func step() -> int:
	_run(_decode)
	return device.buffer_get_data(_tokens, 0, 4).decode_u32(0)


var _temperature := 0.0
var _top_k := 0
var _seed := 0


## How a step chooses its token: 0 takes the most likely one; above it, a sample from the
## `top_k` most likely (every one when 0), from a draw a seed replays exactly.
func set_sampling(temperature: float, top_k := 0, seed := 0) -> void:
	_temperature = temperature
	_top_k = top_k
	_seed = seed


func generate(prompt: PackedInt32Array, count: int) -> PackedInt32Array:
	var out := PackedInt32Array(prompt)
	out.resize(prompt.size() + count)
	begin(prompt)
	for i in range(prompt.size(), out.size()):
		out[i] = step()
	return out


func _read(path: String) -> void:
	var file := FileAccess.open(path, FileAccess.READ)
	if file == null or file.get_buffer(8).get_string_from_ascii() != "WAEQ0001":
		push_error("%s is not a .waeq archive" % path)
		return
	var manifest_bytes := file.get_64()
	_manifest = JSON.parse_string(file.get_buffer(manifest_bytes).get_string_from_utf8())
	@warning_ignore("integer_division")
	var payload_start := (16 + manifest_bytes + 7) / 8 * 8
	file.seek(payload_start)
	_payload_bytes = file.get_buffer(int(_manifest["payload_bytes"]))
	for entry in _manifest["entries"]:
		_entries[entry["name"]] = entry
		if entry["kind"] == "trajectory":
			for k in range(entry["member_names"].size()):
				_members[entry["member_names"][k]] = [entry, k]

	var config: Dictionary = _manifest["model_config"]
	if config.get("hidden_act", "silu") != "silu":
		push_error("the shaders know silu, and this model's activation is %s" % config["hidden_act"])
		return
	var heads := int(config["num_attention_heads"])
	var kv_heads := int(config.get("num_key_value_heads", heads))
	var embedding: Array = _pages("model.embed_tokens.weight")["shape"]
	var q_width := int(_pages("model.layers.0.self_attn.q_proj.weight")["shape"][0])
	var layers := 0
	while not _entry("model.layers.%d.self_attn.o_proj.weight" % layers).is_empty():
		layers += 1
	var window := int(config["sliding_window"]) if config.get("use_sliding_window", false) else 0
	shape = {
		"hidden": int(embedding[1]),
		"vocab": int(config.get("vocab_size", embedding[0])),
		"intermediate": int(_pages("model.layers.0.mlp.gate_proj.weight")["shape"][0]),
		"heads": heads,
		"kv_heads": kv_heads,
		"head_dim": q_width / heads,
		"q_width": q_width,
		"kv_width": q_width / heads * kv_heads,
		"layers": layers,
		"eps": float(config.get("rms_norm_eps", 1e-6)),
		"rope_theta": float(config.get("rope_theta", 10000.0)),
		"window": window,
	}
	if _manifest.get("tokenizer_files", {}).has("tokenizer.json"):
		tokenizer = WaeqTokenizer.from_bytes(_manifest["tokenizer_files"]["tokenizer.json"])
		if tokenizer == null:
			push_warning("the archive's tokenizer is not one WaeqTokenizer reads: give ids to generate")


## Where an archive keeps a model tensor: [its entry, which basis of a trajectory, or -1]. A
## tied tensor is kept under the name it is tied to.
func _entry(name: String) -> Array:
	var tied: Dictionary = _manifest.get("tied_weights", {})
	var seen := {}
	while tied.has(name) and not seen.has(name):
		seen[name] = true
		name = tied[name]
	if _entries.has(name):
		return [_entries[name], -1]
	if _members.has(name):
		return _members[name]
	return []


## What the archive keeps for a tensor: its page codec, its shape, the codec's metadata, and
## where each of its arrays lies in the payload.
func _pages(name: String) -> Dictionary:
	var found := _entry(name)
	var entry: Dictionary = found[0]
	var k: int = found[1]
	if k < 0:
		return {"codec": entry["codec"], "shape": entry["shape"], "meta": entry.get("meta", {}), "arrays": entry["arrays"]}
	var meta: Dictionary = entry["meta"]
	var offsets := {}
	for key in meta.get("sub_array_keys", [["coeffs", "packed_idx"]])[k]:
		offsets[key] = entry["arrays"]["basis_%d.%s" % [k, key]]
	return {
		"codec": meta.get("sub_codec", "quantile_curve"),
		"shape": meta["layer_shape"],
		"meta": meta["sub_metas"][k],
		"arrays": offsets,
	}


static func _numel(pages: Dictionary) -> int:
	var numel := 1
	for d in pages["shape"]:
		numel *= int(d)
	return numel


static func _at(pages: Dictionary, array: String) -> int:
	return int(pages["arrays"][array]["offset"])


## The bits of a float, as a push constant takes them.
static func _bits(value: float) -> int:
	var bytes := PackedByteArray()
	bytes.resize(4)
	bytes.encode_float(0, value)
	return bytes.decode_u32(0)


func _buffer(bytes: PackedByteArray) -> RID:
	var rid := device.storage_buffer_create(bytes.size(), bytes)
	_owned.append(rid)
	return rid


func _build() -> void:
	_dummy = _buffer(PackedByteArray([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]))
	_payload = _buffer(_payload_bytes)
	for name in ["decode_passthrough", "decode_spline_quantile", "decode_quantile_curve", "decode_entropy_levels",
			"embed", "linear", "linear16", "rmsnorm", "rope", "attention", "swiglu", "sample"]:
		var spirv := RDShaderSPIRV.new()
		spirv.bytecode_compute = FileAccess.get_file_as_bytes("%s/spirv/%s.spv" % [GENERATED, name])
		var shader := device.shader_create_from_spirv(spirv, name)
		_shaders[name] = shader
		_pipelines[name] = device.compute_pipeline_create(shader, [])
	var axis_bytes := FileAccess.get_file_as_bytes("%s/axis.bin" % GENERATED)
	for bits in range(1, 9):
		_axis[bits] = _buffer(axis_bytes.slice(4 * ((1 << bits) - 2), 4 * ((1 << bits) - 2) + 4 * (1 << bits)))
	_load_tensors()

	var rows := ROWS
	var hidden := int(shape["hidden"])
	var q_width := int(shape["q_width"])
	var kv_width := int(shape["kv_width"])
	var intermediate := int(shape["intermediate"])
	_params = _buffer(_zeros(32))
	_tokens = _buffer(_zeros(4 * rows))
	_x = _f32(rows * hidden)
	_normed = _f32(rows * hidden)
	_q = _f32(rows * q_width)
	_qrot = _f32(rows * q_width)
	_attn = _f32(rows * q_width)
	_k = _f32(rows * kv_width)
	_v = _f32(rows * kv_width)
	_gate = _f32(rows * intermediate)
	_up = _f32(rows * intermediate)
	_scores = _f32(rows * int(shape["heads"]) * max_positions)
	_logits = _f32(rows * int(shape["vocab"]))
	for layer in range(int(shape["layers"])):
		_cache_k.append(_f32(max_positions * kv_width))
		_cache_v.append(_f32(max_positions * kv_width))
	_rope = _buffer(_rope_table())

	_prefill = _record(true, false)
	_score = _record(true, true)
	_make_decode(0.0, 0, 0)


func _f32(size: int) -> RID:
	return _buffer(_zeros(4 * size))


static func _zeros(count: int) -> PackedByteArray:
	var bytes := PackedByteArray()
	bytes.resize(count)
	return bytes


## A row a position: the cosines of its angles, then the sines. An angle is the position times
## the negative powers of theta, as transformers makes them. A device's own sine and cosine are
## approximations, and how far they are out grows with the angle.
func _rope_table() -> PackedByteArray:
	var head_dim := int(shape["head_dim"])
	var half := head_dim / 2
	var inv_freq := PackedFloat64Array()
	for i in range(0, head_dim, 2):
		inv_freq.append(1.0 / pow(shape["rope_theta"], float(i) / head_dim))
	var values := PackedFloat32Array()
	for position in range(max_positions):
		for i in half:
			values.append(cos(float(position) * inv_freq[i]))
		for i in half:
			values.append(sin(float(position) * inv_freq[i]))
	return values.to_byte_array()


func _load_tensors() -> void:
	var names: Array[String] = ["model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"]
	for layer in range(int(shape["layers"])):
		for part in LAYER_PARTS:
			names.append("model.layers.%d.%s" % [layer, part[1]])
	var by_entry := {}
	var to_decode: Array[Step] = []
	for name in names:
		var found := _entry(name)
		if found.is_empty():
			if name.ends_with(".bias"):
				continue
			push_error("the archive does not keep %s" % name)
			return
		var key := "%s#%d" % [found[0]["name"], found[1]]
		if by_entry.has(key):
			_weights[name] = by_entry[key]  # tied: read the embedding's buffer, not a second one
			continue
		var pages := _pages(name)
		var numel := _numel(pages)
		if pages["codec"] == "passthrough":
			_weights[name] = _buffer(_payload_bytes.slice(_at(pages, "weights"), _at(pages, "weights") + 2 * numel))
		else:
			@warning_ignore("integer_division")
			var bytes := (2 * numel + 7) / 8 * 8
			var evaluate := residency == "equations" and name.begins_with("model.layers.")
			if not evaluate:
				held_bytes += bytes
				_weights[name] = _buffer(_zeros(bytes))
				to_decode.append(_decode_step(pages, _weights[name]))
			else:
				# a place a step evaluates the tensor into: one a kind of tensor, shared by the layers
				var role: String = LAYER_PARTS[0][0]
				for part in LAYER_PARTS:
					if name.ends_with(part[1]):
						role = part[0]
				if not _scratch_steps.has(role):
					_scratch_steps[role] = {"buffer": _buffer(_zeros(bytes)), "layers": {}}
				_weights[name] = _scratch_steps[role]["buffer"]
				_scratch_steps[role]["layers"][name.split(".")[2]] = _decode_step(pages, _weights[name])
		by_entry[key] = _weights[name]
	for step in to_decode:
		step.ordered = false
	_run(to_decode)


## The dispatch that writes a tensor's page equations into `out` as float16.
func _decode_step(pages: Dictionary, out: RID) -> Step:
	var codec: String = pages["codec"]
	var meta: Dictionary = pages["meta"]
	var numel := _numel(pages)
	if codec == "passthrough":
		@warning_ignore("integer_division")
		var words := (numel + 1) / 2
		return _step("decode_passthrough", [_payload, out], [words, _at(pages, "weights")], (words + 63) / 64)
	var page_len := int(meta["page_size"])
	var num_pages := int(meta["num_pages"])
	var bits := int(meta["bits"])
	var axis: RID = _axis[bits]
	if codec == "spline_quantile":
		return _step(
			"decode_spline_quantile",
			[_payload, out, axis],
			[num_pages * page_len, page_len, num_pages, bits, int(meta["num_knots"]), 1 << bits,
			_at(pages, "x_knots"), _at(pages, "y_knots"), _at(pages, "packed_idx")],
			num_pages
		)
	if codec == "quantile_curve":
		var slots := num_pages * page_len
		return _step(
			"decode_quantile_curve",
			[_payload, out, axis],
			[(slots + 1) / 2, slots, page_len, bits, int(meta["degree"]) + 1, _at(pages, "coeffs"), _at(pages, "packed_idx")],
			(slots + 127) / 128
		)
	if codec != "entropy_levels":
		push_error("the shaders do not read pages of %s" % codec)
		return null
	@warning_ignore("integer_division")
	var per_segment := int(meta["pages_per_segment"])
	var segments := (num_pages + per_segment - 1) / per_segment
	return _step(
		"decode_entropy_levels",
		[_payload, out, _huffman(pages)],
		[num_pages * page_len, page_len, per_segment, segments, _at(pages, "stream"), _at(pages, "segment_offsets"),
		_at(pages, "scale"), _at(pages, "centroids"), 192 * 4, _longest_code],
		(segments + 63) / 64
	)


var _longest_code := 0


## The decode tables of an entropy code from its code lengths, those of waeq.entropy.canonical_table
## as uint32 under each other: per_length[64], first_code[64], first_symbol[64], then order[].
func _huffman(pages: Dictionary) -> RID:
	var at := _at(pages, "code_lengths")
	var lengths := _payload_bytes.slice(at, at + int(pages["arrays"]["code_lengths"]["length"]))
	var order: Array[int] = []
	for symbol in range(lengths.size()):
		if lengths[symbol] > 0:
			order.append(symbol)
	order.sort_custom(func(a: int, b: int) -> bool:
		return lengths[a] < lengths[b] if lengths[a] != lengths[b] else a < b)
	_longest_code = 0
	for symbol in order:
		_longest_code = maxi(_longest_code, lengths[symbol])
	var per_length := PackedInt64Array()
	var first_code := PackedInt64Array()
	var first_symbol := PackedInt64Array()
	per_length.resize(64)
	first_code.resize(64)
	first_symbol.resize(64)
	var code := 0
	var previous := 0
	for i in range(order.size()):
		var length := int(lengths[order[i]])
		if i > 0:
			code = (code + 1) << (length - previous)
		previous = length
		per_length[length] += 1
		if per_length[length] == 1:
			first_code[length] = code
	for length in range(1, 64):
		first_symbol[length] = first_symbol[length - 1] + per_length[length - 1]
	var words := StreamPeerBuffer.new()
	words.big_endian = false
	for length in range(64):
		words.put_32(per_length[length])
	for length in range(64):
		words.put_32(first_code[length])
	for length in range(64):
		words.put_32(first_symbol[length])
	for symbol in order:
		words.put_32(symbol)
	return _buffer(words.data_array)


func _step(shader: String, buffers: Array, words: Array, groups_x := 1, groups_y := 1) -> Step:
	var step := Step.new()
	step.pipeline = _pipelines[shader]
	var uniforms: Array[RDUniform] = []
	for rid in buffers:
		var uniform := RDUniform.new()
		uniform.uniform_type = RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER
		uniform.binding = uniforms.size()
		uniform.add_id(_dummy if rid == null else rid)
		uniforms.append(uniform)
	step.uniforms = device.uniform_set_create(uniforms, _shaders[shader], 0)
	_sets.append(step.uniforms)
	var push := StreamPeerBuffer.new()
	push.big_endian = false
	for word in words:
		push.put_32(int(word))
	step.push = push.data_array
	step.x = groups_x
	step.y = groups_y
	return step


## A list over `rows` rows of a prompt: the embedding, every layer, and the head when `head`.
func _record(wide: bool, head: bool, rows := ROWS) -> Array[Step]:
	var steps: Array[Step] = []
	var hidden := int(shape["hidden"])
	steps.append(_step("embed", [_params, _tokens, _weights["model.embed_tokens.weight"], _x], [hidden], rows))
	var kernel := "linear16" if wide else "linear"
	for layer in range(int(shape["layers"])):
		_layer(steps, layer, kernel, rows)
	if head:
		steps.append(_step("rmsnorm", [_params, _x, _weights["model.norm.weight"], _normed], [hidden, hidden, _bits(shape["eps"])], rows))
		steps.append(_linear(kernel, _normed, "lm_head.weight", _logits, hidden, int(shape["vocab"]), "", null))
	return steps


## A tensor's buffer, or null when the model has no such tensor, as a Llama has no attention bias.
func _w(name: String) -> Variant:
	return _weights.get(name)


func _linear(kernel: String, x: RID, weight: String, y: RID, inputs: int, outputs: int, bias: String, residual) -> Step:
	var flags := (1 if bias != "" else 0) | (2 if residual != null else 0)
	return _step(
		kernel,
		[_params, x, _weights[weight], y, _w(bias), residual],
		[inputs, outputs, inputs, outputs, flags],
		(outputs + 63) / 64
	)


func _layer(steps: Array[Step], layer: int, kernel: String, rows: int) -> void:
	var hidden := int(shape["hidden"])
	var heads := int(shape["heads"])
	var head_dim := int(shape["head_dim"])
	var q_width := int(shape["q_width"])
	var kv_width := int(shape["kv_width"])
	var intermediate := int(shape["intermediate"])
	var at := "model.layers.%d." % layer
	var first := true
	for role in _scratch_steps:
		if _scratch_steps[role]["layers"].has(str(layer)):
			var decode: Step = _scratch_steps[role]["layers"][str(layer)]
			# the first waits for the layer before, whose kernels read these buffers; the others
			# write their own and run alongside it, and the norm after them waits for them all
			decode.ordered = first
			first = false
			steps.append(decode)
	steps.append(_step("rmsnorm", [_params, _x, _w(at + "input_layernorm.weight"), _normed], [hidden, hidden, _bits(shape["eps"])], rows))
	for which in [["q", _q, q_width], ["k", _k, kv_width], ["v", _v, kv_width]]:
		steps.append(_linear(kernel, _normed, at + "self_attn.%s_proj.weight" % which[0], which[1], hidden, which[2], at + "self_attn.%s_proj.bias" % which[0], null))
	steps.append(_step(
		"rope",
		[_params, _q, _k, _v, _qrot, _cache_k[layer], _cache_v[layer], _rope],
		[heads, shape["kv_heads"], head_dim, kv_width],
		heads, rows
	))
	steps.append(_step(
		"attention",
		[_params, _qrot, _cache_k[layer], _cache_v[layer], _scores, _attn],
		[heads, shape["kv_heads"], head_dim, kv_width, max_positions, _bits(pow(head_dim, -0.5)), shape["window"]],
		heads, rows
	))
	steps.append(_linear(kernel, _attn, at + "self_attn.o_proj.weight", _x, q_width, hidden, "", _x))
	steps.append(_step("rmsnorm", [_params, _x, _w(at + "post_attention_layernorm.weight"), _normed], [hidden, hidden, _bits(shape["eps"])], rows))
	steps.append(_linear(kernel, _normed, at + "mlp.gate_proj.weight", _gate, hidden, intermediate, "", null))
	steps.append(_linear(kernel, _normed, at + "mlp.up_proj.weight", _up, hidden, intermediate, "", null))
	steps.append(_step("swiglu", [_params, _gate, _up, _gate], [intermediate], (intermediate + 63) / 64, rows))
	steps.append(_linear(kernel, _gate, at + "mlp.down_proj.weight", _x, intermediate, hidden, "", _x))


## A token's list: the layers on one row, the head, and the sampler with how it chooses.
func _make_decode(temperature: float, top_k: int, seed: int) -> void:
	var settings := "%s/%d/%d" % [temperature, top_k, seed]
	if settings == _sampling:
		return
	_sampling = settings
	_decode = _record(false, true, 1)
	_decode.append(_step(
		"sample",
		[_params, _logits, _tokens],
		[int(shape["vocab"]), _bits(temperature), top_k % 4294967296, seed % 4294967296]
	))
	steps_a_token = _decode.size()


func _reset() -> void:
	_write_params([0, 0, 0, 0, 0])


func _place(position: int, chunk: PackedInt32Array) -> void:
	_write_params([position, chunk.size(), 0, 0, 0])
	var tokens := PackedInt32Array()
	tokens.resize(ROWS)
	for i in range(chunk.size()):
		tokens[i] = chunk[i]
	device.buffer_update(_tokens, 0, 4 * ROWS, tokens.to_byte_array())


## The parameters block the kernels read: the position, the rows, and the step the sampler is seeded by.
func _write_params(words: Array) -> void:
	var params := StreamPeerBuffer.new()
	for word in words:
		params.put_32(int(word))
	device.buffer_update(_params, 0, 20, params.data_array)


func _run(steps: Array[Step]) -> void:
	if steps.is_empty():
		return
	var list := device.compute_list_begin()
	var first := true
	for step in steps:
		if step.ordered and not first:
			device.compute_list_add_barrier(list)
		first = false
		device.compute_list_bind_compute_pipeline(list, step.pipeline)
		device.compute_list_bind_uniform_set(list, step.uniforms, 0)
		device.compute_list_set_push_constant(list, step.push, step.push.size())
		device.compute_list_dispatch(list, step.x, step.y, step.z)
	device.compute_list_end()
	device.submit()
	device.sync()
