class_name WaeqModel
extends RefCounted
## A .waeq archive on a RenderingDevice, generating tokens: waeq.shader as a Godot script.
##
## The same SPIR-V the Vulkan host of waeq runs (shader/glsl) does all the work: the page
## equations that make the archive's weights, and a Llama-family decoder layer, an RMSNorm,
## rotary attention with grouped queries and a gated MLP, which is what Llama, Mistral, Qwen2,
## Qwen3, SmolLM and Phi are. How each layer attends and where it turns its queries is read from
## the archive's config: full or behind a sliding window, turned by a table of the default kind
## or by none. Nothing else is needed, no GDExtension, and it runs wherever Godot exports to.
##
## A layer may route each token among experts, beside an expert every token goes to where the
## model has one: the router is Qwen2's, Qwen3's, GLM's or Flint's, read from the config. Under
## weights and equations the experts are held side by side in float16; under pages they stay
## where they lie in the archive, a slot reading the pages of the expert its token chose through
## a table (see "pages" below). Flint's learned logit a head is in the softmax where the model
## keeps one.
##
## Qwen3.5 keeps three layers in four from attending over a cache at all: a linear attention,
## which holds what it has read in a state of its own, by a gated delta rule, in a buffer a layer
## for its convolution and one for the rule. The fourth layer's attention output goes under a
## gate, a quarter of each head turns, and every norm adds one to its gain. A checkpoint of the
## family as released keeps its text under a vision tower, under `text_config` and
## `model.language_model`: the text is read through both, and the tower is left where it lies.
##
## Godot binds whole buffers, with no offset into one. A family that fuses its matrices keeps the
## keys and the values of a row after its queries, and the up of a row after its gate: the slice
## kernel brings each into a buffer of its own first, and the Python runtime goes through the same
## kernel, so the two dispatch the same shaders in the same order and give the same tokens.
##
## What this script does not make is the tables of the other kinds of rotary position, which the
## Python runtime makes (waeq.shader.rope): an archive whose config scales its positions, or
## stretches them past a training length, is refused at load with the reason.
##
## Three lists of dispatches are made once at load: one for a chunk of a prompt, one that also
## scores it, and one for a token. A token is its list run over again: the last kernel of the
## list advances the position and puts the token it chose where the first kernel reads.
##
## Under "weights" every page equation is evaluated at load and a token reads float16. Under
## "equations" each layer's tensors are evaluated into scratch by every token before it uses them:
## a slower token, for a device that holds little more than the archive. Under "pages" nothing is
## expanded to float16 that a kernel can read without it: the levels of a page-coded tensor's
## pages are made once at load, and a step's matrix kernels read the tensor's coordinates straight
## from the archive and take each weight from its page's level. A level is the float16 the decode
## would have written where a coordinate names it, so what is multiplied is what was. The device
## holds the archive and the levels and little else, and a token reads fewer bytes than float16
## would. What the kernels cannot read this way is expanded as under weights all the same: the
## entropy code has no levels to keep, and a linear-attention layer's convolution is read by its
## own kernel. A mixture of experts runs under pages: a layer's experts stay where they lie in the
## archive, the levels of all their pages go side by side into one buffer, and a slot reads the
## pages of the expert it chose through a table that says where they begin.
##
## A dispatch in Godot is not ordered after the one before it unless a barrier is put between
## them: ten of them in one list, each doubling what the one before wrote, end at twice the
## start. So every dispatch here that reads what came before waits behind a barrier, except
## decodes that write buffers of their own and read the archive alone, and a matrix that needs
## nothing the one before it wrote: these are left to run alongside what was recorded before.

const ROWS := 16
## The outputs a matrix kernel gives a wave of 64 threads, a token's and a chunk's alike.
const WAVE_OUTPUTS := 4
const GENERATED := "res://waeq/generated"
const DEFAULT_POSITIONS := 4096
const RESIDENCIES := ["weights", "equations", "pages"]
## What the matrix kernels and the embedding kernel read as a matrix, by the ends of the names
## of the tensors they read through them. Everything else a model keeps is read as the float16
## it is expanded to, whatever an archive codes it in: a norm's gain, a bias, a router's
## correction, and a linear-attention layer's convolution, decay and step.
const PAGE_READ := ["_proj.weight", ".mlp.gate.weight", ".mlp.shared_expert_gate.weight", "embed_tokens.weight", "lm_head.weight"]
const FULL := "full_attention"
const SLIDING := "sliding_attention"
const LINEAR := "linear_attention"
## The families whose every norm adds one to its gain before it multiplies by it.
const PLUS_ONE := ["qwen3_5_text", "qwen3_5", "qwen3_5_moe_text", "qwen3_5_moe"]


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
var held_bytes := 0  ## what the device holds apart from the archive: float16 under weights and equations, the pages' levels under pages
var steps_a_token := 0
var shape: Dictionary = {}
var tokenizer: WaeqTokenizer

var _manifest: Dictionary = {}
var _names: Dictionary = {}  ## the end of a model tensor's name -> its name in the archive
var _entries: Dictionary = {}  ## an entry's name -> the entry
var _members: Dictionary = {}  ## a tensor of a trajectory's name -> [its entry, which basis]
var _payload_bytes := PackedByteArray()
var _shaders: Dictionary = {}  ## a shader's name -> its RID
var _pipelines: Dictionary = {}
var _dummy: RID
var _payload: RID
var _weights: Dictionary = {}  ## a model tensor's name -> the RID its float16 are read from, or its pages' levels are under pages
var _levels_of: Dictionary = {}  ## a tensor read as its pages -> [the buffer its levels lie in, bits a coordinate, log2 of a page's weights, the byte its coordinates begin at in the payload]
var _axis: Dictionary = {}  ## a width in bits -> the RID of the levels' places on u
var _owned: Array[RID] = []  ## every buffer to free on close
var _sets: Array[RID] = []  ## every uniform set, freed before the buffers it binds
var _scratch_steps: Dictionary = {}  ## a layer -> the decodes a token evaluates first
var _params: RID
var _tokens: RID
var _x: RID
var _normed: RID
var _qkv: RID
var _qg: RID  ## what a gated layer's query matrix makes: a head's queries, then its gate
var _gate_up: RID
var _q: RID
var _qrot: RID
var _attn: RID
var _k: RID
var _v: RID
var _qn: RID  ## the queries and the keys, normalised
var _kn: RID
var _gate: RID
var _up: RID
var _scores: RID
var _logits: RID
var _cache_k: Array[RID] = []
var _cache_v: Array[RID] = []
var _conv_state: Array[RID] = []  ## a linear-attention layer's convolution: the last inputs of a channel, a buffer a layer
var _delta_state: Array[RID] = []  ## and what its delta rule holds, a matrix a value head
var _conv_bytes := 0
var _state_bytes := 0
var _mixed: RID  ## what goes into the layer's convolution, and what it leaves
var _conv_out: RID
var _dz: RID  ## the gate of the layer's norm
var _db: RID  ## a token's share
var _da: RID  ## and its step
var _core: RID  ## what the delta rule made
var _normed_core: RID  ## and what it is under the layer's norm
var _ones: RID  ## the gain of a query or key norm a checkpoint does not keep
var _no_sink: RID  ## no logit attending to nothing: zeros, one a head
var _no_correction: RID  ## no bias to choose experts by: zeros, one an expert
var _ropes: Array[RID] = []  ## a table a kind of layer turns by
var _expert_weights: Array = []  ## a layer -> [the gates and ups of its experts, their downs], or []
var _expert_pages: Array = []  ## a layer's experts as pages -> {"levels": the buffer they lie in, "tables": gate/up/down -> where each expert's pages begin}, or {}
var _corrections: Dictionary = {}  ## a router's correction, as float
var _counts: Dictionary = {}  ## a number of slots -> a parameters block whose rows say it
var _chosen: RID
var _router: RID
var _routing: RID
var _expert_feed: RID
var _expert_up: RID
var _expert_act: RID
var _expert_out: RID
var _shared_out: RID
var _shared_logit: RID
var _prefill: Array[Step] = []
var _score: Array[Step] = []
var _decode: Array[Step] = []
var _sampling := ""


static func open(path: String, device: RenderingDevice, residency := "weights", max_positions := 0) -> WaeqModel:
	## An archive on a device, its tensors held as `residency` says: "weights", "equations" or
	## "pages". `max_positions` is how many the key and value caches hold: the model's own
	## `max_position_embeddings` and at most 4096 unless given.
	if not RESIDENCIES.has(residency):
		push_error("residency is one of %s, not %s" % [" or ".join(RESIDENCIES), residency])
		return null
	var model := WaeqModel.new()
	model.device = device
	model.residency = residency
	model._read(path)
	if model.shape.is_empty():
		return null
	if residency == "equations" and model._routes():
		push_error("a mixture of experts is held as float16 weights or as pages, not as equations: under equations every expert of a layer would be evaluated at every token, where a token goes to a few of them")
		return null
	model.max_positions = maxi(
		1,
		max_positions
		if max_positions > 0
		else mini(int(model.shape.get("max_position_embeddings", DEFAULT_POSITIONS)), DEFAULT_POSITIONS)
	)
	model._build()
	if model.shape.is_empty():
		model.close()  # refused while the tensors were read: the log says why
		return null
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
	_reset()  # once a prompt: the chunks after the first read what a linear-attention layer kept of the ones before
	var at := 0
	while at < prompt.size():
		var rows := mini(ROWS, prompt.size() - at)
		_place(at, prompt.slice(at, at + rows), prompt.size())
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
		_place(at, prompt.slice(at, at + rows), prompt.size())
		_run(_prefill)
		at += rows
	_place(prompt.size() - 1, prompt.slice(prompt.size() - 1, prompt.size()), prompt.size())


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
	# a page codec pads its stream to a byte and no further, and a kernel reads the last
	# coordinate word of a tensor whole: a word cut by the end of its buffer comes back as nothing
	# on some devices (llvmpipe), so the payload is padded to a whole word of it
	@warning_ignore("integer_division")
	_payload_bytes.resize((_payload_bytes.size() + 7) / 8 * 8)
	for entry in _manifest["entries"]:
		_entries[entry["name"]] = entry
		if entry["kind"] == "trajectory":
			for k in range(entry["member_names"].size()):
				_members[entry["member_names"][k]] = [entry, k]

	# the config of the text: a model with a vision tower keeps it apart under text_config and
	# says nothing of it at the top, as the released Qwen3.5 checkpoints do. There the text's own
	# config is laid over the whole's
	var config := {}
	config.merge(_manifest["model_config"])
	if config.get("text_config") is Dictionary:
		config.merge(config["text_config"], true)
	var model: String = config.get("model_type", "")
	_where()
	if config.get("hidden_act", "silu") != "silu":
		return _refuse("the shaders know silu, and this model's activation is %s" % config["hidden_act"])
	var heads := int(config["num_attention_heads"])
	var kv_heads := int(config.get("num_key_value_heads", heads))
	@warning_ignore("integer_division")
	var head_dim := int(config["head_dim"]) if config.get("head_dim") != null else int(config["hidden_size"]) / heads
	var layers := 0
	while _names.has("layers.%d.input_layernorm.weight" % layers):  # the first norm of a layer, which every family keeps
		layers += 1
	# which layers keep a linear attention, and which an attention over a cache: one of the two
	var linear := []
	var attending := []
	for layer in range(layers):
		var keeps_linear := _names.has("layers.%d.linear_attn.out_proj.weight" % layer)
		var keeps_attention := _names.has("layers.%d.self_attn.o_proj.weight" % layer)
		if keeps_linear == keeps_attention:
			return _refuse("%s keeps layer %d with %s" % [path, layer, "both a linear attention and a self-attention" if keeps_linear else "neither a linear attention nor a self-attention"])
		if keeps_linear:
			linear.append(layer)
		else:
			attending.append(layer)
	if attending.is_empty():
		return _refuse("the shaders run no model whose every layer is a linear attention")
	var first_at := "layers.%d." % attending[0]
	var fused := _names.has(first_at + "self_attn.qkv_proj.weight")
	# a query matrix twice the width of the queries makes a gate beside each head's: Qwen3.5's
	var gated := false
	var q_width := heads * head_dim
	var kv_width := kv_heads * head_dim
	if not fused:
		var kept := int(_pages(_names[first_at + "self_attn.q_proj.weight"])["shape"][0])
		gated = kept == 2 * heads * head_dim
		@warning_ignore("integer_division")
		q_width = kept / 2 if gated else kept
		kv_width = int(_pages(_names[first_at + "self_attn.k_proj.weight"])["shape"][0])
		if gated and _names.has(first_at + "self_attn.q_proj.bias"):
			return _refuse("the shaders read no bias beside a gated layer's queries")
	# which layers route their tokens among experts, and which feed every token alike
	var experts := []
	var dense := []
	for layer in range(layers):
		if _names.has("layers.%d.mlp.gate.weight" % layer):
			var read := _experts(config, layer)
			if read.is_empty():
				return  # refused, and the log says why
			experts.append(read)
		else:
			experts.append({})
			dense.append(layer)
	var first := "layers.%d." % (dense[0] if not dense.is_empty() else 0)
	var fused_feed := _names.has(first + "mlp.gate_up_proj.weight")
	var intermediate := 0  # the width of a dense layer's gated MLP, 0 where the model has none
	if not dense.is_empty():
		@warning_ignore("integer_division")
		intermediate = int(_pages(_names[first + "mlp.gate_up_proj.weight"])["shape"][0]) / 2 if fused_feed else int(_pages(_names[first + "mlp.gate_proj.weight"])["shape"][0])
	var embedding: Array = _pages(_names["embed_tokens.weight"])["shape"]
	var delta := {}  # what the linear-attention layers are
	if not linear.is_empty():
		delta = _delta(config, linear, int(embedding[1]))
		if delta.is_empty():
			return  # refused, and the log says why
	var final_norm := ""
	for candidate in ["norm.weight", "final_layernorm.weight"]:
		if _names.has(candidate):
			final_norm = candidate
	if final_norm == "" or layers == 0:
		return _refuse("%s keeps no final norm or no layer" % path)

	# how each layer attends, and which table turns it: one a kind of layer, of the default rope
	var types: Array = config.get("layer_types", [])
	var scaling: Dictionary = config.get("rope_scaling") if config.get("rope_scaling") != null else config.get("rope_parameters", {})
	if scaling.has("rope_type") or scaling.has("type"):
		var kind_of_rope: String = scaling.get("rope_type", scaling.get("type"))
		if kind_of_rope != "default":
			return _refuse("this script makes the tables of the default rotary position alone, and this model's is %s: waeq.shader in Python runs it" % kind_of_rope)
	@warning_ignore("integer_division")
	var rotated := head_dim if config.get("partial_rotary_factor") == null else 2 * ((int(head_dim * float(config["partial_rotary_factor"])) + 1) / 2)
	var tables := {}  # a kind of layer -> the index of its table
	var ropes := []  # a table -> [the base period of its angles, the coordinates of a head that turn]
	var plan := []
	for layer in range(layers):
		var kind: String = types[layer] if layer < types.size() else FULL
		if kind != FULL and kind != SLIDING and kind != LINEAR:
			return _refuse("the shaders know a layer in full attention, behind a sliding window, and Qwen3.5's linear attention, and layer %d is %s" % [layer, kind])
		if linear.has(layer) != (kind == LINEAR):
			return _refuse("the config kinds layer %d as %s and the archive keeps it as %s" % [layer, kind, "linear_attn" if linear.has(layer) else "self_attn"])
		if kind == SLIDING and (int(config.get("sliding_window", 0)) <= 0 or (model == "smollm3" and not config.get("use_sliding_window", false))):
			return _refuse("a layer behind a sliding window needs the width of it, sliding_window, in the config")
		var index := -1
		if kind != LINEAR and not _unplaced(config, layer):
			if not tables.has(kind):
				tables[kind] = ropes.size()
				ropes.append([float(scaling.get("rope_theta", config.get("rope_theta", 10000.0))), rotated])
			index = tables[kind]
		plan.append({
			"attention": kind,
			"window": int(config["sliding_window"]) if kind == SLIDING else 0,
			"rope": index,
			"linear": linear.find(layer),  # its place among the layers that keep a state, -1 where it keeps none
		})
	shape = {
		"hidden": int(embedding[1]),
		"vocab": int(config.get("vocab_size", embedding[0])),
		"intermediate": intermediate,
		"heads": heads,
		"kv_heads": kv_heads,
		"head_dim": head_dim,
		"q_width": q_width,
		"kv_width": kv_width,
		"layers": layers,
		"eps": float(config.get("rms_norm_eps", 1e-6)),
		"norm": final_norm,
		"fused": fused,
		"fused_feed": fused_feed,
		"qk_norm": _names.has(first_at + "self_attn.q_norm.weight"),
		"gated": gated,
		"plus_one": model in PLUS_ONE,
		"delta": delta,
		"experts": experts,
		"plan": plan,
		"ropes": ropes,
	}
	if _manifest.get("tokenizer_files", {}).has("tokenizer.json"):
		tokenizer = WaeqTokenizer.from_bytes(_manifest["tokenizer_files"]["tokenizer.json"])
		if tokenizer == null:
			push_warning("the archive's tokenizer is left unread, so nothing can be typed to it: generate takes ids, and the log above says what in it was not read")


## A model this script does not run: said why, and nothing is left of it to build.
func _refuse(reason: String) -> void:
	push_error(reason)
	shape = {}


## Whether any layer routes its tokens among experts.
func _routes() -> bool:
	for layer in range(int(shape["layers"])):
		if not shape["experts"][layer].is_empty():
			return true
	return false


## Where a layer keeps the expert every token goes to, by the ends of its tensors' names, or "":
## GLM names it in the plural.
func _shared(at: String) -> String:
	for end in ["mlp.shared_experts", "mlp.shared_expert"]:
		if _names.has(at + end + ".gate_proj.weight"):
			return at + end
	return ""


## The mixture of experts of a layer: what there is from the archive, and what is done with it
## from the config. Empty where the model is refused, the log saying why.
func _experts(config: Dictionary, layer: int) -> Dictionary:
	var at := "layers.%d." % layer
	var count := 0
	while _names.has("%smlp.experts.%d.gate_proj.weight" % [at, count]):
		count += 1
	if count < 2:
		_refuse("layer %d of this model routes its tokens among %d experts" % [layer, count])
		return {}
	for index in range(count):
		if _names.has("%smlp.experts.%d.gate_proj.bias" % [at, index]):
			_refuse("the shaders read an expert without biases")
			return {}
		for part in ["gate", "up", "down"]:
			if not _names.has("%smlp.experts.%d.%s_proj.weight" % [at, index, part]):
				_refuse("the archive keeps expert %d of layer %d without its matrices" % [index, layer])
				return {}
	var width := int(_pages(_names["%smlp.experts.0.gate_proj.weight" % at])["shape"][0])
	if width % 2 == 1:
		_refuse("an expert of layer %d is %d wide, which puts a weight across the edge of a word" % [layer, width])
		return {}
	var taken := int(config["num_experts_per_tok"])
	if taken < 1 or taken > 64 or taken > count:
		_refuse("the config sends a token to %d of layer %d's %d experts" % [taken, layer, count])
		return {}
	var shared_at := _shared(at)
	var shared := int(_pages(_names[shared_at + ".gate_proj.weight"])["shape"][0]) if shared_at != "" else 0
	var kind: String = config.get("model_type", "")
	var declared := {"qwen3_moe": config.get("num_experts"), "qwen3_5_moe_text": config.get("num_experts"), "qwen2_moe": config.get("num_experts"), "flint": config.get("num_experts")}
	declared["glm4_moe"] = config.get("num_local_experts", config.get("n_routed_experts"))
	if declared.has(kind) and declared[kind] != null and int(declared[kind]) != count:
		_refuse("the config counts %d experts and the archive keeps %d in layer %d" % [int(declared[kind]), count, layer])
		return {}
	var ways := {
		"qwen3_moe": {"sigmoid": false, "epsilon": false, "scale": 1.0, "groups": 1, "keep": 1},
		# Qwen3.5's mixture: a softmax, the best few shared out again, beside a shared expert under a gate
		"qwen3_5_moe_text": {"sigmoid": false, "epsilon": false, "scale": 1.0, "groups": 1, "keep": 1},
		"qwen2_moe": {"sigmoid": false, "epsilon": false, "scale": 1.0, "groups": 1, "keep": 1},
		"flint": {"sigmoid": true, "epsilon": false, "scale": 1.0, "groups": 1, "keep": 1},
		"glm4_moe": {
			"sigmoid": true,
			"epsilon": true,
			"scale": float(config.get("routed_scaling_factor", 1.0)),
			"groups": int(config.get("n_group") if config.get("n_group") != null else 1),
			"keep": int(config.get("topk_group") if config.get("topk_group") != null else 1),
		},
	}
	if not ways.has(kind):
		_refuse("the shaders know the routers of Qwen2, Qwen3, Qwen3.5's, GLM and Flint, and this model's is %s" % kind)
		return {}
	if kind == "flint" and config.get("router_score_function", "sigmoid") != "sigmoid":
		_refuse("the shaders know Flint's sigmoid router, and this one's is %s" % config["router_score_function"])
		return {}
	var way: Dictionary = ways[kind]
	var groups := int(way["groups"])
	if groups < 1 or groups > 64 or count % groups != 0 or int(way["keep"]) < 1 or int(way["keep"]) > groups:
		_refuse("the experts of layer %d come in %d groups of which %d are kept, which is not read" % [layer, groups, int(way["keep"])])
		return {}
	return {
		"count": count,
		"taken": taken,
		"intermediate": width,
		"sigmoid": way["sigmoid"],
		"normalise": bool(config.get("norm_topk_prob", true)),
		"epsilon": way["epsilon"],
		"scale": way["scale"],
		"groups": groups,
		"keep": int(way["keep"]),
		"shared": shared,
		"shared_at": shared_at,
		"gated": _names.has(at + "mlp.shared_expert_gate.weight"),
	}


## What the linear-attention layers of a model are, read from the first of them: the widths from
## the tensors, which are the truth of a checkpoint, and the count of key heads from the config,
## which no shape says. Empty where the model is refused, the log saying why.
func _delta(config: Dictionary, linear: Array, hidden: int) -> Dictionary:
	var at := "layers.%d.linear_attn." % linear[0]
	var shapes := {}
	for part in ["in_proj_qkv.weight", "in_proj_z.weight", "in_proj_b.weight", "in_proj_a.weight", "conv1d.weight", "A_log", "dt_bias", "norm.weight", "out_proj.weight"]:
		if not _names.has(at + part):
			_refuse("the archive does not keep %s%s" % [at, part])
			return {}
		shapes[part] = _shape_of(at + part)
	for layer in linear:
		if _names.has("layers.%d.linear_attn.conv1d.bias" % layer):
			_refuse("the shaders read a linear attention's convolution without a bias")
			return {}
	var conv_width := int(shapes["in_proj_qkv.weight"][0])
	var value_width := int(shapes["out_proj.weight"][1])
	var value_heads := int(shapes["in_proj_b.weight"][0])
	var kernel := int(shapes["conv1d.weight"][shapes["conv1d.weight"].size() - 1])
	if not config.has("linear_num_key_heads"):
		_refuse("this model keeps a linear attention whose config does not say how many key heads it has")
		return {}
	var key_heads := int(config["linear_num_key_heads"])
	@warning_ignore("integer_division")
	var value_dim := value_width / value_heads
	@warning_ignore("integer_division")
	var key_width := (conv_width - value_width) / 2
	@warning_ignore("integer_division")
	var key_dim := key_width / key_heads
	if value_heads % key_heads != 0 or value_width % value_heads != 0 or (conv_width - value_width) % 2 != 0 or key_width % key_heads != 0 or kernel < 1:
		_refuse("this model keeps a linear attention of %d value heads over %d key heads and %d channels of convolution, which make no whole heads" % [value_heads, key_heads, conv_width])
		return {}
	var wanted := {
		"in_proj_qkv.weight": [conv_width, hidden],
		"in_proj_z.weight": [value_width, hidden],
		"in_proj_b.weight": [value_heads, hidden],
		"in_proj_a.weight": [value_heads, hidden],
		"conv1d.weight": [conv_width, 1, kernel],
		"A_log": [value_heads],
		"dt_bias": [value_heads],
		"norm.weight": [value_dim],
		"out_proj.weight": [hidden, value_width],
	}
	for part in wanted:
		if shapes[part] != wanted[part]:
			_refuse("the archive keeps %s%s as %s, not %s" % [at, part, shapes[part], wanted[part]])
			return {}
	for layer in linear.slice(1):
		for check in [["in_proj_qkv.weight", 0, conv_width], ["out_proj.weight", 1, value_width]]:
			var other := "layers.%d.linear_attn.%s" % [layer, check[0]]
			if not _names.has(other) or _shape_of(other)[check[1]] != check[2]:
				_refuse("the shaders keep one width for every linear-attention layer, and layer %d's %s is not layer %d's" % [layer, check[0], linear[0]])
				return {}
	return {
		"key_heads": key_heads,
		"key_dim": key_dim,
		"value_heads": value_heads,
		"value_dim": value_dim,
		"kernel": kernel,
		"key_width": key_width,
		"value_width": value_width,
		"conv_width": conv_width,
	}


## A tensor's shape as whole numbers: it comes out of the manifest as floats, and two arrays of a different kind never match.
func _shape_of(name: String) -> Array:
	return _pages(_names[name])["shape"].map(func(width) -> int: return int(width))


## The model's tensors by the end of their names, under the one prefix that the most layers have.
## A checkpoint names its tensors by its own tree (a Qwen3.5 text checkpoint says
## `model.language_model.layers...`), and some keep a second set of layers under another tree,
## which is not the model's.
func _where() -> void:
	var layered := RegEx.create_from_string("^(.*?)layers\\.(\\d+)\\.")
	var counts := {}  # a prefix -> the numbers of its layers
	var every := _entries.keys()
	every.append_array(_members.keys())
	for name in every:
		var found := layered.search(name)
		if found != null:
			if not counts.has(found.get_string(1)):
				counts[found.get_string(1)] = {}
			counts[found.get_string(1)][found.get_string(2)] = true
	if counts.is_empty():
		push_error("no tensor of the archive is named like layers.0...")
		return
	var prefix := ""
	var most := -1
	var tied := false
	for candidate in counts:
		if counts[candidate].size() > most:
			prefix = candidate
			most = counts[candidate].size()
			tied = false
		elif counts[candidate].size() == most:
			tied = true
	if tied:
		push_error("two trees of %d layers, and which is the model's is not said" % most)
	for name in every:
		if name.begins_with(prefix) or layered.search(name) == null:
			_names[name.substr(prefix.length())] = name


## Whether a layer turns its queries and keys by no table at all. SmolLM3 says one layer in four
## by a list of flags, Flint says the layers by their numbers.
static func _unplaced(config: Dictionary, layer: int) -> bool:
	if config.get("model_type", "") == "smollm3":
		var flags: Array = config.get("no_rope_layers", [])
		return layer < flags.size() and int(flags[layer]) == 0
	# the layers by their numbers, each as Godot's JSON gives a number, a float: Array.has takes
	# one for another only of the same kind, and would never find an integer layer in them
	for index in config.get("no_rope_layer_indices", []):
		if int(index) == layer:
			return true
	return false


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
		return {"codec": entry["codec"], "shape": entry["shape"], "meta": entry.get("meta", {}), "arrays": entry["arrays"], "name": name}
	var meta: Dictionary = entry["meta"]
	var offsets := {}
	for key in meta.get("sub_array_keys", [["coeffs", "packed_idx"]])[k]:
		offsets[key] = entry["arrays"]["basis_%d.%s" % [k, key]]
	return {
		"codec": meta.get("sub_codec", "quantile_curve"),
		"shape": meta["layer_shape"],
		"meta": meta["sub_metas"][k],
		"arrays": offsets,
		"name": name,
	}


static func _numel(pages: Dictionary) -> int:
	var numel := 1
	for d in pages["shape"]:
		numel *= int(d)
	return numel


static func _at(pages: Dictionary, array: String) -> int:
	return int(pages["arrays"][array]["offset"])


## Whether the matrix kernels read a tensor as the pages the archive keeps it in: a matrix they
## read, or the embedding (by the ends of their names, PAGE_READ), in a page codec whose pages
## keep levels of their own (a curve through knots, or a Chebyshev one; the entropy code has
## none), cut into pages of a power of two weights, so the page of a weight is the top bits of
## its place in the tensor; and whose levels take less room than its coordinates, since a kernel
## reads both for every weight: in pages of 512 that is so up to 7 bits, and at 8 bits the two
## together are the float16 they would replace.
static func _readable_as_pages(name: String, pages: Dictionary) -> bool:
	# a linear attention's matrices are named another way (in_proj_qkv.weight and the like)
	var read := name.ends_with(".weight") and name.contains(".in_proj_")
	for end in PAGE_READ:
		read = read or name.ends_with(end)
	if not read:
		return false
	var codec: String = pages["codec"]
	if codec != "spline_quantile" and codec != "quantile_curve":
		return false
	var page_len := int(pages["meta"]["page_size"])
	var bits := int(pages["meta"]["bits"])
	return page_len >= 2 and page_len & (page_len - 1) == 0 and (1 << (bits + 1)) * 8 < page_len * bits


## The bytes a tensor's pages' levels take on the device: `2**bits` in float16 for each of its
## pages, padded for what follows, as the pages' lengths are padded in the archive.
static func _levels_bytes(pages: Dictionary) -> int:
	var bytes := int(pages["meta"]["num_pages"]) * (1 << int(pages["meta"]["bits"])) * 2
	@warning_ignore("integer_division")
	return (bytes + 7) / 8 * 8


## log2 of a page's weights, the page being a power of two: the page of a weight is the top bits
## of its place in the tensor.
static func _shift_of(page_len: int) -> int:
	var shift := 0
	while (1 << shift) < page_len:
		shift += 1
	return shift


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
	for name in ["decode_passthrough", "decode_spline_quantile", "levels_spline_record", "decode_quantile_curve", "decode_entropy_levels",
			"embed", "embed_pages", "slice", "linear", "linear16", "linear_pages", "linear16_pages",
			"rmsnorm", "rope", "attention", "gate", "swiglu", "route", "moe_sum", "conv", "delta", "gnorm", "sample"]:
		var spirv := RDShaderSPIRV.new()
		spirv.bytecode_compute = FileAccess.get_file_as_bytes("%s/spirv/%s.spv" % [GENERATED, name])
		var shader := device.shader_create_from_spirv(spirv, name)
		_shaders[name] = shader
		_pipelines[name] = device.compute_pipeline_create(shader, [])
	var axis_bytes := FileAccess.get_file_as_bytes("%s/axis.bin" % GENERATED)
	for bits in range(1, 9):
		_axis[bits] = _buffer(axis_bytes.slice(4 * ((1 << bits) - 2), 4 * ((1 << bits) - 2) + 4 * (1 << bits)))
	_load_tensors()
	if shape.is_empty():
		return  # refused while the tensors were read: the log says why

	var rows := ROWS
	var hidden := int(shape["hidden"])
	var q_width := int(shape["q_width"])
	var kv_width := int(shape["kv_width"])
	var intermediate := int(shape["intermediate"])
	# room for the widest MLP a token goes through: a dense layer's or a shared expert's
	for mixture in shape["experts"]:
		if not mixture.is_empty():
			intermediate = maxi(intermediate, int(mixture["shared"]))
	# a model may have no MLP that every token goes through: a buffer is still made, of one
	intermediate = maxi(intermediate, 1)
	var taken := 0  # the most experts a token goes to in any layer
	var width := 0  # and the widest of them
	var most := 1  # the most experts a layer has
	for mixture in shape["experts"]:
		if not mixture.is_empty():
			taken = maxi(taken, int(mixture["taken"]))
			width = maxi(width, int(mixture["intermediate"]))
			most = maxi(most, int(mixture["count"]))
	var slots := rows * taken  # a row a slot for each expert its token goes to
	_params = _buffer(_zeros(32))
	_tokens = _buffer(_zeros(4 * rows))
	_x = _f32(rows * hidden)
	_normed = _f32(rows * hidden)
	_qkv = _f32(rows * (q_width + 2 * kv_width))
	_qg = _f32(rows * 2 * q_width) if shape["gated"] else RID()
	_gate_up = _f32(rows * 2 * int(shape["intermediate"])) if shape["fused_feed"] else RID()
	_q = _f32(rows * q_width)
	_qrot = _f32(rows * q_width)
	_attn = _f32(rows * q_width)
	_k = _f32(rows * kv_width)
	_v = _f32(rows * kv_width)
	_qn = _f32(rows * q_width)
	_kn = _f32(rows * kv_width)
	_gate = _f32(rows * intermediate)
	_up = _f32(rows * intermediate)
	_scores = _f32(rows * int(shape["heads"]) * max_positions)
	_logits = _f32(rows * int(shape["vocab"]))
	# the layers that attend over a cache have one each. A linear-attention layer keeps a state
	# of its own instead, and takes no room of the cache
	for layer in range(int(shape["layers"])):
		var attends: bool = shape["plan"][layer]["attention"] != LINEAR
		_cache_k.append(_f32(max_positions * kv_width) if attends else RID())
		_cache_v.append(_f32(max_positions * kv_width) if attends else RID())
	var delta: Dictionary = shape["delta"]
	if not delta.is_empty():
		var conv_width := int(delta["conv_width"])
		var value_width := int(delta["value_width"])
		var value_heads := int(delta["value_heads"])
		# each of these a buffer of its own: a kernel reads what the one before it wrote
		_mixed = _f32(rows * conv_width)
		_conv_out = _f32(rows * conv_width)
		_dz = _f32(rows * value_width)
		_db = _f32(maxi(rows, value_heads) * value_heads)
		_da = _f32(maxi(rows, value_heads) * value_heads)
		_core = _f32(rows * value_width)
		_normed_core = _f32(rows * value_width)
		_conv_bytes = 4 * conv_width * int(delta["kernel"])
		_state_bytes = 4 * value_heads * int(delta["key_dim"]) * int(delta["value_dim"])
		for layer in range(int(shape["layers"])):
			if shape["plan"][layer]["attention"] == LINEAR:
				_conv_state.append(_f32(conv_width * int(delta["kernel"])))
				_delta_state.append(_f32(value_heads * int(delta["key_dim"]) * int(delta["value_dim"])))
	for table in shape["ropes"]:
		_ropes.append(_buffer(_rope_table(table[0], table[1])))
	var ones := PackedByteArray()
	for i in range(int(shape["head_dim"])):
		ones.append(0)
		ones.append(60)  # 1.0 in float16
	_ones = _buffer(ones)
	# a mixture of experts: what a layer routes by, and a slot for each expert a token goes to
	_chosen = _buffer(_zeros(4 * slots)) if taken > 0 else _dummy
	_no_correction = _f32(most)
	var sink := PackedByteArray()
	sink.resize(2 * int(shape["heads"]))
	_no_sink = _buffer(sink)
	if taken > 0:
		_router = _f32(rows * most)  # a token's score for each expert
		_routing = _f32(rows * taken)
		_expert_feed = _f32(slots * 2 * width)  # a slot's gate, then its up
		_expert_up = _f32(slots * width)
		_expert_act = _f32(slots * width)
		_expert_out = _f32(slots * hidden)
		_shared_out = _f32(rows * hidden)
		_shared_logit = _f32(rows)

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
## approximations, and how far they are out grows with the angle. `rotated` is the coordinates of
## a head that turn, all of them or the first part of them.
func _rope_table(theta: float, rotated: int) -> PackedByteArray:
	var half := rotated / 2
	var inv_freq := PackedFloat64Array()
	for i in range(0, rotated, 2):
		inv_freq.append(1.0 / pow(theta, float(i) / rotated))
	var values := PackedFloat32Array()
	for position in range(max_positions):
		for i in half:
			values.append(cos(float(position) * inv_freq[i]))
		for i in half:
			values.append(sin(float(position) * inv_freq[i]))
	return values.to_byte_array()


func _load_tensors() -> void:
	var names: Array[String] = ["embed_tokens.weight", shape["norm"], "lm_head.weight", "lm_head.bias"]
	for layer in range(int(shape["layers"])):
		names.append_array(_layer_tensors(layer))
	var by_entry := {}  ## an entry -> the first model tensor read from it, for a tied head
	var to_decode: Array[Step] = []
	for name in names:
		var kept: String = _names.get(name, name)  # a tied head is kept under no name of its own
		var found := _entry(kept)
		if found.is_empty():
			# a family keeps the biases or not, a query or key norm's gain or not, a sink, a
			# router's correction, and a shared expert or not
			var optional := name.ends_with(".bias") or name.ends_with("_norm.weight") or name.ends_with("softmax_offset")
			if optional or name.ends_with("e_score_correction_bias") or ".mlp.shared_expert" in name:
				continue
			push_error("the archive does not keep %s" % name)
			return
		var key := "%s#%d" % [found[0]["name"], found[1]]
		if by_entry.has(key):
			var first: String = by_entry[key]
			_weights[name] = _weights[first]  # tied: read the embedding's buffer, not a second one
			if _levels_of.has(first):
				_levels_of[name] = _levels_of[first]
			continue
		var pages := _pages(kept)
		var numel := _numel(pages)
		if pages["codec"] == "passthrough":
			# a whole number of words: the last of an odd number of halves shares its word with
			# two bytes the tensor does not have, and a device may read nothing of a word that
			# runs past what the buffer holds
			var plain := _payload_bytes.slice(_at(pages, "weights"), _at(pages, "weights") + 2 * numel)
			@warning_ignore("integer_division")
			plain.resize((plain.size() + 3) / 4 * 4)
			_weights[name] = _buffer(plain)
		else:
			@warning_ignore("integer_division")
			var bytes := (2 * numel + 7) / 8 * 8
			var evaluate := residency == "equations" and name.begins_with("layers.")
			if residency == "pages" and _readable_as_pages(name, pages):
				# read from its pages: only the levels of them are made, once, and the tensor is
				# never expanded. A level is the float16 the decode would write where a coordinate
				# names it, so a kernel that takes a weight from here multiplies what it would
				# have read
				var room := _levels_bytes(pages)
				held_bytes += room
				_weights[name] = _buffer(_zeros(room))
				var levels_step := _levels_step(pages, _weights[name], 0)
				if levels_step == null:
					return  # refused, and the log says why
				to_decode.append(levels_step)
				_levels_of[name] = [_weights[name], int(pages["meta"]["bits"]), _shift_of(int(pages["meta"]["page_size"])), _at(pages, "packed_idx")]
			elif not evaluate:
				held_bytes += bytes
				_weights[name] = _buffer(_zeros(bytes))
				var step := _decode_step(pages, _weights[name], 0)
				if step == null:
					return  # refused, and the log says why
				to_decode.append(step)
			else:
				# a place a step evaluates the tensor into: one a kind of tensor, shared by the layers
				var role := name.replace("layers.%d." % int(name.split(".")[1]), "layers.")
				if not _scratch_steps.has(role):
					_scratch_steps[role] = {"buffer": _buffer(_zeros(bytes)), "layers": {}}
				_weights[name] = _scratch_steps[role]["buffer"]
				var scratch_step := _decode_step(pages, _weights[name], 0)
				if scratch_step == null:
					return  # refused, and the log says why
				_scratch_steps[role]["layers"][name.split(".")[1]] = scratch_step
		by_entry[key] = name
	_hold_experts(to_decode)
	for step in to_decode:
		step.ordered = false
	_run(to_decode)
	# a router's correction is what the experts are chosen by. It is decoded into half like every
	# other weight, and held again as it was decoded, in float: a kernel that read the halves as
	# floats would take two of them for one number.
	for name in _weights:
		if name.ends_with("mlp.gate.e_score_correction_bias"):
			var count := _numel(_pages(_names.get(name, name)))
			var halves := device.buffer_get_data(_weights[name], 0, 2 * count)
			var exact := PackedFloat32Array()
			for index in range(count):
				exact.append(halves.decode_half(2 * index))
			_corrections[name] = _buffer(exact.to_byte_array())


## The experts of each layer. Under "pages", where every expert of a layer is a page-coded tensor
## the matrix kernels read, they stay where they lie in the archive: one buffer a layer holds the
## levels of all their pages, each tensor's on a multiple of 8 bytes as its own length pads it,
## and three tables a layer (gate, up, down) say of every expert where its coordinates begin in
## the payload, where its levels begin in the buffer, and how wide its pages are. Otherwise they
## are side by side in float16: their gates and ups in one buffer, an expert's gate over its up,
## and their downs in another. The decodes go among `to_decode`, each told the byte it writes at.
func _hold_experts(to_decode: Array[Step]) -> void:
	var hidden := int(shape["hidden"])
	for layer in range(int(shape["layers"])):
		_expert_weights.append([])
		_expert_pages.append({})
	for layer in range(int(shape["layers"])):
		var mixture: Dictionary = shape["experts"][layer]
		if mixture.is_empty():
			continue
		var at := "layers.%d." % layer
		var count := int(mixture["count"])
		var width := int(mixture["intermediate"])
		if residency == "pages":
			var datas: Array = []  # [a tensor's name, its pages, which of the three matrices]
			var every := true
			for index in range(count):
				for part in ["gate", "up", "down"]:
					var end := "%smlp.experts.%d.%s_proj.weight" % [at, index, part]
					var pages := _pages(_names[end])
					datas.append([end, pages, part])
					every = every and _readable_as_pages(end, pages)
			if every:
				var total := 0
				for entry in datas:
					total += _levels_bytes(entry[1])
				var levels := _buffer(_zeros(total))
				held_bytes += total + 16 * datas.size()
				var words := {}  # which of the three matrices -> the four words of its table an expert
				var at_byte := 0
				for entry in datas:
					var pages: Dictionary = entry[1]
					var step := _levels_step(pages, levels, at_byte)
					if step == null:
						return  # refused, and the log says why
					to_decode.append(step)
					# where the kernel reads each expert's pages from: the byte its coordinates
					# begin at in the payload, the byte its levels begin at in the buffer, and
					# how wide its pages are
					var part: String = entry[2]
					var table_words: Array = words.get(part, [])
					table_words.append_array([_at(pages, "packed_idx"), at_byte,
							int(pages["meta"]["bits"]), _shift_of(int(pages["meta"]["page_size"]))])
					words[part] = table_words
					at_byte += _levels_bytes(pages)
				var tables := {}
				for part in words:
					tables[part] = _buffer(_words(words[part]))
				_expert_pages[layer] = {"levels": levels, "tables": tables}
				continue
		var gate_up := count * 2 * width * hidden * 2
		var down := count * hidden * width * 2
		held_bytes += gate_up + down
		_expert_weights[layer] = [_buffer(_zeros(gate_up)), _buffer(_zeros(down))]
		for index in range(count):
			for part in ["gate", "up", "down"]:
				var pages := _pages(_names["%smlp.experts.%d.%s_proj.weight" % [at, index, part]])
				var target: RID = _expert_weights[layer][1 if part == "down" else 0]
				var at_byte := index * hidden * width * 2  # a down alone
				if part != "down":
					# a gate over its up, in the order of the experts
					at_byte = (index * 2 * width + (width if part == "up" else 0)) * hidden * 2
				var step := _decode_step(pages, target, at_byte)
				if step == null:
					return  # refused, and the log says why
				to_decode.append(step)


## The tensors a layer is made of, by the ends of their names: its weights, and the biases and the
## query and key norms the archive may or may not keep. An expert's matrices are not among them:
## a layer's experts are read together, into buffers of their own.
func _layer_tensors(layer: int) -> Array[String]:
	var at := "layers.%d." % layer
	var names: Array[String] = [at + "input_layernorm.weight", at + "post_attention_layernorm.weight"]
	if shape["plan"][layer]["attention"] == LINEAR:
		# a linear-attention layer: four matrices, its convolution, its decay and its step, a
		# norm, and its way out
		var inner := at + "linear_attn."
		for part in ["in_proj_qkv.weight", "in_proj_z.weight", "in_proj_b.weight", "in_proj_a.weight", "conv1d.weight", "A_log", "dt_bias", "norm.weight", "out_proj.weight"]:
			names.append(inner + part)
	else:
		if shape["fused"]:
			names.append(at + "self_attn.qkv_proj.weight")
		else:
			for part in ["q", "k", "v"]:
				names.append(at + "self_attn.%s_proj.bias" % part)
				names.append(at + "self_attn.%s_proj.weight" % part)
		names.append(at + "self_attn.o_proj.weight")
		names.append(at + "self_attn.o_proj.bias")
		names.append(at + "self_attn.q_norm.weight")
		names.append(at + "self_attn.k_norm.weight")
		names.append(at + "self_attn.softmax_offset")
	var mixture: Dictionary = shape["experts"][layer]
	if not mixture.is_empty():
		names.append(at + "mlp.gate.weight")
		names.append(at + "mlp.gate.e_score_correction_bias")
		names.append(at + "mlp.shared_expert_gate.weight")
		if mixture["shared_at"] != "":
			var every: String = mixture["shared_at"].trim_suffix(".")
			for part in ["gate", "up", "down"]:
				names.append("%s.%s_proj.weight" % [every, part])
				names.append("%s.%s_proj.bias" % [every, part])
		return names
	if shape["fused_feed"]:
		names.append(at + "mlp.gate_up_proj.weight")
	else:
		for part in ["gate", "up"]:
			names.append(at + "mlp.%s_proj.weight" % part)
			names.append(at + "mlp.%s_proj.bias" % part)
	names.append(at + "mlp.down_proj.weight")
	names.append(at + "mlp.down_proj.bias")
	return names


## The dispatch that writes a tensor's page equations into `out` as float16, from the byte `out_at`.
## A page of the entropy levels is not one of a curve: it has no width in bits, and its metadata
## says how its pages are cut into segments of one stream.
func _decode_step(pages: Dictionary, out: RID, out_at: int) -> Step:
	var codec: String = pages["codec"]
	var meta: Dictionary = pages["meta"]
	var numel := _numel(pages)
	if codec == "passthrough":
		@warning_ignore("integer_division")
		var words := (numel + 1) / 2
		return _step("decode_passthrough", [_payload, out], [words, _at(pages, "weights"), out_at], (words + 63) / 64)
	if codec == "entropy_levels":
		@warning_ignore("integer_division")
		var page_len := int(meta["page_size"])
		var num_pages := int(meta["num_pages"])
		var per_segment := int(meta["pages_per_segment"])
		var segments := (num_pages + per_segment - 1) / per_segment
		return _step(
			"decode_entropy_levels",
			[_payload, out, _huffman(pages)],
			[num_pages * page_len, page_len, per_segment, segments, _at(pages, "stream"), _at(pages, "segment_offsets"),
			_at(pages, "scale"), _at(pages, "centroids"), 192 * 4, _longest_code, out_at],
			(segments + 63) / 64
		)
	var page_len := int(meta["page_size"])
	var num_pages := int(meta["num_pages"])
	var bits := int(meta["bits"])
	var axis: RID = _axis[bits]
	if codec == "spline_quantile":
		var words := _spline_words(pages, out_at)
		words.append(0)  # the weights written, not the levels alone
		return _step("decode_spline_quantile", [_payload, out, axis], words, num_pages)
	if codec == "quantile_curve":
		var slots := num_pages * page_len
		@warning_ignore("integer_division")
		return _step(
			"decode_quantile_curve",
			[_payload, out, axis],
			[(slots + 1) / 2, slots, page_len, bits, int(meta["degree"]) + 1, _at(pages, "coeffs"), _at(pages, "packed_idx"), out_at, 0],
			(slots + 127) / 128
		)
	push_error("the shaders do not read pages of %s" % codec)
	return null


## The words a spline decoder takes, out to the byte it writes at: where its knot values lie, or,
## where the blob keeps a page curve record in y_knots' place, where the records, the curve
## templates and their step exponents lie and how wide a record's fields are, so the kernel reads
## knots as ever either way.
func _spline_words(pages: Dictionary, out_at: int) -> Array:
	var meta: Dictionary = pages["meta"]
	var page_len := int(meta["page_size"])
	var num_pages := int(meta["num_pages"])
	var bits := int(meta["bits"])
	var recorded: bool = meta.has("curve_record")
	var rec_bits := int(meta["curve_record"]) if recorded else 0
	var curve_bits := _shift_of(int(pages["arrays"]["curve_templates"]["shape"][0])) if recorded else 0
	var words: Array = [num_pages * page_len, page_len, num_pages, bits, int(meta["num_knots"]), 1 << bits,
			_at(pages, "x_knots"), 0 if recorded else _at(pages, "y_knots"), _at(pages, "packed_idx"), out_at]
	@warning_ignore("integer_division")
	words.append_array([
		_at(pages, "knot_records") if recorded else 0, rec_bits,
		_at(pages, "curve_templates") if recorded else 0, _at(pages, "curve_steps") if recorded else 0,
		curve_bits, (rec_bits - 25 - curve_bits) / 6,
	])
	return words


## The dispatch that writes a page-coded tensor's levels alone, float16 two to a word, from the
## byte `out_at`: a level is the float16 the decode would write where a coordinate names it, so
## a kernel that takes a weight from its page's level multiplies what the decode would have
## written. One workgroup a page, in either kernel.
func _levels_step(pages: Dictionary, out: RID, out_at: int) -> Step:
	var meta: Dictionary = pages["meta"]
	var bits := int(meta["bits"])
	var axis: RID = _axis[bits]
	var codec: String = pages["codec"]
	if codec == "spline_quantile":
		if meta.has("curve_record"):
			# a thread a page: the other kernel gives a page a workgroup, for the weights it writes.
			# Its words, without those of the weights: the pages, the levels, the knots' places,
			# the output, and the record's
			var all := _spline_words(pages, out_at)
			@warning_ignore("integer_division")
			return _step("levels_spline_record", [_payload, out, axis],
					[all[2], all[5], all[6], all[9], all[10], all[11], all[12], all[13], all[14], all[15]], (int(meta["num_pages"]) + 63) / 64)
		var words := _spline_words(pages, out_at)
		words.append(1)
		return _step("decode_spline_quantile", [_payload, out, axis], words, int(meta["num_pages"]))
	if codec == "quantile_curve":
		# a workgroup a page here, where writing the weights is a workgroup 128 slots of them
		var page_len := int(meta["page_size"])
		var num_pages := int(meta["num_pages"])
		var slots := num_pages * page_len
		@warning_ignore("integer_division")
		return _step(
			"decode_quantile_curve",
			[_payload, out, axis],
			[(slots + 1) / 2, slots, page_len, bits, int(meta["degree"]) + 1, _at(pages, "coeffs"), _at(pages, "packed_idx"), out_at, 1],
			num_pages
		)
	push_error("the page decoders write no levels for %s" % codec)
	return null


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
		# no buffer where the model has none: bound to one of no use, which the kernel does not read
		uniform.add_id(_dummy if rid == null or not rid.is_valid() else rid)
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
	var embedding: Array = _levels_of.get("embed_tokens.weight", [])
	if embedding.is_empty():
		steps.append(_step("embed", [_params, _tokens, _weights["embed_tokens.weight"], _x], [hidden], rows))
	else:
		# the rows the tokens name are read from the embedding's pages: bindings 4 and 5 are
		# nothing the kernel takes, bound to a buffer of no use as every binding of a set must be
		steps.append(_step("embed_pages", [_params, _tokens, _payload, _x, null, null, embedding[0]],
				[hidden, int(_pages(_names["embed_tokens.weight"])["shape"][0]), embedding[1], embedding[2], embedding[3], 0], rows))
	var kernel := "linear16" if wide else "linear"
	for layer in range(int(shape["layers"])):
		_layer(steps, layer, kernel, rows)
	if head:
		_norm(steps, shape["norm"], rows)
		steps.append(_linear(kernel, _normed, "lm_head.weight", _logits, hidden, int(shape["vocab"]), _bias("lm_head.bias"), false))
	return steps


## A tensor's buffer, or null when the model has no such tensor, as a Llama has no attention bias.
func _w(name: String) -> Variant:
	return _weights.get(name)


## The name of a bias the archive keeps, or "": a family has them or has them not.
func _bias(name: String) -> String:
	return name if _weights.has(name) else ""


## `width` floats of each of the `rows` rows of `source`, from `skip` into the row, into `target`:
## where a kernel that binds whole buffers reads the keys of a fused row, or its up. `params` is
## the block the rows are read from: the counted one where the rows are slots.
func _slice(params: RID, source: RID, target: RID, width: int, stride: int, skip: int, rows: int) -> Step:
	return _step("slice", [params, source, target], [width, stride, skip], (width + 63) / 64, rows)


func _linear(kernel: String, x: RID, weight: String, y: RID, inputs: int, outputs: int, bias: String, residual: bool = false) -> Step:
	var held: Array = _levels_of.get(weight, [])
	if not held.is_empty():
		# the tensor is read from its pages: its coordinates bound where they lie in the payload,
		# its levels in a buffer of their own
		return _pages_matrix(kernel, _params, x, y, inputs, outputs, bias, residual, held[0], 0, held[1], held[2], held[3], RID(), 0, 0, 1)
	return _matrix(kernel, _params, x, _weights[weight], y, inputs, outputs, bias, residual, 0, 0, 1)


## A step that needs nothing the dispatch before it wrote, and is left to run alongside it.
func _alongside(step: Step) -> Step:
	step.ordered = false
	return step


## One matrix over `x`: a tensor's, each row of `y` a token's; or where `select` is not 0, an
## expert's out of `matrix`, each row of `y` a slot that chose its own. The residual is what `y`
## holds already, read through y's own binding. `select` is the words one
## expert's matrix takes, and `per_row` the slots a row of x has: a token's row goes to each of
## the experts it chose, and a slot's own row, an activation, to one. `params` is the block the
## rows are read from, and the list is launched over `groups` rows of blocks.
func _matrix(
	kernel: String, params: RID, x: RID, matrix: RID, y: RID, inputs: int, outputs: int, bias: String, residual: bool,
	select: int, per_row: int, groups: int
) -> Step:
	var flags := (1 if bias != "" else 0) | (2 if residual else 0)
	return _step(
		kernel,
		[params, x, matrix, y, _w(bias), _chosen],
		[inputs, outputs, inputs, outputs, flags, select, per_row],
		# a wave of 64 threads takes WAVE_OUTPUTS outputs, a token's kernel and a chunk's alike
		(outputs + WAVE_OUTPUTS - 1) / WAVE_OUTPUTS,
		groups
	)


## One matrix over `x` read from its pages, `linear_pages` or `linear16_pages`: the tensor's
## coordinates bound where they lie in the payload, at the byte `idx_at`, and a weight the level
## its page keeps, the levels in `levels` from the byte `levels_at`. Where `table` is a real
## buffer, each row of `y` is a slot that reads the pages of the expert it chose out of it
## instead, `select` saying only that one is bound, and the push's own page words are not read.
func _pages_matrix(
	kernel: String, params: RID, x: RID, y: RID, inputs: int, outputs: int, bias: String, residual: bool,
	levels: RID, levels_at: int, bits: int, page_shift: int, idx_at: int, table: RID, select: int, per_row: int, groups: int
) -> Step:
	var flags := (1 if bias != "" else 0) | (2 if residual else 0)
	return _step(
		kernel + "_pages",
		[params, x, _payload, y, _w(bias), _chosen, levels, table],
		[inputs, outputs, inputs, outputs, flags, select, per_row, bits, page_shift, idx_at, levels_at],
		# a wave of 64 threads takes WAVE_OUTPUTS outputs, a token's kernel and a chunk's alike
		(outputs + WAVE_OUTPUTS - 1) / WAVE_OUTPUTS,
		groups
	)


## One matrix of a layer's experts over `x`, each row of `y` a slot that reads the pages of the
## expert it chose through `table`: the layer's levels are bound beside the payload, and the
## push's own page words say nothing, the kernel taking every slot's from the table.
func _slots_matrix(
	kernel: String, params: RID, x: RID, y: RID, inputs: int, outputs: int, per_row: int, groups: int, table: RID, levels: RID
) -> Step:
	return _pages_matrix(kernel, params, x, y, inputs, outputs, "", false, levels, 0, 0, 0, 0, table, 1, per_row, groups)


## A block of parameters whose second word says `slots` rows, for a kernel that takes the number
## from its first buffer and is run over slots rather than tokens.
func _counted(slots: int) -> RID:
	if not _counts.has(slots):
		_counts[slots] = _buffer(_words([0, slots, 0, 0, 0, 0, 0, 0]))
	return _counts[slots]


static func _words(values: Array) -> PackedByteArray:
	var bytes := StreamPeerBuffer.new()
	bytes.big_endian = false
	for value in values:
		bytes.put_32(int(value))
	return bytes.data_array


func _layer(steps: Array[Step], layer: int, kernel: String, rows: int) -> void:
	var at := "layers.%d." % layer
	var first := true
	for role in _scratch_steps:
		if _scratch_steps[role]["layers"].has(str(layer)):
			var decode: Step = _scratch_steps[role]["layers"][str(layer)]
			# the first waits for the layer before, whose kernels read these buffers; the others
			# write their own and run alongside it, and the norm after them waits for them all
			decode.ordered = first
			first = false
			steps.append(decode)
	_norm(steps, at + "input_layernorm.weight", rows)
	if shape["plan"][layer]["attention"] == LINEAR:
		_linear_attention(steps, layer, kernel, rows)
	else:
		_attend(steps, layer, kernel, rows)
	_norm(steps, at + "post_attention_layernorm.weight", rows)
	if not shape["experts"][layer].is_empty():
		_mixture(steps, layer, kernel, rows)
		return
	var hidden := int(shape["hidden"])
	var intermediate := int(shape["intermediate"])
	if shape["fused_feed"]:
		# a row of the one output is the gate, then the up
		steps.append(_linear(kernel, _normed, at + "mlp.gate_up_proj.weight", _gate_up, hidden, 2 * intermediate, "", false))
		steps.append(_slice(_params, _gate_up, _gate, intermediate, 2 * intermediate, 0, rows))
		steps.append(_slice(_params, _gate_up, _up, intermediate, 2 * intermediate, intermediate, rows))
	else:
		for which in [["gate", _gate], ["up", _up]]:
			steps.append(_linear(kernel, _normed, at + "mlp.%s_proj.weight" % which[0], which[1], hidden, intermediate, _bias(at + "mlp.%s_proj.bias" % which[0]), false))
	steps.append(_step("swiglu", [_params, _up, _gate], [intermediate], (intermediate + 63) / 64, rows))
	steps.append(_linear(kernel, _gate, at + "mlp.down_proj.weight", _x, intermediate, hidden, _bias(at + "mlp.down_proj.bias"), true))


## An RMSNorm of the hidden state over `rows` rows, onto the normalised buffer, by `gain`: which a
## family may add one to before it multiplies by it, as Qwen3.5 does everywhere it normalises.
func _norm(steps: Array[Step], gain: String, rows: int) -> void:
	var hidden := int(shape["hidden"])
	steps.append(_step("rmsnorm", [_params, _x, _w(gain), _normed], [hidden, hidden, _bits(shape["eps"]), 1 if shape["plus_one"] else 0], rows))


## The attention of a layer over the cache: its queries, keys and values, normalised and turned
## where the layer does, the keys and values into the cache, every row against all that came
## before it, and the output, under a gate where the family keeps one, onto the residual.
func _attend(steps: Array[Step], layer: int, kernel: String, rows: int) -> void:
	var hidden := int(shape["hidden"])
	var heads := int(shape["heads"])
	var head_dim := int(shape["head_dim"])
	var q_width := int(shape["q_width"])
	var kv_width := int(shape["kv_width"])
	var at := "layers.%d." % layer
	if shape["fused"]:
		# a row of the one output is the queries, then the keys, then the values: each comes out into
		# a buffer of its own, where the next kernels read rows at their own stride
		var fused := q_width + 2 * kv_width
		steps.append(_linear(kernel, _normed, at + "self_attn.qkv_proj.weight", _qkv, hidden, fused, "", false))
		steps.append(_slice(_params, _qkv, _q, q_width, fused, 0, rows))
		steps.append(_slice(_params, _qkv, _k, kv_width, fused, q_width, rows))
		steps.append(_slice(_params, _qkv, _v, kv_width, fused, q_width + kv_width, rows))
	elif shape["gated"]:
		# the query matrix makes a head's queries and, after them, a gate of its own. A head's
		# queries are not one run of the row: each is the first half of what the matrix made for
		# that head, so a row of the head's width is cut for every head of every row, and the
		# gate is read where the matrix left it
		steps.append(_linear(kernel, _normed, at + "self_attn.q_proj.weight", _qg, hidden, 2 * q_width, "", false))
		steps.append(_slice(_counted(rows * heads), _qg, _q, head_dim, 2 * head_dim, 0, rows * heads))
		# the keys and the values need nothing the queries or their cutting wrote
		for which in [["k", _k, kv_width], ["v", _v, kv_width]]:
			steps.append(_alongside(_linear(kernel, _normed, at + "self_attn.%s_proj.weight" % which[0], which[1], hidden, which[2], _bias(at + "self_attn.%s_proj.bias" % which[0]), false)))
	else:
		# the keys and the values need nothing the queries wrote, so each runs alongside the
		# dispatch before it: small matrices alone leave most of the device idle
		for index in 3:
			var which: Array = [["q", _q, q_width], ["k", _k, kv_width], ["v", _v, kv_width]][index]
			var step := _linear(kernel, _normed, at + "self_attn.%s_proj.weight" % which[0], which[1], hidden, which[2], _bias(at + "self_attn.%s_proj.bias" % which[0]), false)
			step.ordered = index == 0
			steps.append(step)
	var queries := _q  # what the rotary kernel turns, and what it writes into the cache
	var keys := _k
	if shape["qk_norm"]:
		# a head at a time, over their own coordinates, before anything is turned. Into buffers of
		# their own: a kernel that wrote over what it read would have one buffer bound as read-only
		# and as writable at once, which Vulkan leaves undefined, and a device may then read what was
		# written: Godot's did, and gave another answer every run.
		for pair in [[_q, heads, _qn, "q"], [_k, shape["kv_heads"], _kn, "k"]]:
			var gain: Variant = _w(at + "self_attn.%s_norm.weight" % pair[3])
			steps.append(_step("rmsnorm", [_params, pair[0], _ones if gain == null else gain, pair[2]], [head_dim, head_dim, _bits(shape["eps"]), 1 if shape["plus_one"] else 0], pair[1] * rows))
		queries = _qn
		keys = _kn
	var plan: Dictionary = shape["plan"][layer]
	var table: RID = _dummy  # bound by a layer that turns nothing, and never read
	var turned := 0
	if plan["rope"] >= 0:
		table = _ropes[plan["rope"]]
		turned = shape["ropes"][plan["rope"]][1]
	steps.append(_step(
		"rope",
		[_params, queries, keys, _v, _qrot, _cache_k[layer], _cache_v[layer], table],
		[heads, shape["kv_heads"], head_dim, kv_width, turned, 0, 0],
		heads, rows
	))
	# a head's learned logit stands in the softmax as one more score, where the model keeps one
	var sinks: Variant = _w(at + "self_attn.softmax_offset")
	steps.append(_step(
		"attention",
		[_params, _qrot, _cache_k[layer], _cache_v[layer], _scores, _attn, _no_sink if sinks == null else sinks],
		[heads, shape["kv_heads"], head_dim, kv_width, max_positions, _bits(pow(head_dim, -0.5)), plan["window"], 0 if sinks == null else 1],
		heads, rows
	))
	if shape["gated"]:
		# each coordinate of the output under the sigmoid of the gate its head made
		steps.append(_step("gate", [_params, _attn, _qg], [heads, head_dim], (q_width + 63) / 64, rows))
	steps.append(_linear(kernel, _attn, at + "self_attn.o_proj.weight", _x, q_width, hidden, _bias(at + "self_attn.o_proj.bias"), true))


## The linear attention of a layer, Qwen3.5's: four matrices over the rows, the queries, keys and
## values through the layer's convolution, the gated delta rule over the state the layer keeps,
## its norm under the gate of its own, and out onto the residual.
func _linear_attention(steps: Array[Step], layer: int, kernel: String, rows: int) -> void:
	var hidden := int(shape["hidden"])
	var w: Dictionary = shape["delta"]
	var inner := "layers.%d.linear_attn." % layer
	var conv_width := int(w["conv_width"])
	var value_width := int(w["value_width"])
	var value_heads := int(w["value_heads"])
	var place: int = shape["plan"][layer]["linear"]  # where this layer's states are, among the linear-attention layers'
	steps.append(_linear(kernel, _normed, inner + "in_proj_qkv.weight", _mixed, hidden, conv_width, "", false))
	steps.append(_step("conv", [_params, _mixed, _conv_state[place], _conv_out, _w(inner + "conv1d.weight")], [conv_width, int(w["kernel"])], (conv_width + 63) / 64))
	steps.append(_linear(kernel, _normed, inner + "in_proj_z.weight", _dz, hidden, value_width, "", false))
	# the two small matrices of the gate need nothing the convolution wrote, and run alongside the
	# dispatch before them
	steps.append(_alongside(_linear(kernel, _normed, inner + "in_proj_b.weight", _db, hidden, value_heads, "", false)))
	steps.append(_alongside(_linear(kernel, _normed, inner + "in_proj_a.weight", _da, hidden, value_heads, "", false)))
	steps.append(_step(
			"delta",
			[_params, _conv_out, _db, _da, _w(inner + "A_log"), _w(inner + "dt_bias"), _delta_state[place], _core],
			[int(w["key_heads"]), int(w["key_dim"]), value_heads, int(w["value_dim"]), conv_width, _bits(pow(int(w["key_dim"]), -0.5))],
			(value_width + 63) / 64
	))
	steps.append(_step("gnorm", [_params, _core, _dz, _w(inner + "norm.weight"), _normed_core], [int(w["value_dim"]), value_width, _bits(shape["eps"])], value_heads, rows))
	steps.append(_linear(kernel, _normed_core, inner + "out_proj.weight", _x, value_width, hidden, "", true))


## The MLP of a layer of a mixture: a row's token goes to the experts its router picks, each
## under its weight, beside the expert every token goes to, where the model has one.
func _mixture(steps: Array[Step], layer: int, kernel: String, rows: int) -> void:
	var hidden := int(shape["hidden"])
	var mixture: Dictionary = shape["experts"][layer]
	var at := "layers.%d." % layer
	var taken := int(mixture["taken"])
	var width := int(mixture["intermediate"])
	var slots := rows * taken
	var counted := _counted(slots)  # what runs over slots takes their number from its first buffer
	steps.append(_linear(kernel, _normed, at + "mlp.gate.weight", _router, hidden, int(mixture["count"]), "", false))
	var correction: Variant = _corrections.get(at + "mlp.gate.e_score_correction_bias")
	var way := (1 if mixture["sigmoid"] else 0) | (2 if mixture["normalise"] else 0) | (4 if mixture["epsilon"] else 0)
	steps.append(_step(
		"route",
		[_params, _router, _no_correction if correction == null else correction, _chosen, _routing],
		[int(mixture["count"]), taken, way, int(mixture["groups"]), int(mixture["keep"]), _bits(float(mixture["scale"]))],
		1,
		rows
	))
	# a slot: its expert's gate and up, what they make, and its expert's down
	var pages: Dictionary = _expert_pages[layer]
	if not pages.is_empty():
		# each read from the pages of the expert the slot chose: the gate into the buffer the
		# activation comes out by, and the up into one beside it, with nothing to cut out after
		steps.append(_slots_matrix("linear", _params, _normed, _expert_act, hidden, width, taken, slots, pages["tables"]["gate"], pages["levels"]))
		steps.append(_alongside(_slots_matrix("linear", _params, _normed, _expert_up, hidden, width, taken, slots, pages["tables"]["up"], pages["levels"])))
		steps.append(_step("swiglu", [counted, _expert_up, _expert_act], [width], (width + 63) / 64, slots))
		# each slot's activation is a row of x of its own, read by its own expert: a row has one slot
		steps.append(_slots_matrix("linear", counted, _expert_act, _expert_out, width, hidden, 1, slots, pages["tables"]["down"], pages["levels"]))
	else:
		steps.append(_matrix("linear", _params, _normed, _expert_weights[layer][0], _expert_feed, hidden, 2 * width, "", false, width * hidden, taken, slots))
		steps.append(_slice(counted, _expert_feed, _expert_act, width, 2 * width, 0, slots))
		steps.append(_slice(counted, _expert_feed, _expert_up, width, 2 * width, width, slots))
		steps.append(_step("swiglu", [counted, _expert_up, _expert_act], [width], (width + 63) / 64, slots))
		# each slot's activation is a row of x of its own, read by its own expert: a row has one slot
		@warning_ignore("integer_division")
		steps.append(_matrix("linear", counted, _expert_act, _expert_weights[layer][1], _expert_out, width, hidden, "", false, hidden * width / 2, 1, slots))
	# the expert every token goes to
	var summed := 0
	var shared := int(mixture["shared"])
	if shared > 0:
		var every: String = mixture["shared_at"]  # the tree of the expert, as layers.0.mlp.shared_expert
		for part in ["gate", "up"]:
			steps.append(_linear(
				kernel, _normed, "%s.%s_proj.weight" % [every, part], _gate if part == "gate" else _up, hidden, shared,
				_bias("%s.%s_proj.bias" % [every, part]), false
			))
		steps.append(_step("swiglu", [_params, _up, _gate], [shared], (shared + 63) / 64, rows))
		steps.append(_linear(kernel, _gate, every + ".down_proj.weight", _shared_out, shared, hidden, _bias(every + ".down_proj.bias"), false))
		summed |= 1
		if mixture["gated"]:
			steps.append(_linear(kernel, _normed, at + "mlp.shared_expert_gate.weight", _shared_logit, hidden, 1, "", false))
			summed |= 2
	steps.append(_step(
		"moe_sum",
		[_params, _expert_out, _routing, _shared_out, _shared_logit, _x],
		[hidden, taken, summed],
		(hidden + 63) / 64,
		rows
	))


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
	# nothing held in what a linear-attention layer keeps, where the cache needs no clearing: its
	# positions say what was never written
	for rid in _conv_state:
		device.buffer_clear(rid, 0, _conv_bytes)
	for rid in _delta_state:
		device.buffer_clear(rid, 0, _state_bytes)


func _place(position: int, chunk: PackedInt32Array, length := 0) -> void:
	_write_params([position, chunk.size(), length, 0, 0])
	var tokens := PackedInt32Array()
	tokens.resize(ROWS)
	for i in range(chunk.size()):
		tokens[i] = chunk[i]
	device.buffer_update(_tokens, 0, 4 * ROWS, tokens.to_byte_array())


## The parameters block the kernels read: the position, the rows, the prompt's length, and the step
## the sampler is seeded by.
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
