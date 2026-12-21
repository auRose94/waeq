extends SceneTree
## Loads an archive and generates from it, with no window of its own beyond the one Godot opens:
##
##     godot --path examples/godot --script res://tests/run_model.gd -- --archive MODEL.waeq
##             --prompt "Hello" --tokens 32 [--residency weights|equations|pages]
##             [--temperature 0.8 --top-k 20 --seed 7]
##             [--ids 1,5,7: the prompt as ids, where the archive's tokenizer is not one this reads]
##             [--logits: the prompt's logits as well, a row a token; with it and no --tokens,
##              it scores and quits]
##
## Prints one line of JSON: what it generated and its text, and the logits where --logits asks
## for them (the text is left out there), to compare with waeq's own runtime. Godot in headless
## mode has no rendering device, so anything that runs the model needs a display.


func _init() -> void:
	var archive := ""
	var prompt := "The capital of France is"
	var tokens := 0
	var residency := "weights"
	var temperature := 0.0
	var top_k := 0
	var seed := 0
	var ids := ""
	var args := OS.get_cmdline_user_args()
	for i in range(args.size() - 1):
		match args[i]:
			"--archive": archive = args[i + 1]
			"--prompt": prompt = args[i + 1]
			"--tokens": tokens = int(args[i + 1])
			"--residency": residency = args[i + 1]
			"--temperature": temperature = float(args[i + 1])
			"--top-k": top_k = int(args[i + 1])
			"--seed": seed = int(args[i + 1])
			"--ids": ids = args[i + 1]
	var started := Time.get_ticks_msec()
	var device: RenderingDevice = RenderingServer.create_local_rendering_device()
	if device == null:
		print("RESULT " + JSON.stringify({"error": "no rendering device: Godot needs a display for compute"}))
		quit(2)
		return
	var model := WaeqModel.open(archive, device, residency)
	var loaded := Time.get_ticks_msec()
	if model == null:
		print("RESULT " + JSON.stringify({"error": "not read, or a model these shaders do not run: the log says why"}))
		quit(2)
		return
	var prompt_ids: PackedInt32Array = []
	for id in ids.split(",", false):
		prompt_ids.append(int(id))
	if prompt_ids.is_empty():
		prompt_ids = model.tokenizer.encode(prompt) if model.tokenizer != null else PackedInt32Array([1, 5, 7, 8, 9, 3, 12])
	# both asked for, both done in the one window: the generation first, since scoring the prompt
	# begins a prompt of its own
	var out := PackedInt32Array()
	if tokens > 0:
		model.set_sampling(temperature, top_k, seed)
		out = model.generate(prompt_ids, tokens)
	var done := Time.get_ticks_msec()
	var result := {"device": device.get_device_name(), "residency": residency, "held_bytes": model.held_bytes}
	if "--logits" in args:
		result["vocab"] = model.shape["vocab"]
		result["logits"] = model.logits(prompt_ids)
	if tokens > 0:
		result["load_ms"] = loaded - started
		result["ms_a_token"] = float(done - loaded) / tokens
		result["sampling"] = [temperature, top_k, seed]
		result["prompt_ids"] = prompt_ids
		result["ids"] = out
		# the decoded text is for a generation alone: a scoring run has the logits to read, and
		# the text can hold a control character as it comes
		if not ("--logits" in args):
			result["text"] = model.tokenizer.decode(out.slice(prompt_ids.size(), out.size())) if model.tokenizer != null else ""
	print("RESULT " + JSON.stringify(result))
	model.close()
	device.free()
	quit(0)
