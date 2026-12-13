extends SceneTree
## Loads an archive and generates from it, with no window of its own beyond the one Godot opens:
##
##     godot --path examples/godot --script res://tests/run_model.gd -- --archive MODEL.waeq
##             --prompt "Hello" --tokens 32 [--residency weights|equations] [--temperature 0.8 --top-k 20 --seed 7]
##             [--ids 1,5,7: the prompt as ids, where the archive's tokenizer is not one this reads]
##             [--logits: the prompt's logits instead of a generation, a row a token]
##
## Prints one line of JSON: the ids generated and the text, or the logits, to compare with waeq's
## own runtime.
## Godot in headless mode has no rendering device, so this needs a display.


func _init() -> void:
	var archive := ""
	var prompt := "The capital of France is"
	var tokens := 32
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
	if "--logits" in args:
		print("RESULT " + JSON.stringify({"logits": model.logits(prompt_ids), "vocab": model.shape["vocab"]}))
		model.close()
		device.free()
		quit()
		return
	model.set_sampling(temperature, top_k, seed)
	var out := model.generate(prompt_ids, tokens)
	var done := Time.get_ticks_msec()
	print("RESULT " + JSON.stringify({
		"device": device.get_device_name(),
		"load_ms": loaded - started,
		"ms_a_token": float(done - loaded) / tokens,
		"held_bytes": model.held_bytes,
		"residency": residency,
		"sampling": [temperature, top_k, seed],
		"prompt_ids": prompt_ids,
		"ids": out,
		"text": model.tokenizer.decode(out.slice(prompt_ids.size(), out.size())) if model.tokenizer != null else "",
	}))
	model.close()
	device.free()
	quit(0)
