extends Control
## A window with a prompt in it and a model behind it: type, press generate, and watch the tokens
## come as the device makes them.
##
##     godot --path examples/godot -- --archive MODEL.waeq [--prompt "Hello" --go]
##                            [--screenshot OUT.png]
##
## `--go` loads the archive and generates on startup. The archive's path can also be typed in.
## `--screenshot` saves what the window shows once that generation ends, and closes.

@onready var _archive: LineEdit = %Archive
@onready var _prompt: LineEdit = %Prompt
@onready var _output: RichTextLabel = %Output
@onready var _status: Label = %Status
@onready var _temperature: SpinBox = %Temperature
@onready var _top_k: SpinBox = %TopK
@onready var _tokens: SpinBox = %Tokens
@onready var _load_button: Button = %Load
@onready var _generate_button: Button = %Generate
@onready var _stop_button: Button = %Stop

var _device: RenderingDevice
var _model: WaeqModel
var _busy := false
var _screenshot := ""


func _ready() -> void:
	var args := OS.get_cmdline_user_args()
	for flag in ["--archive", "--prompt", "--screenshot"]:
		if flag in args:
			var value: String = args[args.find(flag) + 1]
			match flag:
				"--archive": _archive.text = value
				"--prompt": _prompt.text = value
				"--screenshot": _screenshot = value
	_device = RenderingServer.create_local_rendering_device()
	if _device == null:
		_status.text = "No rendering device: this takes Vulkan or Metal, not the compatibility renderer"
		_load_button.disabled = true
		_generate_button.disabled = true
		return
	if "--go" in args and await _load():
		_on_generate_pressed()


func _exit_tree() -> void:
	if _model != null:
		_model.close()
	if _device != null:
		_device.free()


func _on_load_pressed() -> void:
	await _load()


func _load() -> bool:
	if _model != null:
		_model.close()
		_model = null
	_status.text = "Loading %s ..." % _archive.text
	await get_tree().process_frame
	var started := Time.get_ticks_msec()
	_model = WaeqModel.open(_archive.text, _device)
	if _model == null:
		_status.text = "%s is not an archive the shaders run here: the log says why" % _archive.text
		return false
	_status.text = "%d layers, %.1f s to load, %.0f MB of float16 held" % [
		_model.shape["layers"], (Time.get_ticks_msec() - started) / 1000.0, _model.held_bytes / 1e6]
	if _model.tokenizer == null:
		_status.text += ": its tokenizer is not one this reads, so nothing can be typed to it"
	_generate_button.disabled = _model.tokenizer == null
	return true


func _on_generate_pressed() -> void:
	if _busy:
		return
	if _model == null and not await _load():
		return
	if _model.tokenizer == null:
		return
	_busy = true
	_generate_button.disabled = true
	_stop_button.disabled = false
	var prompt := _prompt.text
	var ids: PackedInt32Array = _model.tokenizer.encode(prompt)
	_model.set_sampling(_temperature.value, int(_top_k.value), 7)
	_model.begin(ids)
	var started := Time.get_ticks_msec()
	var generated := PackedInt32Array()
	for i in range(int(_tokens.value)):
		if not _busy:
			break
		generated.append(_model.step())
		# the whole text again a token: a character can sit across two of them
		_output.text = prompt + _model.tokenizer.decode(generated)
		_status.text = "Generating: %d tokens" % generated.size()
		if i % 4 == 3:
			await get_tree().process_frame
	_status.text = "%d tokens, %.1f ms a token" % [
		generated.size(), (Time.get_ticks_msec() - started) / maxf(1.0, generated.size())]
	_busy = false
	_generate_button.disabled = false
	_stop_button.disabled = true
	if _screenshot != "":
		await RenderingServer.frame_post_draw
		get_viewport().get_texture().get_image().save_png(_screenshot)
		get_tree().quit()


func _on_stop_pressed() -> void:
	_busy = false
