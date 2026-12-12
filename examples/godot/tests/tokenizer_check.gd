extends SceneTree
## The tokenizer of an archive's `tokenizer.json` against the ids transformers gives for the
## strings in tokenizer_cases.json. It needs no rendering device, so it runs headless:
##
##     godot --headless --path examples/godot --script res://tests/tokenizer_check.gd -- --archive MODEL.waeq


func _init() -> void:
	var args := OS.get_cmdline_user_args()
	var archive := args[args.find("--archive") + 1] if "--archive" in args else ""
	var file := FileAccess.open(archive, FileAccess.READ)
	file.get_buffer(8)
	var manifest: Dictionary = JSON.parse_string(file.get_buffer(file.get_64()).get_string_from_utf8())
	var tokenizer := WaeqTokenizer.from_bytes(manifest["tokenizer_files"]["tokenizer.json"])
	if tokenizer == null:
		print("RESULT the archive's tokenizer is not one this reads")
		quit(1)
		return
	var cases: Array = JSON.parse_string(FileAccess.get_file_as_string("res://tests/tokenizer_cases.json"))
	var wrong := 0
	for case in cases:
		var ids := tokenizer.encode(case[1])
		var same := ids == PackedInt32Array(case[0])
		var back := tokenizer.decode(ids)
		if not same or back != case[1]:
			wrong += 1
			print("WRONG %s: got %s, wanted %s, reads back as %s" % [JSON.stringify(case[1]), ids, PackedInt32Array(case[0]), JSON.stringify(back)])
	print("RESULT %d of %d strings encode to transformers' ids and read back to the text" % [cases.size() - wrong, cases.size()])
	quit(1 if wrong else 0)
