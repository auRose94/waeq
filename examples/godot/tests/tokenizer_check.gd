extends SceneTree
## The tokenizer of a `tokenizer.json` against ids known to be right, and its NFC.
## It needs no rendering device, so it runs headless:
##
##     godot --headless --path examples/godot --script res://tests/tokenizer_check.gd -- --archive MODEL.waeq [--cases FILE]
##     godot --headless --path examples/godot --script res://tests/tokenizer_check.gd -- --tokenizer tokenizer.json --cases FILE
##     godot --headless --path examples/godot --script res://tests/tokenizer_check.gd -- --compose FILE --out FILE
##
## The cases are a JSON list of {"text": ..., "ids": [...], "alone": [...], "read": ...}: what a
## text encodes to with the special tokens its template lays round it, and without them, and
## what the first read back as with those left out. The ones in this folder are the Qwen2.5
## tokenizer's, from transformers. --compose brings every string of a JSON list to NFC and writes
## them back as their code points, for Python's unicodedata to hold them to.
##
## Prints one line of RESULT JSON, and leaves with 1 when any case was wrong or nothing was read.


func _init() -> void:
	var args := OS.get_cmdline_user_args()
	var value := func(flag: String, fallback := "") -> String:
		return args[args.find(flag) + 1] if flag in args else fallback
	var from: String = value.call("--compose")
	if from != "":
		_compose(from, value.call("--out"))
		return
	var base64 := ""
	if value.call("--archive") != "":
		var file := FileAccess.open(value.call("--archive"), FileAccess.READ)
		file.get_buffer(8)
		var manifest: Dictionary = JSON.parse_string(file.get_buffer(file.get_64()).get_string_from_utf8())
		base64 = manifest["tokenizer_files"]["tokenizer.json"]
	elif value.call("--tokenizer") != "":
		base64 = Marshalls.raw_to_base64(FileAccess.get_file_as_bytes(value.call("--tokenizer")))
	if base64 == "":
		print("RESULT " + JSON.stringify({"error": "no archive or tokenizer.json given"}))
		quit(2)
		return
	var tokenizer := WaeqTokenizer.from_bytes(base64)
	if tokenizer == null:
		print("RESULT " + JSON.stringify({"unread": true}))
		quit(1)
		return
	var cases: Array = JSON.parse_string(FileAccess.get_file_as_string(value.call("--cases", "res://tests/tokenizer_cases.json")))
	var wrong := 0
	for case in cases:
		var ids := tokenizer.encode(case["text"])
		var same := ids == PackedInt32Array(case["ids"]) and tokenizer.encode(case["text"], false) == PackedInt32Array(case.get("alone", case["ids"]))
		var back := tokenizer.decode(ids)
		if not same or back != case["read"]:
			wrong += 1
			if wrong <= 8:
				print("WRONG %s: got %s, wanted %s, reads back as %s" % [
					JSON.stringify(case["text"]), ids, PackedInt32Array(case["ids"]), JSON.stringify(back)])
	print("RESULT " + JSON.stringify({"same": cases.size() - wrong, "total": cases.size()}))
	quit(1 if wrong else 0)


func _compose(from: String, to: String) -> void:
	if not WaeqTokenizer._read_nfc():
		print("RESULT " + JSON.stringify({"unread": true}))
		quit(1)
		return
	var strings: Array = JSON.parse_string(FileAccess.get_file_as_string(from))
	var out: Array = []
	var tokenizer := WaeqTokenizer.new()
	for text in strings:
		var composed: String = tokenizer._nfc(text)
		var points: Array = []
		for i in composed.length():
			points.append(composed.unicode_at(i))
		out.append(points)
	var file := FileAccess.open(to, FileAccess.WRITE)
	file.store_string(JSON.stringify(out))
	file.close()
	print("RESULT " + JSON.stringify({"composed": out.size()}))
	quit()
