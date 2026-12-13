class_name WaeqTokenizer
extends RefCounted
## The tokenizer an archive carries: the byte-level BPE of Qwen, SmolLM, GPT-2 and Llama 3.
##
## An archive bundles its `tokenizer.json`. What a game needs of it is read here, as the file has
## it: the vocabulary, the merges, the normaliser, the pre-tokenizer's steps, its added tokens and
## the template its post-processor lays a prompt out with, Llama 3's beginning of text for one.
## Text is normalised, cut at its added tokens, each stretch is split as the steps say, its UTF-8
## bytes are spelled in the byte-level alphabet, and the lowest-ranked merge next to each other is
## made until none is. Transformers does the same with far more around it.
##
## A file of another kind, or with a step here unread, gives null from `from_bytes` and the log
## says which: ids made without understanding the file would be wrong, and quietly.

const UCP := "(*UCP)"  ## set before a pattern: its \s, \d and \w are Unicode's, as they are to the tokenizers library
const GPT2 := UCP + "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+"  ## what a byte-level step with `use_regex` splits by
const NFC_TABLES := "res://waeq/generated/nfc.json"  ## where the export writes them
const L_BASE := 0x1100  ## a Hangul leading jamo
const V_BASE := 0x1161  ## a vowel one
const T_BASE := 0x11A7  ## a trailing one: the syllables with none are counted from one before it
const S_BASE := 0xAC00  ## a precomposed syllable
const T_COUNT := 28
const S_COUNT := 11172

var _vocab: Dictionary = {}  ## a token as spelled -> its id
var _spelling: Dictionary = {}  ## an id -> its token as spelled
var _ranks: Dictionary = {}  ## "a b" -> where the merge of a and b stands in the merges
var _added: Dictionary = {}  ## an added token's text -> its id
var _added_text: Dictionary = {}  ## an added token's id -> its text
var _special: Dictionary = {}  ## an id -> the text of an added token marked special
var _byte_to_char: Dictionary = {}  ## a byte's value -> the character it is spelled as
var _char_to_byte: Dictionary = {}
var _steps: Array[Dictionary] = []  ## the pre-tokenizer's: {"cut": RegEx}, the last also with "prefix"
var _composes := false  ## the normaliser is NFC, which the export's tables are needed for
var _unknown := -1  ## the id of the unknown token, -1 when the file has none
var _unknown_text := ""  ## that token as spelled
var _fuse := false  ## the file has neighbouring unknown tokens made one
var _before: PackedInt32Array = PackedInt32Array()  ## the special tokens a template puts before a prompt
var _after: PackedInt32Array = PackedInt32Array()  ## and after it

static var _apart: Dictionary = {}  ## a code point -> the code points it is made of, down to the last
static var _classes: Dictionary = {}  ## a mark's code point -> its combining class
static var _pairs: Dictionary = {}  ## a leading code point and the next one, packed -> the one they make


static func from_bytes(base64: String) -> WaeqTokenizer:
	## The tokenizer from a `tokenizer.json` as an archive bundles it, or null when it is of
	## another kind than a byte-level BPE, or of a shape this does not read: the log says which.
	var json: Variant = JSON.parse_string(Marshalls.base64_to_raw(base64).get_string_from_utf8())
	if not (json is Dictionary):
		push_warning("WaeqTokenizer: the file is not a tokenizer.json")
		return null
	var tokenizer := WaeqTokenizer.new()
	var unread: String = tokenizer._read(json)
	if unread != "":
		push_warning("WaeqTokenizer: " + unread)
		return null
	return tokenizer


func _read(json: Dictionary) -> String:
	## "" once the file is read, or what in it this could not read.
	var model: Variant = json.get("model", {})
	if not (model is Dictionary) or model.get("type") != "BPE":
		return "another kind of tokenizer than a byte-level BPE"
	if model.get("dropout") != null:
		return "a BPE with a dropout"
	for setting in ["continuing_subword_prefix", "end_of_word_suffix"]:
		if model.get(setting) not in [null, ""]:  # Qwen's files say "" where others say null
			return "a BPE with %s set" % setting
	if model.get("ignore_merges", false):
		return "a BPE that leaves a word of its vocabulary whole"
	if not (model.get("vocab") is Dictionary) or not (model.get("merges") is Array):
		return "a BPE without its vocabulary and merges as plain lists"
	for token in model["vocab"]:
		var id := int(model["vocab"][token])
		_vocab[token] = id
		_spelling[id] = token
	for rank in range(model["merges"].size()):
		# written "a b" by older files, ["a", "b"] by newer ones
		var merge: Variant = model["merges"][rank]
		if merge is Array and merge.size() == 2:
			merge = "%s %s" % [merge[0], merge[1]]
		if not (merge is String) or merge.split(" ").size() != 2:
			return "a merge written another way: %s" % JSON.stringify(model["merges"][rank])
		_ranks[merge] = rank
	# a character its vocabulary never learnt goes before any merge: out, where the file names
	# no unknown token, so that what stood either side of it joins; or in as that token
	_unknown = -1
	if model.get("unk_token") != null:
		if not (model["unk_token"] is String) or not model["vocab"].has(model["unk_token"]):
			return "an unknown token that is not in the vocabulary: %s" % JSON.stringify(model["unk_token"])
		_unknown = int(model["vocab"][model["unk_token"]])
		_unknown_text = model["unk_token"]
		_fuse = model.get("fuse_unk", false)
	var added: Variant = json.get("added_tokens", [])
	if not (added is Array):
		return "added tokens written another way"
	for entry in added:
		if not (entry is Dictionary) or not (entry.get("content") is String):
			return "an added token written another way"
		if entry.get("lstrip", false) or entry.get("rstrip", false) or entry.get("single_word", false):
			return "an added token that takes the space next to it, or has to stand alone: %s" % entry["content"]
		var id := int(entry["id"])
		_added[entry["content"]] = id
		_added_text[id] = entry["content"]
		if entry.get("special", false):
			_special[id] = entry["content"]
	var normaliser: Variant = json.get("normalizer")
	if normaliser != null:
		if not (normaliser is Dictionary) or normaliser.get("type") != "NFC":
			return "a normaliser this does not know: %s" % JSON.stringify(normaliser)
		if not _read_nfc():
			return "it normalises to NFC, and the tables are not at %s: build.sh writes them" % NFC_TABLES
		_composes = true
	var steps: Variant = json.get("pre_tokenizer")
	if steps is Dictionary and steps.get("type") == "Sequence":
		steps = steps.get("pretokenizers", [])
	elif steps != null:
		steps = [steps]
	if not (steps is Array):
		return "a pre-tokenizer written another way"
	for i in steps.size():
		var step: Variant = steps[i]
		if not (step is Dictionary):
			return "a pre-tokenizer step written another way"
		match str(step.get("type")):
			"Split":
				if step.get("behavior") != "Isolated" or step.get("invert", false) or not (step.get("pattern") is Dictionary):
					return "a split this does not know: %s" % JSON.stringify(step)
				if not (step["pattern"].get("Regex") is String):
					return "a split this does not know: %s" % JSON.stringify(step)
				var cut: Variant = RegEx.create_from_string(UCP + step["pattern"]["Regex"])
				if cut == null:
					return "a pattern this engine does not compile: %s" % step["pattern"]["Regex"]
				_steps.append({"cut": cut})
			"Digits":
				_steps.append({"cut": RegEx.create_from_string("\\p{N}" if step.get("individual_digits", false) else "\\p{N}+")})
			"ByteLevel":
				if i != steps.size() - 1:
					return "a byte-level step that is not the last one"
				var cut: Variant = RegEx.create_from_string(GPT2) if step.get("use_regex", false) else null
				_steps.append({"cut": cut, "prefix": step.get("add_prefix_space", false)})
			_:
				return "a pre-tokenizer step this does not know: %s" % JSON.stringify(step)
	if _steps.is_empty() or not _steps.back().has("prefix"):
		return "a BPE with no byte-level step at the end"
	var processors: Variant = json.get("post_processor")
	if processors == null:
		processors = []
	elif processors is Dictionary and processors.get("type") == "Sequence":
		processors = processors.get("processors", [])
	elif processors != null:
		processors = [processors]
	if not (processors is Array):
		return "a post-processor written another way"
	for processor in processors:
		if not (processor is Dictionary):
			return "a post-processor written another way"
		if processor.get("type") == "ByteLevel":
			continue  # it moves the offsets of the tokens round only, not the tokens
		if processor.get("type") != "TemplateProcessing":
			return "a post-processor this does not know: %s" % JSON.stringify(processor)
		var unread := _read_template(processor)
		if unread != "":
			return unread
	var decoder: Variant = json.get("decoder")
	if decoder != null and (not (decoder is Dictionary) or decoder.get("type") != "ByteLevel"):
		return "a decoder this does not know: %s" % JSON.stringify(decoder)
	# the byte-level alphabet: a printable latin byte is its own character, the rest are
	# U+0100 and on, in order. A byte-level step spells with it whatever the vocabulary holds
	var next := 0
	for byte in range(256):
		var own := (byte >= 33 and byte <= 126) or (byte >= 161 and byte <= 172) or (byte >= 174 and byte <= 255)
		_byte_to_char[byte] = String.chr(byte if own else 256 + next)
		if not own:
			next += 1
	for byte in range(256):
		_char_to_byte[_byte_to_char[byte]] = byte
	return ""


func _spell(bytes: PackedByteArray) -> String:
	var text := ""
	for byte in bytes:
		text += _byte_to_char[byte]
	return text


## A pre-token as spelled, to its ids: the merge of lowest rank next to each other, until none.
## One that its vocabulary holds whole is taken so, and what the vocabulary never learnt is not
## merged: as the tokenizers library does it.
func _merge(word: String) -> PackedInt32Array:
	var ids := PackedInt32Array()
	if _vocab.has(word):
		ids.append(int(_vocab[word]))
		return ids
	var parts: Array[String] = []
	for i in word.length():
		if _vocab.has(word[i]):
			parts.append(word[i])
		elif _unknown >= 0:
			parts.append(_unknown_text)
	while parts.size() > 1:
		var best := -1
		for i in range(parts.size() - 1):
			var key := "%s %s" % [parts[i], parts[i + 1]]
			if _ranks.has(key) and (best < 0 or _ranks[key] < _ranks["%s %s" % [parts[best], parts[best + 1]]]):
				best = i
		if best < 0:
			break
		parts[best] += parts[best + 1]  # a merge is written "a b", and what it makes is spelled "ab"
		parts.remove_at(best + 1)
	if _fuse:
		for i in range(parts.size() - 1, 0, -1):
			if parts[i] == _unknown_text and parts[i - 1] == _unknown_text:
				parts.remove_at(i)
	for part in parts:
		ids.append(int(_vocab[part]))
	return ids


func _cut(text: String, regex: RegEx) -> Array[String]:
	## A piece by a regular expression: what it matches, and what lies between the matches.
	var out: Array[String] = []
	var at := 0
	for found in regex.search_all(text):
		if found.get_start() > at:
			out.append(text.substr(at, found.get_start() - at))
		out.append(found.get_string())
		at = found.get_end()
	if at < text.length():
		out.append(text.substr(at))
	return out


func _plain(text: String) -> PackedInt32Array:
	## A stretch with no added token in it, to its ids: through the steps, then spelled and merged.
	var ids := PackedInt32Array()
	if text.is_empty():
		return ids
	var pieces: Array[String] = [text]
	for step in _steps:
		var next: Array[String] = []
		for piece in pieces:
			if step.has("prefix") and step["prefix"] and not piece.begins_with(" "):
				piece = " " + piece
			if step["cut"] == null:
				next.append(piece)
			else:
				next.append_array(_cut(piece, step["cut"]))
		pieces = next
	for piece in pieces:
		ids.append_array(_merge(_spell(piece.to_utf8_buffer())))
	return ids


func encode(text: String, special := true) -> PackedInt32Array:
	## Text to token ids, with the special tokens its template lays round them unless asked
	## without. An added token is never split or merged across.
	if _composes:
		text = _nfc(text)
	var ids := PackedInt32Array()
	if special:
		ids.append_array(_before)
	var rest := text
	while not rest.is_empty():
		var at := -1
		var token := ""
		for added in _added:
			var found := rest.find(added)
			if found >= 0 and (at < 0 or found < at or (found == at and added.length() > token.length())):
				at = found
				token = added
		if at < 0:
			ids.append_array(_plain(rest))
			break
		ids.append_array(_plain(rest.substr(0, at)))
		ids.append(_added[token])
		rest = rest.substr(at + token.length())
	if special:
		ids.append_array(_after)
	return ids


func _read_template(template: Dictionary) -> String:
	## A template for one sequence: the special tokens that stand before its text, and those
	## after. "" once read, or what in it this could not read.
	var seen := false
	for item in template.get("single", []):
		if not (item is Dictionary) or item.size() != 1:
			return "a template this does not know: %s" % JSON.stringify(template.get("single"))
		var kind: String = item.keys()[0]
		if not (item[kind] is Dictionary):
			return "a template this does not know: %s" % JSON.stringify(item)
		var part: Dictionary = item[kind]
		if kind == "Sequence" and part.get("id") == "A" and int(part.get("type_id", 0)) == 0:
			if seen:
				return "a template this does not know: the text twice over"
			seen = true
			continue
		if kind != "SpecialToken" or int(part.get("type_id", 0)) != 0:
			return "a template this does not know: %s" % JSON.stringify(item)
		var named: Variant = template.get("special_tokens", {}).get(part.get("id"))
		if not (named is Dictionary) or not (named.get("ids") is Array) or named["ids"].is_empty():
			return "a template whose special token is not named: %s" % str(part.get("id"))
		if seen:
			_after.append(int(named["ids"][0]))
		else:
			_before.append(int(named["ids"][0]))
	if not seen:
		return "a template this does not know: %s" % JSON.stringify(template.get("single"))
	return ""


func decode(ids: PackedInt32Array, skip_special := true) -> String:
	## Token ids to text; the added tokens marked special left out unless asked for.
	var bytes := PackedByteArray()
	for id in ids:
		if _added_text.has(id):
			if not skip_special or not _special.has(id):
				bytes.append_array(_added_text[id].to_utf8_buffer())
			continue
		var spelled: String = _spelling.get(id, "")
		for i in spelled.length():
			bytes.append(_char_to_byte[spelled[i]])
	# Godot's reader of UTF-8 takes a leading byte-order mark off; the tokenizers library keeps it
	if bytes.size() >= 3 and bytes[0] == 0xEF and bytes[1] == 0xBB and bytes[2] == 0xBF:
		return String.chr(0xFEFF) + bytes.slice(3).get_string_from_utf8()
	return bytes.get_string_from_utf8()


static func _read_nfc() -> bool:
	## The tables the export wrote, read once for every tokenizer. False when they are not there.
	if _apart.is_empty():
		if not FileAccess.file_exists(NFC_TABLES):
			return false
		var json: Variant = JSON.parse_string(FileAccess.get_file_as_string(NFC_TABLES))
		for key in json["apart"]:
			_apart[int(key)] = PackedInt32Array(json["apart"][key])
		for key in json["classes"]:
			_classes[int(key)] = int(json["classes"][key])
		for key in json["pairs"]:
			var ends: PackedStringArray = key.split(" ")
			_pairs[int(ends[0]) * 0x200000 + int(ends[1])] = int(json["pairs"][key])
	return true


static func _syllable(leading: int, next: int) -> int:
	## The syllable two jamo make, a leading one and a vowel, or a syllable and a trailing one:
	## -1 when they make none.
	var lead := leading - L_BASE
	var vowel := next - V_BASE
	if lead >= 0 and lead < 19 and vowel >= 0 and vowel < 21:
		return S_BASE + (lead * 21 + vowel) * T_COUNT
	var syllable := leading - S_BASE
	if syllable >= 0 and syllable < S_COUNT and syllable % T_COUNT == 0 and next > T_BASE and next <= T_BASE + 27:
		return leading + next - T_BASE
	return -1


func _nfc(text: String) -> String:
	## Text to NFC: every character taken down to the last, the marks of a run put in canonical
	## order, and joined again where two characters make a third.
	var points := PackedInt32Array()
	for i in text.length():
		var point := text.unicode_at(i)
		if _apart.has(point):
			points.append_array(_apart[point])
		else:
			points.append(point)
	var ordered := PackedInt32Array()
	var run: Array = []  # the marks since the last starter, each [its class, where it stood, the point]
	for point in points:
		if _classes.get(point, 0) == 0:
			# a starter: the marks before it stay before it, in order among themselves
			run.sort_custom(func(a, b): return [a[0], a[1]] < [b[0], b[1]])
			for mark in run:
				ordered.append(mark[2])
			run.clear()
			ordered.append(point)
		else:
			run.append([_classes[point], run.size(), point])
	run.sort_custom(func(a, b): return [a[0], a[1]] < [b[0], b[1]])
	for mark in run:
		ordered.append(mark[2])
	var out := PackedInt32Array()
	var starter := -1  # where in out the last character of class zero stands
	var between := 0  # the class of the last one left standing after it, none being 0
	for point in ordered:
		var kind: int = _classes.get(point, 0)
		var joined := -1
		# nothing may stand between that is of as high a class
		if starter >= 0 and (out.size() == starter + 1 or kind > between):
			joined = _pairs.get(out[starter] * 0x200000 + point, -1)
			if joined < 0 and out.size() == starter + 1:
				joined = _syllable(out[starter], point)
		if joined >= 0:
			out[starter] = joined  # joined: it no longer stands between the starter and the next mark
		else:
			if kind == 0:
				starter = out.size()
			out.append(point)
			between = kind
	var text_out := ""
	for point in out:
		text_out += String.chr(point)
	return text_out
