class_name WaeqTokenizer
extends RefCounted
## The tokenizer an archive carries, for the byte-level BPE of Qwen2, GPT-2 and Llama 3.
##
## An archive bundles its `tokenizer.json`. What a game needs of it is read here: the vocabulary,
## the merges, the pre-tokenizer's regular expression and its added tokens, all as they are in the
## file. Text is split as the expression says, each piece's UTF-8 bytes are spelled in the
## byte-level alphabet, and the lowest-ranked merge next to each other is made until none is.
## Transformers does the same with far more around it.

var _vocab: Dictionary = {}  ## a token as spelled -> its id
var _spelling: Dictionary = {}  ## an id -> its token as spelled
var _ranks: Dictionary = {}  ## "a b" -> where the merge of a and b stands in the merges
var _added: Dictionary = {}  ## an added token's text -> its id
var _special: Dictionary = {}  ## an id -> an added token's text
var _byte_to_char: Dictionary = {}  ## a byte's value -> the character it is spelled as
var _char_to_byte: Dictionary = {}
var _split: RegEx


static func from_bytes(base64: String) -> WaeqTokenizer:
	## The tokenizer from a `tokenizer.json` as an archive bundles it, or null when it is of
	## another kind than a byte-level BPE.
	var json: Variant = JSON.parse_string(Marshalls.base64_to_raw(base64).get_string_from_utf8())
	if not (json is Dictionary) or json.get("model", {}).get("type") != "BPE":
		return null  ## another kind of tokenizer: a word level, a sentence piece
	var tokenizer := WaeqTokenizer.new()
	tokenizer._read(json)
	return tokenizer


func _read(json: Dictionary) -> void:
	for token in json["model"]["vocab"]:
		var id := int(json["model"]["vocab"][token])
		_vocab[token] = id
		_spelling[id] = token
	for rank in range(json["model"]["merges"].size()):
		_ranks[json["model"]["merges"][rank]] = rank
	for token in json["added_tokens"]:
		_added[token["content"]] = int(token["id"])
		if token.get("special", false):
			_special[int(token["id"])] = token["content"]
	# the byte-level alphabet: a printable latin byte is its own character, the rest are
	# U+0100 and on, in order
	var next := 0
	for byte in range(256):
		var own := (byte >= 33 and byte <= 126) or (byte >= 161 and byte <= 172) or (byte >= 174 and byte <= 255)
		_byte_to_char[byte] = String.chr(byte if own else 256 + next)
		if not own:
			next += 1
	for byte in range(256):
		_char_to_byte[_byte_to_char[byte]] = byte
	var pattern: String = json["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]
	_split = RegEx.new()
	_split.compile(pattern)


func _spell(bytes: PackedByteArray) -> String:
	var text := ""
	for byte in bytes:
		text += _byte_to_char[byte]
	return text


## A pre-token as spelled, to its ids: the merge of lowest rank next to each other, until none.
func _merge(word: String) -> PackedInt32Array:
	var parts: Array[String] = []
	for i in word.length():
		parts.append(word[i])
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
	var ids := PackedInt32Array()
	for part in parts:
		ids.append(int(_vocab.get(part, 0)))
	return ids


func _plain(text: String) -> PackedInt32Array:
	var ids := PackedInt32Array()
	for found in _split.search_all(text):
		ids.append_array(_merge(_spell(found.get_string().to_utf8_buffer())))
	return ids


func encode(text: String) -> PackedInt32Array:
	## Text to token ids. An added token is never split or merged across.
	var ids := PackedInt32Array()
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
	return ids


func decode(ids: PackedInt32Array, skip_special := true) -> String:
	## Token ids to text; the added tokens marked special left out unless asked for.
	var bytes := PackedByteArray()
	for id in ids:
		if _special.has(id):
			if not skip_special:
				bytes.append_array(_special[id].to_utf8_buffer())
			continue
		var spelled: String = _spelling.get(id, "")
		for i in spelled.length():
			bytes.append(_char_to_byte[spelled[i]])
	return bytes.get_string_from_utf8()
