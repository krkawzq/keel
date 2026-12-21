use serde_json::{Value, json};

/// ByteLevel BPE fixture with contiguous control IDs beginning at 256.
pub fn mock_tokenizer(specials: &[&str]) -> Value {
    let mut vocab = serde_json::Map::new();
    for ch in (0..324)
        .filter_map(char::from_u32)
        .filter(|&ch| crate::byte_level_value(ch).is_some())
    {
        vocab.insert(ch.to_string(), json!(vocab.len()));
    }
    let added_tokens: Vec<Value> = specials
        .iter()
        .enumerate()
        .map(|(i, content)| {
            json!({
                "id": 256 + i as u32,
                "content": content,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            })
        })
        .collect();
    let tokenizer_json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": null,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": false
        },
        "post_processor": null,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": true,
            "trim_offsets": true,
            "use_regex": true
        },
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": vocab,
            "merges": []
        }
    });

    tokenizer_json
}
