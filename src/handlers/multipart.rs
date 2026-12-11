/*
*   Muna
*   Copyright © 2026 NatML Inc. All Rights Reserved.
*/

//! Multipart loses scalar JSON types. Preserve text until the signature is known;
//! the SDK still owns argument names, dtype limits, bounds and enum validation.

use muna::beta::adapters::Extra;
use muna::{Dtype, Signature};
use serde_json::Value;

use super::error::AppError;

pub(crate) fn insert_extra(fields: &mut Extra, name: &str, text: String) -> Result<(), AppError> {
    let split = name.find('[').unwrap_or(name.len());
    let root = &name[..split];
    let mut rest = &name[split..];
    let mut path = Vec::new();
    if root.is_empty() || root.contains(']') {
        return Err(invalid(name));
    }
    if matches!(root, "devices" | "device_ids") {
        return Err(AppError::bad_request(
            "Device selection is not supported on inference requests.".into(),
        ));
    }
    while !rest.is_empty() {
        let (key, suffix) = rest
            .strip_prefix('[')
            .and_then(|rest| rest.split_once(']'))
            .filter(|(key, _)| !key.contains('['))
            .ok_or_else(|| invalid(name))?;
        path.push(key);
        if path.len() > 32 {
            return Err(invalid(name));
        }
        rest = suffix;
    }
    insert(
        fields.entry(root.to_owned()).or_insert(Value::Null),
        &path,
        text,
    )
    .map_err(|_| invalid(name))
}

fn invalid(name: &str) -> AppError {
    AppError::bad_request(format!(
        "Duplicate, conflicting or malformed multipart field `{name}`."
    ))
}

fn insert(value: &mut Value, path: &[&str], text: String) -> Result<(), ()> {
    let Some((key, tail)) = path.split_first() else {
        if !value.is_null() {
            return Err(());
        }
        *value = Value::String(text);
        return Ok(());
    };
    if key.is_empty() {
        if value.is_null() {
            *value = Value::Array(Vec::new());
        }
        let items = value.as_array_mut().ok_or(())?;
        // OpenAI emits consecutive object properties under rows[][property].
        // Repeated properties start the next item; JSON text removes ambiguity
        // for irregular arrays of objects or arrays of arrays.
        if tail.is_empty() || items.last().is_none_or(|item| occupied(item, tail)) {
            items.push(Value::Null);
        }
        return insert(items.last_mut().ok_or(())?, tail, text);
    }
    if value.is_null() {
        *value = Value::Object(Extra::new());
    }
    let object = value.as_object_mut().ok_or(())?;
    insert(
        object.entry((*key).to_owned()).or_insert(Value::Null),
        tail,
        text,
    )
}

fn occupied(value: &Value, path: &[&str]) -> bool {
    match path.split_first() {
        None => !value.is_null(),
        Some((key, _)) if key.is_empty() => true,
        Some((key, rest)) => value.get(*key).is_some_and(|value| occupied(value, rest)),
    }
}

pub(crate) fn decode_extra(fields: Extra, signature: &Signature) -> Result<Extra, AppError> {
    fields.into_iter().map(|(name, value)| {
        let dtype = signature.inputs.iter().find(|parameter| parameter.name == name)
            .and_then(|parameter| parameter.dtype);
        let value = match (dtype, value) {
            // A literal string such as "00123", "true" or "null" stays a string.
            (Some(Dtype::String) | None, value) => value,
            (Some(_), Value::String(text)) => serde_json::from_str(&text).map_err(|_| {
                AppError::bad_request(format!(
                    "Multipart predictor argument `{name}` must contain JSON matching its declared dtype."
                ))
            })?,
            (_, value) => decode_leaves(value),
        };
        Ok((name, value))
    }).collect()
}

fn decode_leaves(value: Value) -> Value {
    match value {
        Value::String(text) => serde_json::from_str(&text).unwrap_or(Value::String(text)),
        Value::Array(items) => Value::Array(items.into_iter().map(decode_leaves).collect()),
        Value::Object(items) => Value::Object(
            items
                .into_iter()
                .map(|(key, value)| (key, decode_leaves(value)))
                .collect(),
        ),
        value => value,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn signature() -> Signature {
        serde_json::from_value(json!({"inputs":[
            {"name":"budget", "dtype":"int32"},
            {"name":"enabled", "dtype":"bool"},
            {"name":"literal", "dtype":"string"},
            {"name":"tags", "dtype":"list"},
            {"name":"options", "dtype":"dict"},
            {"name":"rows", "dtype":"list"}
        ], "outputs":[]}))
        .unwrap()
    }

    #[test]
    fn preserves_strings_and_decodes_scalar_and_structured_extras() {
        let mut fields = Extra::new();
        for (key, value) in [
            ("budget", "96"),
            ("enabled", "true"),
            ("literal", "00123"),
            ("tags[]", "calm"),
            ("tags[]", "2"),
            ("options[enabled]", "false"),
            ("options[budget]", "32"),
            ("rows[][name]", "first"),
            ("rows[][count]", "1"),
            ("rows[][name]", "second"),
            ("rows[][count]", "2"),
        ] {
            assert!(insert_extra(&mut fields, key, value.into()).is_ok());
        }
        let actual = decode_extra(fields, &signature()).ok().unwrap();
        assert_eq!(
            Value::Object(actual),
            json!({
                "budget":96, "enabled":true, "literal":"00123", "tags":["calm",2],
                "options":{"enabled":false,"budget":32},
                "rows":[{"name":"first","count":1},{"name":"second","count":2}]
            })
        );
        for literal in ["true", "null", "42", ""] {
            let fields = Extra::from_iter([("literal".into(), json!(literal))]);
            assert_eq!(
                decode_extra(fields, &signature()).ok().unwrap()["literal"],
                literal
            );
        }
    }

    #[test]
    fn json_text_preserves_nested_types_and_optional_null() {
        let fields = Extra::from_iter([
            (
                "options".into(),
                json!(r#"{"code":"42","nullable":null,"enabled":true}"#),
            ),
            ("tags".into(), json!(r#"["true","42",2]"#)),
            ("budget".into(), json!("null")),
        ]);
        let decoded = decode_extra(fields, &signature()).ok().unwrap();
        assert_eq!(
            decoded["options"],
            json!({"code":"42","nullable":null,"enabled":true})
        );
        assert_eq!(decoded["tags"], json!(["true", "42", 2]));
        assert_eq!(decoded["budget"], Value::Null);
    }

    #[test]
    fn rejects_duplicates_conflicts_malformed_names_and_device_selection() {
        for names in [
            vec!["budget", "budget"],
            vec!["tags", "tags[]"],
            vec!["options[a]", "options[a]"],
            vec!["options[a]", "options[a][b]"],
            vec!["[oops]"],
            vec!["options[missing"],
            vec!["options[a]suffix"],
            vec!["devices"],
            vec!["device_ids[]"],
        ] {
            let mut fields = Extra::new();
            assert!(names
                .iter()
                .any(|name| insert_extra(&mut fields, name, "1".into()).is_err()));
        }
        let fields = Extra::from_iter([("budget".into(), json!("not-a-number"))]);
        assert!(decode_extra(fields, &signature()).is_err());
    }
}
