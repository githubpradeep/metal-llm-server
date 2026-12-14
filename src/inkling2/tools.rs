//! Inkling's native tool_declare and content_invoke_tool_json wire format.
use super::{encode_chat, encode_text, special::*, ThinkingEffort};
use crate::server::{FunctionCall, Tool, ToolCall};
use serde::{Deserialize, Deserializer};
use serde_json::{json, Value};
use std::collections::HashMap;
use tokenizers::Tokenizer;

fn text_content<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    use serde::de::Error;
    match Option::<Value>::deserialize(deserializer)? {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text)),
        Some(Value::Array(parts)) => {
            let mut text = String::new();
            for part in parts {
                let kind = part["type"].as_str().unwrap_or_default();
                if !matches!(kind, "text" | "input_text" | "output_text") {
                    return Err(D::Error::custom("only text content parts are supported"));
                }
                let piece = part["text"].as_str().ok_or_else(|| {
                    D::Error::custom("text content part needs a string text field")
                })?;
                text.push_str(piece);
            }
            Ok(Some(text))
        }
        _ => Err(D::Error::custom(
            "expected a string or an array of text content parts",
        )),
    }
}

#[derive(Deserialize)]
pub(super) struct Message {
    role: String,
    #[serde(default, deserialize_with = "text_content")]
    content: Option<String>,
    reasoning_content: Option<String>,
    name: Option<String>,
    tool_call_id: Option<String>,
    tool_calls: Option<Vec<HistoryCall>>,
}

#[derive(Deserialize)]
struct HistoryCall {
    id: String,
    function: HistoryFunction,
}

#[derive(Deserialize)]
struct HistoryFunction {
    name: String,
    arguments: Value,
}

pub(super) struct Policy {
    pub names: Vec<String>,
    pub required: bool,
    pub parallel: bool,
}

fn valid_name(s: &str) -> bool {
    (1..=64).contains(&s.len())
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
}

fn arguments(value: &Value) -> Result<Value, &'static str> {
    let parsed = match value {
        Value::String(s) => {
            serde_json::from_str(s).map_err(|_| "Invalid function arguments JSON")?
        }
        v => v.clone(),
    };
    if !parsed.is_object() {
        return Err("Function arguments must be an object");
    }
    Ok(parsed)
}

pub(super) fn prompt(
    tok: &Tokenizer,
    messages: &[Message],
    effort: ThinkingEffort,
    tools: &[Tool],
    choice: Option<&Value>,
    parallel: bool,
) -> Result<(Vec<u32>, Policy), &'static str> {
    let (required, selected) = match choice {
        None => (false, None),
        Some(Value::String(s)) if s == "auto" || s == "none" => (false, None),
        Some(Value::String(s)) if s == "required" => (true, None),
        Some(v) if v["type"] == "function" => (
            true,
            Some(
                v["function"]["name"]
                    .as_str()
                    .ok_or("Missing tool_choice function name")?,
            ),
        ),
        _ => return Err("Invalid tool_choice"),
    };
    let mut names = Vec::new();
    let mut specs = Vec::new();
    for tool in tools {
        let f = &tool.function;
        if tool.tool_type.as_deref().unwrap_or("function") != "function"
            || !valid_name(&f.name)
            || names.contains(&f.name)
            || f.parameters.as_ref().is_some_and(|v| !v.is_object())
        {
            return Err("Expected a unique function name and an object parameter schema");
        }
        if choice.is_some_and(|v| v == "none") || selected.is_some_and(|name| name != f.name) {
            continue;
        }
        names.push(f.name.clone());
        specs.push(json!({
            "description": f.description.as_deref().unwrap_or(""),
            "name": f.name,
            "parameters": f.parameters.clone().unwrap_or_else(|| json!({})),
            "type":"function"
        }));
    }
    if required && names.is_empty() {
        return Err("tool_choice requires a declared function");
    }
    let mut ids = Vec::new();
    if !specs.is_empty() {
        ids.push(MESSAGE_SYSTEM);
        ids.extend(encode_text(tok, "tool_declare"));
        ids.push(CONTENT_XML);
        ids.extend(encode_text(tok, &Value::Array(specs).to_string()));
        ids.push(END_MESSAGE);
    }
    // The template puts the effort message after leading system instructions.
    let mut effort_ids = encode_chat(tok, &[], effort);
    let mut history = HashMap::new();
    for msg in messages {
        if msg.role != "system" {
            ids.append(&mut effort_ids);
        }
        let role = match msg.role.as_str() {
            "system" | "developer" => MESSAGE_SYSTEM,
            "user" => MESSAGE_USER,
            "assistant" => MESSAGE_MODEL,
            "tool" => MESSAGE_TOOL,
            _ => return Err("Unknown message role"),
        };
        let mut name = msg.name.as_deref().unwrap_or("");
        if role == MESSAGE_TOOL {
            if let Some(id) = &msg.tool_call_id {
                let previous = history
                    .remove(id)
                    .ok_or("Unknown or repeated tool_call_id")?;
                if !name.is_empty() && name != previous {
                    return Err("Result name does not match tool_call_id");
                }
                name = previous;
            }
            if !valid_name(name) {
                return Err("Tool results require a tool_call_id or name");
            }
        }
        let calls = msg.tool_calls.as_deref().unwrap_or_default();
        if !calls.is_empty() && role != MESSAGE_MODEL {
            return Err("Only assistant messages can contain tool_calls");
        }
        let mut part = |kind, text: &str| {
            ids.push(role);
            if !name.is_empty() && matches!(role, MESSAGE_MODEL | MESSAGE_TOOL) {
                ids.extend(encode_text(tok, name));
            }
            ids.push(kind);
            ids.extend(encode_text(tok, text));
            ids.push(END_MESSAGE);
        };
        let reasoning = msg.reasoning_content.as_deref().unwrap_or("");
        if role == MESSAGE_MODEL && !reasoning.is_empty() {
            part(CONTENT_THINKING, reasoning);
        }
        let text = msg.content.as_deref().unwrap_or("");
        if !text.is_empty() || role != MESSAGE_MODEL || (calls.is_empty() && reasoning.is_empty()) {
            part(CONTENT_TEXT, text);
        }
        for call in calls {
            let f = &call.function;
            if !valid_name(&f.name)
                || call.id.is_empty()
                || history.insert(&call.id, f.name.as_str()).is_some()
            {
                return Err("Invalid function name or duplicate tool call ID");
            }
            let args = arguments(&f.arguments)?;
            ids.push(MESSAGE_MODEL);
            ids.extend(encode_text(tok, &f.name));
            ids.push(CONTENT_INVOKE_TOOL_JSON);
            ids.extend(encode_text(
                tok,
                &format!(r#"{{"name":"{}","args":{args}}}"#, f.name),
            ));
            ids.push(END_MESSAGE);
        }
        if role == MESSAGE_MODEL {
            ids.push(CONTENT_MODEL_END_SAMPLING);
        }
    }
    ids.append(&mut effort_ids);
    Ok((
        ids,
        Policy {
            names,
            required,
            parallel,
        },
    ))
}

impl Policy {
    /// Required calls start with a constrained native header. For several
    /// candidates choose greedily among their token prefixes, including the
    /// delimiter so a function can be a prefix of another function.
    pub fn headers(&self, tok: &Tokenizer) -> Vec<Vec<u32>> {
        if !self.required {
            return Vec::new();
        }
        self.names
            .iter()
            .map(|name| {
                let mut ids = vec![MESSAGE_MODEL];
                ids.extend(encode_text(tok, name));
                ids.push(CONTENT_INVOKE_TOOL_JSON);
                ids
            })
            .collect()
    }

    pub fn parse(&self, header: &str, body: &str, text: bool) -> Result<ToolCall, &'static str> {
        let payload: Value =
            serde_json::from_str(body).map_err(|_| "Invalid tool invocation JSON")?;
        let header = header.trim();
        let (name, args) =
            if let Some(args) = payload.get("args").or_else(|| payload.get("arguments")) {
                let name = payload
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or(header);
                (name, arguments(args)?)
            } else if text {
                (header, arguments(&payload)?)
            } else {
                return Err("Missing tool arguments");
            };
        if (!header.is_empty() && header != name) || !self.names.iter().any(|n| n == name) {
            return Err("Model requested an undeclared or mismatched tool");
        }
        Ok(ToolCall {
            id: format!("call_{}", uuid::Uuid::new_v4().simple()),
            call_type: "function".into(),
            function: FunctionCall {
                name: name.into(),
                arguments: args.to_string(),
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_string_and_text_part_content() {
        let plain: Message = serde_json::from_value(json!({
            "role": "user", "content": "hello"
        }))
        .unwrap();
        assert_eq!(plain.content.as_deref(), Some("hello"));

        let parts: Message = serde_json::from_value(json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "hello "},
                {"type": "input_text", "text": "world"},
                {"type": "output_text", "text": "!"}
            ]
        }))
        .unwrap();
        assert_eq!(parts.content.as_deref(), Some("hello world!"));

        let null: Message = serde_json::from_value(json!({
            "role": "assistant", "content": null
        }))
        .unwrap();
        assert_eq!(null.content, None);
    }

    #[test]
    fn rejects_non_text_content_parts() {
        let result: Result<Message, _> = serde_json::from_value(json!({
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]
        }));
        assert!(result.is_err());
    }
}
