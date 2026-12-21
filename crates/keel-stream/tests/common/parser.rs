//! A tiny token grammar with one ambiguous prefix and one tool. Its states
//! give the stream explicit snapshot, publication and failure boundaries.
use keel_render::{
    FinishReason, OutputError, OutputEvent, OutputParser, OutputSpec, PublishMode, ToolChoiceSpec,
    ToolIdentity, ToolPayload, Usage,
};
use keel_stream::StreamInit;
use keel_tokenize::{Detokenizer, TokenRole, Tokenizer};
use serde_json::json;

pub const BOS: u32 = 0;
pub const EOS: u32 = 1;
pub const END_THINK: u32 = 2;
const OPEN: u32 = 3;
const CLOSE: u32 = 4;
pub const BODY: u32 = 5;
pub const WORLD: u32 = 6;
pub const STOP_START: u32 = 7;
pub const STOP_END: u32 = 8;
pub const TRAILING: u32 = 9;
pub const TAG: u32 = 10;
pub const INVOKE: u32 = 11;
pub const UNKNOWN: u32 = 12;
pub const PARAM: u32 = 13;
pub const PARAM_JSON: u32 = 14;
pub const BAD_JSON: u32 = 15;
pub const UTF8_START: u32 = 16;
pub const UTF8_MIDDLE: u32 = 17;
pub const UTF8_END: u32 = 18;

pub fn call(invocation: u32, parameter: u32) -> Vec<u32> {
    vec![TAG, OPEN, invocation, parameter, CLOSE]
}

pub struct Fixture {
    pub reasoning_end: u32,
    decoder: Detokenizer,
}

impl Fixture {
    pub fn synthetic() -> Self {
        let pieces = [
            "[start]",
            "[end]",
            "[answer]",
            "[call]",
            "[done]",
            "Hello",
            " world",
            " before ST",
            "OP ignored",
            " trailing",
            "<",
            "f",
            "missing",
            r#"{"value":"STOP"}"#,
            r#"{"value":7}"#,
            "}",
            "â",
            "Ĥ",
            "¬", // ByteLevel spellings of the three bytes of the euro sign.
        ];
        let vocab: serde_json::Map<_, _> = pieces
            .iter()
            .enumerate()
            .map(|(id, piece)| (piece.to_string(), json!(id)))
            .collect();
        let json = json!({
            "version": "1.0",
            "model": {"type": "WordLevel", "unk_token": pieces[0], "vocab": vocab},
            "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
        });
        let tokenizer = Tokenizer::from_json(&json.to_string()).unwrap();
        let decoder = tokenizer
            .detokenizer(|id| {
                if id <= CLOSE {
                    TokenRole::Control
                } else {
                    TokenRole::Text
                }
            })
            .unwrap();
        Self {
            decoder,
            reasoning_end: END_THINK,
        }
    }

    pub fn init(&self, spec: &OutputSpec, stop: &[&str]) -> StreamInit {
        StreamInit {
            parser: Box::new(Parser {
                state: if spec.starts_in_reasoning {
                    State::Reasoning
                } else {
                    State::Content
                },
                reasoning_end: self.reasoning_end,
                tool: spec.effective_tools.first().map(|t| t.identity.clone()),
                required: spec.tool_choice == ToolChoiceSpec::Required,
                mode: spec.publish,
                usage: Usage::default(),
            }),
            detokenizer: self.decoder.clone(),
            stop: stop.iter().map(|s| s.to_string()).collect(),
        }
    }
}

#[derive(Clone)]
enum State {
    Reasoning,
    Content,
    Tag,
    Name,
    Arguments(ToolIdentity),
    Close(ToolIdentity, String),
    Complete,
}

#[derive(Clone)]
struct Parser {
    state: State,
    reasoning_end: u32,
    tool: Option<ToolIdentity>,
    required: bool,
    mode: PublishMode,
    usage: Usage,
}

fn error(code: &'static str) -> OutputError {
    OutputError {
        code,
        message: code,
        internal: code == "token_text_mismatch",
    }
}

impl OutputParser for Parser {
    fn push(
        &mut self,
        token: u32,
        text: &str,
        events: &mut Vec<OutputEvent>,
    ) -> Result<(), OutputError> {
        if token == EOS {
            return Ok(());
        }
        self.usage.completion_tokens += 1;
        if token == self.reasoning_end {
            if text != "[answer]" {
                return Err(error("token_text_mismatch"));
            }
            if !matches!(self.state, State::Reasoning) {
                return Err(error("unexpected_control"));
            }
            self.state = State::Content;
            return Ok(());
        }
        match &self.state {
            State::Reasoning => {
                self.usage.reasoning_tokens += 1;
                events.push(OutputEvent::Reasoning(text.into()));
            }
            State::Tag if token == OPEN => self.state = State::Name,
            State::Content | State::Tag if token >= BODY => {
                if matches!(self.state, State::Tag) {
                    events.push(OutputEvent::Content("<".into()));
                }
                if token == TAG {
                    self.state = State::Tag;
                } else {
                    self.state = State::Content;
                    if !text.is_empty() {
                        events.push(OutputEvent::Content(text.into()));
                    }
                }
            }
            State::Name => {
                let tool = self
                    .tool
                    .as_ref()
                    .filter(|t| t.name == text)
                    .ok_or_else(|| error("unknown_tool"))?;
                if self.mode == PublishMode::Incremental {
                    events.push(OutputEvent::ToolCallStart {
                        index: 0,
                        tool: tool.clone(),
                    });
                }
                self.state = State::Arguments(tool.clone());
            }
            State::Arguments(tool) => {
                if !matches!(token, PARAM | PARAM_JSON) {
                    return Err(error("invalid_arguments"));
                }
                if self.mode == PublishMode::Incremental {
                    events.push(OutputEvent::ToolCallDelta {
                        index: 0,
                        delta: text.into(),
                    });
                }
                self.state = State::Close(tool.clone(), text.into());
            }
            State::Close(tool, args) if token == CLOSE => {
                events.push(match self.mode {
                    PublishMode::Incremental => OutputEvent::ToolCallEnd { index: 0 },
                    PublishMode::Atomic => OutputEvent::ToolCall {
                        index: 0,
                        tool: tool.clone(),
                        payload: ToolPayload::Function(args.clone()),
                    },
                });
                self.state = State::Complete;
            }
            _ => return Err(error("unexpected_control")),
        }
        Ok(())
    }

    fn finish(
        &mut self,
        reason: FinishReason,
        events: &mut Vec<OutputEvent>,
    ) -> Result<(), OutputError> {
        if reason == FinishReason::Eos {
            if matches!(
                self.state,
                State::Name | State::Arguments(_) | State::Close(..)
            ) {
                return Err(error("incomplete_tool"));
            }
            if self.required && !matches!(self.state, State::Complete) {
                return Err(error("tool_choice_violation"));
            }
        }
        if matches!(self.state, State::Tag) {
            events.push(OutputEvent::Content("<".into()));
        }
        Ok(())
    }

    fn snapshot(&self) -> Box<dyn OutputParser> {
        Box::new(self.clone())
    }

    fn holding(&self) -> bool {
        self.mode == PublishMode::Atomic
            && matches!(
                self.state,
                State::Name | State::Arguments(_) | State::Close(..)
            )
    }

    fn usage(&self) -> Usage {
        self.usage
    }
}
