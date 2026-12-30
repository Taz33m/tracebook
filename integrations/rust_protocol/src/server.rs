use crate::{
    BookState, ConfigWire, EngineMetadata, EventFrame, FinishFrame, FrameType, HelloFrame,
    ObservationFrame, PROTOCOL_NAME, PROTOCOL_VERSION, ReadyFrame, SnapshotRequest, SourceIdentity,
    write_frame,
};
use serde::Serialize;
use serde_json::{Value, json};
use std::io::{self, BufRead, BufReader, BufWriter};

#[derive(Clone, Copy)]
pub struct EngineIdentity {
    pub name: &'static str,
    pub version: &'static str,
}

#[derive(Serialize)]
struct ReportedEngine {
    #[serde(flatten)]
    engine: EngineMetadata,
    #[serde(flatten)]
    source: Option<SourceIdentity>,
}

pub trait EngineAdapter {
    fn apply(&mut self, event: &crate::MarketEvent, index: u64)
    -> Result<ObservationFrame, String>;

    fn snapshot(&self) -> Result<BookState, String>;
}

#[derive(Debug)]
enum ServerError {
    Protocol(String),
    Adapter(String),
    BrokenPipe,
}

pub fn run<A, F>(identity: EngineIdentity, factory: F) -> i32
where
    A: EngineAdapter,
    F: FnOnce(ConfigWire) -> Result<A, String>,
{
    run_with_source(identity, None, factory)
}

/// Use the same protocol v1 server with optional, build-bound source metadata.
pub fn run_with_source<A, F>(
    identity: EngineIdentity,
    source: Option<SourceIdentity>,
    factory: F,
) -> i32
where
    A: EngineAdapter,
    F: FnOnce(ConfigWire) -> Result<A, String>,
{
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut input = BufReader::new(stdin.lock());
    let mut output = BufWriter::new(stdout.lock());

    match serve(&mut input, &mut output, identity, source, factory) {
        Ok(()) => 0,
        Err(ServerError::BrokenPipe) => 2,
        Err(error) => {
            let (code, message) = match error {
                ServerError::Protocol(message) => ("PROTOCOL_ERROR", message),
                ServerError::Adapter(message) => ("ADAPTER_ERROR", message),
                ServerError::BrokenPipe => unreachable!(),
            };
            let frame = json!({"type": "error", "code": code, "message": message});
            let _ = write_frame(&mut output, &frame);
            2
        }
    }
}

fn serve<A, F>(
    input: &mut impl BufRead,
    output: &mut impl io::Write,
    identity: EngineIdentity,
    source: Option<SourceIdentity>,
    factory: F,
) -> Result<(), ServerError>
where
    A: EngineAdapter,
    F: FnOnce(ConfigWire) -> Result<A, String>,
{
    let hello_value = read_required_frame(input, "expected hello message")?;
    let hello: HelloFrame = parse_frame(hello_value)?;
    if hello.kind != "hello" {
        return Err(protocol("first message must be hello"));
    }
    if hello.protocol != PROTOCOL_NAME {
        return Err(protocol(format!("protocol must be {PROTOCOL_NAME:?}")));
    }
    if hello.protocol_version != PROTOCOL_VERSION {
        return Err(protocol(format!(
            "protocol_version must be {PROTOCOL_VERSION}"
        )));
    }

    let mut adapter = factory(hello.config).map_err(ServerError::Protocol)?;
    send(
        output,
        &ReadyFrame {
            kind: "ready",
            protocol: PROTOCOL_NAME,
            protocol_version: PROTOCOL_VERSION,
            engine: ReportedEngine {
                engine: EngineMetadata {
                    name: identity.name,
                    version: identity.version,
                    language: "Rust",
                },
                source,
            },
        },
    )?;

    let mut last_index = 0_u64;
    loop {
        let value = read_required_frame(input, "protocol ended before finish")?;
        let frame_type: FrameType = parse_frame(value.clone())?;
        match frame_type.kind.as_str() {
            "event" => {
                let frame: EventFrame = parse_frame(value)?;
                if frame.index == 0 || frame.index != last_index + 1 {
                    return Err(protocol("event indexes must be contiguous and start at 1"));
                }
                let observation = adapter
                    .apply(&frame.event, frame.index)
                    .map_err(ServerError::Adapter)?;
                last_index = frame.index;
                send(output, &observation)?;
            }
            "snapshot" => {
                let frame: SnapshotRequest = parse_frame(value)?;
                if frame.index != last_index {
                    return Err(protocol("snapshot index does not match the last event"));
                }
                let state = adapter.snapshot().map_err(ServerError::Adapter)?;
                send(
                    output,
                    &json!({"type": "snapshot", "index": last_index, "state": state}),
                )?;
            }
            "finish" => {
                let frame: FinishFrame = parse_frame(value)?;
                if frame.event_count != last_index {
                    return Err(protocol("finish event_count does not match the last event"));
                }
                send(
                    output,
                    &json!({"type": "complete", "event_count": last_index}),
                )?;
                return Ok(());
            }
            other => {
                return Err(protocol(format!(
                    "unsupported protocol message type: {other:?}"
                )));
            }
        }
    }
}

fn read_required_frame(input: &mut impl BufRead, eof_message: &str) -> Result<Value, ServerError> {
    loop {
        let mut line = String::new();
        let count = input
            .read_line(&mut line)
            .map_err(|error| protocol(error.to_string()))?;
        if count == 0 {
            return Err(protocol(eof_message));
        }
        if line.trim().is_empty() {
            continue;
        }
        return serde_json::from_str(&line).map_err(|error| protocol(error.to_string()));
    }
}

fn parse_frame<T: serde::de::DeserializeOwned>(value: Value) -> Result<T, ServerError> {
    if !value.is_object() {
        return Err(protocol("protocol message must be an object"));
    }
    serde_json::from_value(value).map_err(|error| protocol(error.to_string()))
}

fn send(output: &mut impl io::Write, value: &impl Serialize) -> Result<(), ServerError> {
    write_frame(output, value).map_err(|error| {
        if error.kind() == io::ErrorKind::BrokenPipe {
            ServerError::BrokenPipe
        } else {
            ServerError::Adapter(error.to_string())
        }
    })
}

fn protocol(message: impl Into<String>) -> ServerError {
    ServerError::Protocol(message.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    struct EmptyAdapter;

    impl EngineAdapter for EmptyAdapter {
        fn apply(
            &mut self,
            _event: &crate::MarketEvent,
            _index: u64,
        ) -> Result<ObservationFrame, String> {
            Err("empty adapter does not accept events".to_string())
        }

        fn snapshot(&self) -> Result<BookState, String> {
            Ok(BookState { books: Vec::new() })
        }
    }

    fn handshake(source: Option<SourceIdentity>) -> Vec<Value> {
        let frames = concat!(
            "{\"type\":\"hello\",\"protocol\":\"tracebook.conformance\",",
            "\"protocol_version\":1}\n",
            "{\"type\":\"finish\",\"event_count\":0}\n"
        );
        let mut input = Cursor::new(frames.as_bytes());
        let mut output = Vec::new();

        serve(
            &mut input,
            &mut output,
            EngineIdentity {
                name: "test engine",
                version: "0.1.0",
            },
            source,
            |_| Ok(EmptyAdapter),
        )
        .unwrap();

        String::from_utf8(output)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .collect()
    }

    #[test]
    fn empty_session_completes_with_protocol_defaults() {
        let values = handshake(None);
        assert_eq!(values.len(), 2);
        assert_eq!(values[0]["type"], "ready");
        assert_eq!(
            values[0]["engine"],
            json!({
                "name":"test engine", "version":"0.1.0", "language":"Rust"
            })
        );
        assert_eq!(values[1], json!({"type": "complete", "event_count": 0}));
    }

    #[test]
    fn source_metadata_only_changes_the_ready_engine() {
        let snapshot = "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let source = SourceIdentity::new("rev-123", snapshot).unwrap();
        let mut expected = handshake(None);
        expected[0]["engine"]["revision"] = json!("rev-123");
        expected[0]["engine"]["snapshot_id"] = json!(snapshot);
        assert_eq!(handshake(Some(source)), expected);
    }
}
