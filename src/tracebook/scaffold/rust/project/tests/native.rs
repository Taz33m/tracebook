//! Run these checks independently with `cargo test --test native <name>`.
use tracebook_adapter::engine::{Book, NAME, VERSION};
use tracebook_adapter::{At, Change, Execution, Limit, Reason, Reply, Side};

fn book() -> Book {
    Book::open("ABC").expect("open native ABC book")
}

fn at(index: u64) -> At {
    At {
        index,
        timestamp_ns: Some(index * 100),
    }
}

const BUY: Limit = Limit {
    id: 31,
    side: Side::Buy,
    ticks: 101,
    lots: 2_000_000_000_000,
    owner: 8,
};

fn applied(reply: Reply) {
    assert_eq!(reply.unwrap(), Execution::Applied(vec![]));
}

fn rejected(reply: Reply, expected: Reason) {
    match reply.unwrap() {
        Execution::Rejected(reason, _) => assert_eq!(reason, expected),
        other => panic!("expected {expected:?}, received {other:?}"),
    }
}

#[test]
fn identity() {
    assert!(
        !NAME.trim().is_empty() && NAME != "unfinished-engine",
        "set NAME in src/engine.rs"
    );
    assert!(
        !VERSION.trim().is_empty() && VERSION != "unknown",
        "set VERSION in src/engine.rs"
    );
}

#[test]
fn submit() {
    let mut book = book();
    applied(book.submit(BUY, at(1)));
    assert_eq!(book.snapshot().unwrap(), [BUY]);
}

#[test]
fn snapshot() {
    let book = book();
    assert!(
        book.snapshot().unwrap().is_empty(),
        "new books must be empty"
    );
}

#[test]
fn cancel() {
    let mut book = book();
    rejected(book.cancel(BUY.id, at(1)), Reason::Inactive);
    applied(book.submit(BUY, at(2)));
    applied(book.cancel(BUY.id, at(3)));
    assert!(book.snapshot().unwrap().is_empty());
}

#[test]
fn reduce() {
    let mut book = book();
    let half = BUY.lots / 2;
    rejected(book.reduce(BUY.id, half, at(1)), Reason::Inactive);
    applied(book.submit(BUY, at(2)));
    applied(book.reduce(BUY.id, half, at(3)));
    assert_eq!(book.snapshot().unwrap(), [Limit { lots: half, ..BUY }]);
    applied(book.reduce(BUY.id, half, at(4)));
    assert!(book.snapshot().unwrap().is_empty());
}

#[test]
fn replace() {
    let mut book = book();
    let change = Change {
        id: BUY.id,
        ticks: Some(110),
        lots: None,
    };
    rejected(book.replace(change, at(1)), Reason::Inactive);
    applied(book.submit(BUY, at(2)));
    applied(book.replace(change, at(3)));
    assert_eq!(book.snapshot().unwrap(), [Limit { ticks: 110, ..BUY }]);
}

#[test]
fn clear() {
    let mut book = book();
    applied(book.clear(at(1)));
    applied(book.submit(BUY, at(2)));
    applied(book.clear(at(3)));
    assert!(book.snapshot().unwrap().is_empty());
}
